//! Attested external gameplay HTTP. Management responses never enter policy input.
mod shared;

use super::{ensure, error, requests::wait_duration};
pub(super) use shared::{SharedSlotReceipt, validate_committed_slot};
use crate::{
    budget::{Budget, Control},
    error::{Error, Result},
    json::{Value, ValueExt},
    structured_journal::card_instance::{self, WireProfile},
    structured_tokens::Recipe,
};
use reqwest::{Client, Method, RequestBuilder, Response, header::HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::PathBuf, time::Duration};

pub(super) type SharedCredentials = HashMap<PathBuf, HeaderValue>;

#[derive(Debug)]
pub(super) struct VerifiedCatalog {
    definitions: Value,
    lengths: HashMap<String, usize>,
}

impl VerifiedCatalog {
    pub(super) fn from_definitions(definitions: Value) -> Result<Self> {
        // The source has already passed the pinned catalog digest. Compute the
        // retained JSON-size units for each own definition once, outside play.
        let lengths = definitions
            .as_object()
            .expect("catalog definitions map")
            .iter()
            .map(|(id, definition)| {
                Ok((
                    id.clone(),
                    id.len()
                        + serde_json::to_vec(definition)
                            .map_err(|e| error(e.to_string()))?
                            .len(),
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            definitions,
            lengths,
        })
    }

    pub(super) fn definition_bytes(&self, observation: &Value) -> usize {
        let cards = observation["own"]["cards"]
            .as_array()
            .expect("validated own cards");
        cards
            .iter()
            .enumerate()
            .filter_map(|(i, card)| {
                let id = &card["definition_id"];
                if cards[..i]
                    .iter()
                    .any(|previous| previous["definition_id"] == *id)
                {
                    return None;
                }
                self.lengths.get(id.as_str().unwrap())
            })
            .sum()
    }

    fn from_public_definitions(
        definitions: Vec<Value>,
        pin_control: Option<&Control>,
    ) -> Result<Self> {
        let Some(control) = pin_control else {
            return Self::from_definitions(Value::Object(
                definitions
                    .into_iter()
                    .map(|value| Ok((value["definition_id"].string()?.to_owned(), value)))
                    .collect::<Result<_>>()?,
            ));
        };
        // Match the same complete definition pins used by historical own-frame
        // validation. Public-ja-v4 retains the public-ja-v3 definitions.
        let pins = card_instance::embedded_pins()["definition_sha256"].object()?;
        ensure(
            definitions.len() == pins.len(),
            "public catalog pinned definition count mismatch",
        )?;
        let budget = Budget::new(12usize << 30);
        let mut mapped = serde_json::Map::new();
        let mut lengths = HashMap::with_capacity(definitions.len());
        for definition in definitions {
            let id = definition.require("definition_id")?.string()?.to_owned();
            let expected = pins
                .get(&id)
                .ok_or_else(|| error("public catalog contains unpinned definition ID"))?
                .string()?;
            let bytes = crate::json::canonical(&definition, &budget, control)?;
            ensure(
                format!("{:x}", Sha256::digest(&*bytes)) == expected,
                "perceived definition differs from pinned catalog",
            )?;
            lengths.insert(id.clone(), id.len() + bytes.len());
            ensure(
                mapped.insert(id, definition).is_none(),
                "duplicate pinned definition ID",
            )?;
        }
        Ok(Self {
            definitions: Value::Object(mapped),
            lengths,
        })
    }
}

impl std::ops::Deref for VerifiedCatalog {
    type Target = Value;
    fn deref(&self) -> &Value {
        &self.definitions
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Server {
    pub base_url: String,
    pub expected_fingerprint: String,
    pub expected_effective: Value,
    pub startup_info: Value,
    pub request_seconds: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    shared: Option<shared::SharedBinding>,
}

impl Server {
    pub(super) fn shared_authorization(
        &self, episode: &str, profile: WireProfile, credentials: &mut SharedCredentials,
    ) -> Result<Option<HeaderValue>> {
        let Some(binding) = &self.shared else {
            return Ok(None);
        };
        ensure(profile == WireProfile::DefenseV3SharedServer,
               "shared TestServer requires its pinned Simulator release")?;
        binding.validate(episode, &self.expected_fingerprint)?;
        shared::validate_info(&self.startup_info, &self.expected_effective)?;
        let authorization = match credentials.entry(binding.token_path.clone()) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(shared::read_authorization(&binding.token_path)?)
            }
        };
        Ok(Some(authorization.clone()))
    }
}

fn no_store(response: &Response) -> bool {
    response.headers().get("cache-control").and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.split(',').any(|p| p.trim().eq_ignore_ascii_case("no-store")))
}

fn decode_response_body(bytes: &[u8], actor_control: Option<&Control>) -> Result<Value> {
    if let Some(control) = actor_control {
        // serde_json's arbitrary-precision Value decoder otherwise consumes its
        // internal number member before DTO validation can inspect the raw key.
        crate::json::reject_reserved_number_members(bytes, control)?;
    }
    let value = serde_json::from_slice(bytes)
        .map_err(|e| error(format!("invalid response JSON; no resend: {e}")))?;
    if let Some(control) = actor_control {
        control.check()?;
    }
    Ok(value)
}
pub fn client() -> Result<Client> {
    Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .build()
        .map_err(|e| Error::Io(e.to_string()))
}
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HttpFacts {
    pub responses: u64,
    pub error_responses: u64,
    pub transport_errors: u64,
}

pub struct Http {
    client: Client,
    profile: WireProfile,
    server: Server,
    shared_authorization: Option<HeaderValue>,
    cached: Option<Value>,
    poisoned: bool,
    reconnect: bool,
    last_response_len: usize,
    actor_json_control: Option<Control>,
    pub(crate) facts: HttpFacts,
    pub deadline: f64,
    pub metrics: Option<std::sync::Arc<super::metrics::Metrics>>,
}
impl Http {
    pub(super) fn new(
        client: Client,
        server: Server,
        deadline: f64,
        profile: WireProfile,
        shared_authorization: Option<HeaderValue>,
        actor_ingress: bool,
    ) -> Result<Self> {
        let url = reqwest::Url::parse(&server.base_url).map_err(|e| error(e.to_string()))?;
        ensure(
            url.scheme() == "http"
                && url.host_str() == Some("127.0.0.1")
                && url.port().is_some()
                && url.path() == "/"
                && url.query().is_none()
                && url.fragment().is_none()
                && url.username().is_empty()
                && url.password().is_none()
                && !server.base_url.ends_with('/'),
            "local managed server URL required",
        )?;
        ensure(
            server.request_seconds.is_finite() && server.request_seconds > 0.,
            "positive HTTP timeout required",
        )?;
        super::requests::checked_duration(server.request_seconds)?;
        ensure(server.shared.is_some() == shared_authorization.is_some(),
               "shared TestServer authorization was not admitted")?;
        Ok(Self {
            client,
            profile,
            server,
            shared_authorization,
            metrics: None,
            cached: None,
            poisoned: false,
            reconnect: false,
            last_response_len: 0,
            actor_json_control: actor_ingress.then(|| Control::new(deadline)).transpose()?,
            facts: HttpFacts::default(),
            deadline,
        })
    }

    fn eligible_response_control(&self) -> Result<Option<Control>> {
        self.actor_json_control
            .as_ref()
            .map(|control| control.at_deadline(self.deadline))
            .transpose()
    }
    fn wire_request(
        &self,
        method: Method,
        path: &str,
        body: Option<&[u8]>,
    ) -> RequestBuilder {
        let timeout = Duration::from_secs_f64(self.server.request_seconds)
            .min(wait_duration(self.deadline).unwrap_or(Duration::ZERO));
        let mut request = self
            .client
            .request(method, format!("{}{}", self.server.base_url, path))
            .timeout(timeout);
        if let Some(body) = body {
            request = request
                .header("content-type", "application/json")
                .body(body.to_vec());
        }
        request
    }
    async fn send(&mut self, request: RequestBuilder) -> std::result::Result<Response, reqwest::Error> {
        let result = request.send().await;
        match &result {
            Ok(response) => {
                self.facts.responses += 1;
                if response.status().is_client_error() || response.status().is_server_error() {
                    self.facts.error_responses += 1;
                }
            }
            Err(_) => self.facts.transport_errors += 1,
        }
        result
    }
    async fn wire(
        &mut self,
        method: Method,
        path: &str,
        body: Option<&[u8]>,
    ) -> std::result::Result<Response, reqwest::Error> {
        self.send(self.wire_request(method, path, body)).await
    }
    pub async fn attest(&mut self) -> Result<()> {
        ensure(!self.poisoned, "attestation connection poisoned")?;
        let result = self.attest_inner().await;
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }
    async fn attest_inner(&mut self) -> Result<()> {
        if crate::budget::monotonic() >= self.deadline {
            return Err(Error::Deadline);
        }
        if self.server.shared.is_some() {
            let (status, info) = self.management(Method::GET, shared::INFO_PATH, None).await?;
            // The complete closed startup object was validated during admission.
            ensure(status == 200 && info == self.server.startup_info
                   && self.cached.as_ref().is_none_or(|old| old == &info),
                   "sticky shared TestServer attestation mismatch")?;
            self.cached = Some(info);
            self.reconnect = false;
            return Ok(());
        }
        let response = self
            .wire(Method::GET, "/debug/v1/test-server/info", None)
            .await
            .map_err(|e| Error::Io(format!("attestation: {e}")))?;
        ensure(
            response.status() == 200 && no_store(&response),
            "attestation requires 200/no-store",
        )?;
        let bytes = response.bytes().await.map_err(|e| {
            self.facts.transport_errors += 1;
            error(e.to_string())
        })?;
        let value: Value = serde_json::from_slice(&bytes).map_err(|e| error(e.to_string()))?;
        value.closed(
            &[
                "schema_version",
                "server_kind",
                "server_instance_id",
                "seed_mode",
                "seed_fingerprint",
                "seed_use_limit",
                "max_invalid_attempts_per_decision",
                "waiting_for_players_timeout_secs",
                "player_action_timeout_secs",
                "max_game_turns",
                "server_idle_timeout_secs",
                "graceful_shutdown_timeout_secs",
            ],
            &[],
        )?;
        ensure(
            value["schema_version"].as_u64() == Some(1)
                && value["server_kind"] == "test_server"
                && value["seed_mode"] == "repeated"
                && value["seed_fingerprint"] == self.server.expected_fingerprint,
            "attestation seed/config mismatch",
        )?;
        let mut effective = value.clone();
        for key in [
            "server_kind",
            "server_instance_id",
            "seed_mode",
            "seed_fingerprint",
        ] {
            effective.as_object_mut().unwrap().remove(key);
        }
        ensure(
            effective == self.server.expected_effective
                && value == self.server.startup_info
                && self.cached.as_ref().is_none_or(|old| old == &value),
            "sticky server identity/effective config mismatch",
        )?;
        self.cached = Some(value);
        self.reconnect = false;
        Ok(())
    }
    pub async fn request(
        &mut self,
        method: Method,
        path: &str,
        payload: Option<&Value>,
        retry: bool,
    ) -> Result<Value> {
        ensure(
            self.cached.is_some() && !self.poisoned,
            "request forbidden before successful attestation",
        )?;
        if self.reconnect {
            self.attest().await?;
        }
        let body = payload
            .map(serde_json::to_vec)
            .transpose()
            .map_err(|e| error(e.to_string()))?;
        for attempt in 0..=if retry { 2 } else { 0 } {
            if attempt > 0 {
                self.attest().await?;
            }
            if crate::budget::monotonic() >= self.deadline {
                return Err(Error::Deadline);
            }
            if path.contains("/events/") { if let Some(m) = &self.metrics { m.increment("event_transport_attempts", 1); } }
            let response = match self.wire(method.clone(), path, body.as_deref()).await {
                Ok(v) => v,
                Err(e) => {
                    self.reconnect = true;
                    if retry && attempt < 2 {
                        continue;
                    }
                    return Err(Error::Io(format!("delivery_unknown {method} {path}: {e}")));
                }
            };
            let status = response.status();
            if status == 204 {
                self.last_response_len = 0;
                return Ok(Value::Null);
            }
            // A body-read failure is uncertain transport delivery too; retry the SAME command.
            let bytes = match response.bytes().await {
                Ok(v) => v,
                Err(e) => {
                    self.facts.transport_errors += 1;
                    self.reconnect = true;
                    if retry && attempt < 2 {
                        continue;
                    }
                    return Err(Error::Io(format!("delivery_unknown body: {e}")));
                }
            };
            if !status.is_success() {
                return Err(error(format!(
                    "simulator HTTP {} diagnostic {}",
                    status.as_u16(),
                    String::from_utf8_lossy(&bytes)
                )));
            }
            self.last_response_len = bytes.len();
            let control = self.eligible_response_control()?;
            return decode_response_body(&bytes, control.as_ref());
        }
        unreachable!()
    }
    pub(super) fn last_response_len(&self) -> usize {
        self.last_response_len
    }
    pub async fn create(&mut self) -> Result<(String, Option<SharedSlotReceipt>)> {
        self.attest().await?;
        let profile = self.profile;
        let api = profile.gameplay_api();
        let info = self.request(Method::GET, &format!("/{api}/info"), None, false).await?;
        info.closed(
            &[
                "name",
                "version",
                "api_version",
                "observation_schema_version",
                "action_schema_version",
                "action_options_schema_version",
                "public_event_schema_version",
                "card_ref_scheme",
                "rule_set_version",
                "random_algorithm",
                "random_algorithm_version",
                "card_catalog",
            ],
            &[],
        )?;
        for (key, pin) in [
            ("name", "gf-simulator"),
            ("api_version", api),
            ("observation_schema_version", "2"),
            ("action_options_schema_version", "2"),
            ("public_event_schema_version", profile.event_schema()),
            ("card_ref_scheme", "aes256-card-ref-v1"),
            ("rule_set_version", profile.rule_set()),
            ("random_algorithm", "xoshiro256pp"),
            ("random_algorithm_version", "1"),
        ] {
            ensure(info[key] == pin, "unsupported public info")?;
        }
        ensure(
            info["action_schema_version"].as_u64() == Some(2)
                && if profile.is_v3() {
                    info["version"] == "0.1.0"
                } else {
                    info["version"].as_str().is_some_and(|v| !v.is_empty())
                },
            "unsupported public info scalar",
        )?;
        ensure(
            info["card_catalog"]
                == profile.catalog_metadata(),
            "unsupported public catalog metadata",
        )?;
        if self.server.shared.is_some() {
            let receipt = self.create_shared().await?;
            return Ok((receipt.game_id.clone(), Some(receipt)));
        }
        let value=self.request(Method::POST,&format!("/{api}/games"),Some(&json!({"rule_set_version":profile.rule_set(),"random_algorithm":"xoshiro256pp","random_algorithm_version":"1"})),false).await?;
        value.closed(
            &[
                "game_id",
                "status",
                "required_players",
                "joined_players",
                "state_revision",
                "rule_set_version",
                "random_algorithm",
                "random_algorithm_version",
            ],
            &[],
        )?;
        ensure(
            value["status"] == "waiting_for_players"
                && value["required_players"].as_u64() == Some(2)
                && value["joined_players"].as_u64() == Some(0)
                && value["state_revision"].is_null()
                && value["rule_set_version"] == profile.rule_set()
                && value["random_algorithm"] == "xoshiro256pp"
                && value["random_algorithm_version"] == "1",
            "invalid Create acknowledgement",
        )?;
        let game = value["game_id"].string()?.to_owned();
        ensure(
            game.len() == 26
                && game
                    .bytes()
                    .all(|b| b"0123456789ABCDEFGHJKMNPQRSTVWXYZ".contains(&b)),
            "invalid Simulator game ID",
        )?;
        // Caller owns the allocated game even if this fence fails; see Game::create.
        Ok((game, None))
    }
    pub(super) async fn catalog(&mut self) -> Result<VerifiedCatalog> {
        let profile = self.profile;
        let contract = profile.frame_contract();
        let api = profile.gameplay_api();
        let catalog_version = contract["catalog_version"].as_str().unwrap();
        let mut catalog = self
            .request(Method::GET, &format!("/{api}/card-catalogs/{catalog_version}"), None, false)
            .await?;
        let observed = catalog
            .as_object_mut()
            .ok_or_else(|| error("catalog object required"))?
            .remove("content_sha256");
        let expected = &contract["catalog_sha256"];
        ensure(observed.as_ref() == Some(expected), "public catalog hash mismatch")?;
        let control = self.eligible_response_control()?;
        let digest = if let Some(control) = &control {
            crate::structured_controls::digest(&catalog, &Budget::new(12usize << 30), control)?
        } else {
            super::hash(&catalog)?
        };
        ensure(digest == *expected, "public catalog hash mismatch")?;
        let Some(Value::Array(definitions)) =
            catalog.as_object_mut().unwrap().remove("definitions")
        else {
            return Err(error("catalog definitions required"));
        };
        VerifiedCatalog::from_public_definitions(definitions, control.as_ref())
    }
    pub async fn join(&mut self, game: &str, command: &str, viewer: u8) -> Result<()> {
        let v = self
            .request(
                Method::POST,
                &format!("/{}/games/{game}/players", self.profile.gameplay_api()),
                Some(&json!({"command_id":command})),
                true,
            )
            .await?;
        v.closed(
            &[
                "game_id",
                "player_id",
                "status",
                "joined_players",
                "required_players",
                "state_revision",
            ],
            &[],
        )?;
        ensure(
            v["game_id"] == game
                && v["player_id"] == viewer
                && v["joined_players"] == viewer
                && v["required_players"] == 2
                && v["status"]
                    == if viewer == 1 {
                        "waiting_for_players"
                    } else {
                        "active"
                    }
                && (viewer == 1) == v["state_revision"].is_null(),
            "invalid Join acknowledgement",
        )?;
        if !v["state_revision"].is_null() {
            v["state_revision"].integer(0, u64::MAX as i128)?;
        }
        Ok(())
    }
    pub async fn observe(&mut self, game: &str, viewer: u8) -> Result<Value> {
        let v = self
            .request(
                Method::GET,
                &format!("/{}/games/{game}/observations/{viewer}", self.profile.gameplay_api()),
                None,
                false,
            )
            .await?;
        card_instance::observation_for_profile(
            &v,
            Some(viewer as i128),
            &Budget::new(12usize << 30),
            &Control::new(f64::MAX)?,
            false,
            self.profile,
        )?;
        Ok(v)
    }
    pub async fn events(
        &mut self,
        game: &str,
        viewer: u8,
        mut cursor: Option<String>,
        max_events: usize,
    ) -> Result<(Vec<Value>, Option<String>)> {
        let mut events = vec![];
        let mut wire_bytes = 0usize;
        loop {
            let mut url = reqwest::Url::parse(&format!(
                "{}/{}/games/{game}/events/{viewer}",
                self.server.base_url, self.profile.gameplay_api()
            ))
            .map_err(|e| error(e.to_string()))?;
            url.query_pairs_mut().append_pair("limit", "1024");
            if let Some(c) = &cursor {
                url.query_pairs_mut().append_pair("after", c);
            }
            let path = format!("{}?{}", url.path(), url.query().unwrap());
            let metrics = self.metrics.clone();
            let mut span = metrics.as_ref().map(|m| super::metrics::PageSpan::new(m));
            let page = self.request(Method::GET, &path, None, false).await?;
            wire_bytes = wire_bytes
                .checked_add(self.last_response_len)
                .ok_or_else(|| Error::resource("own event wire bytes overflow"))?;
            page.closed(
                &[
                    "public_event_schema_version",
                    "rule_set_version",
                    "events",
                    "next_cursor",
                    "has_more",
                ],
                &[],
            )?;
            ensure(
                page["public_event_schema_version"] == self.profile.event_schema()
                    && page["rule_set_version"] == self.profile.rule_set(),
                "unsupported event feed",
            )?;
            let rows = page["events"].array()?;
            ensure(rows.len() <= 1024, "event page exceeds requested limit")?;
            ensure(
                events.len() + rows.len() <= max_events,
                "configured interval/episode event capacity exceeded",
            )?;
            let next = if page["next_cursor"].is_null() {
                None
            } else {
                let next = page["next_cursor"].string()?;
                ensure(!next.is_empty(), "empty event cursor")?;
                Some(next.to_owned())
            };
            let more = page["has_more"].boolean()?;
            ensure(
                !more || next.is_some() && next != cursor,
                "event pagination made no progress",
            )?;
            if let Some(span) = &mut span { span.success(); }
            drop(span);
            events.extend(rows.iter().cloned());
            cursor = next;
            if !more {
                self.last_response_len = wire_bytes;
                return Ok((events, cursor));
            }
        }
    }
    pub async fn options(&mut self, game: &str, viewer: u8) -> Result<Value> {
        self.request(
            Method::GET,
            &format!("/{}/games/{game}/action-options/{viewer}", self.profile.gameplay_api()),
            None,
            false,
        )
        .await
    }
    pub async fn act(&mut self, game: &str, viewer: u8, pending: &Value) -> Result<Value> {
        self.act_with_recipe(game, viewer, pending, None).await
    }

    pub(super) async fn act_deferred(
        &mut self,
        game: &str,
        viewer: u8,
        pending: &Value,
        recipe: &Recipe,
    ) -> Result<ActAck> {
        let value = self.act_with_recipe(game, viewer, pending, Some(recipe)).await?;
        // Journal 6 binds a positive ACK to the next state revision.
        ActAck::new(value, pending, self.last_response_len())
    }

    pub(super) async fn act_with_recipe(
        &mut self,
        game: &str,
        viewer: u8,
        pending: &Value,
        recipe: Option<&Recipe>,
    ) -> Result<Value> {
        let v = self
            .request(
                Method::POST,
                &format!("/{}/games/{game}/players/{viewer}/actions", self.profile.gameplay_api()),
                Some(pending),
                true,
            )
            .await?;
        Self::validate_act_ack_for_profile(&v, viewer, pending, recipe, self.profile)?;
        // Validation only: ACK events/options/next_observation never enter history.
        Ok(v)
    }
    #[cfg(test)]
    pub(crate) fn validate_act_ack(v: &Value, viewer: u8, pending: &Value) -> Result<()> {
        Self::validate_act_ack_with_recipe(v, viewer, pending, None)
    }

    #[cfg(test)]
    pub(super) fn validate_act_ack_with_recipe(
        v: &Value,
        viewer: u8,
        pending: &Value,
        recipe: Option<&Recipe>,
    ) -> Result<()> {
        Self::validate_act_ack_for_profile(v, viewer, pending, recipe, WireProfile::V2)
    }

    pub(super) fn validate_act_ack_for_profile(
        v: &Value,
        viewer: u8,
        pending: &Value,
        recipe: Option<&Recipe>,
        profile: WireProfile,
    ) -> Result<()> {
        v.closed(
            &[
                "public_event_schema_version",
                "rule_set_version",
                "card_ref_scheme",
                "command_id",
                "previous_revision",
                "state_revision",
                "status",
                "events",
                "result",
                "next_observation",
                "action_options",
            ],
            &[],
        )?;
        ensure(
            v["public_event_schema_version"] == profile.event_schema()
                && v["rule_set_version"] == profile.rule_set()
                && v["card_ref_scheme"] == "aes256-card-ref-v1",
            "unsupported Act acknowledgement",
        )?;
        ensure(
            v["command_id"] == pending["command_id"]
                && v["previous_revision"] == pending["expected_revision"]
                && v["state_revision"]
                    .as_u64()
                    .is_some_and(|r| r > pending["expected_revision"].as_u64().unwrap()),
            "invalid action acknowledgement identity",
        )?;
        ensure(
            ["active", "terminal", "aborted"]
                .iter()
                .any(|s| v["status"] == *s),
            "invalid ACK status",
        )?;
        crate::validation::result(&v["result"])?;
        ensure(
            (v["status"] == "terminal") == !v["result"].is_null(),
            "ACK result/status mismatch",
        )?;
        let budget = Budget::new(12usize << 30);
        let control = Control::new(f64::MAX)?;
        let local_recipe;
        let recipe = if let Some(recipe) = recipe {
            recipe
        } else {
            local_recipe = Recipe::corrected(16, &budget, &control)?;
            &local_recipe
        };
        for event in v["events"].array()? {
            card_instance::owned_event_for_profile(event, recipe, &control, profile, Some(viewer as i128))?;
        }
        let obs = &v["next_observation"];
        if !obs.is_null() {
            card_instance::observation_for_profile(
                obs,
                Some(viewer as i128),
                &budget,
                &control,
                v["status"] != "active",
                profile,
            )?;
            ensure(
                obs["state_revision"] == v["state_revision"] && obs["result"] == v["result"],
                "ACK observation binding mismatch",
            )?;
        }
        if !v["action_options"].is_null() {
            ensure(
                !obs.is_null() && v["status"] == "active" && obs["actionable"] == true,
                "ACK hints require active own observation",
            )?;
            card_instance::hints_for_profile(
                &json!({"state_revision":v["state_revision"],"viewer_player_id":viewer,"action_options":v["action_options"]}),
                obs,
                &control,
                profile,
            )?;
        }
        Ok(())
    }
    pub async fn replay(&mut self, game: &str, viewer: u8) -> Result<Value> {
        self.request(
            Method::GET,
            &format!("/{}/games/{game}/replay/{viewer}", self.profile.gameplay_api()),
            None,
            false,
        )
        .await
    }
    pub async fn delete(&mut self, game: &str) -> Result<()> {
        self.request(Method::DELETE, &format!("/{}/games/{game}", self.profile.gameplay_api()), None, false)
            .await?;
        Ok(())
    }
}

/// Actor Journal acknowledgement after complete HTTP-ingress validation.
pub(super) struct ActAck {
    value: Value,
    bytes: usize,
}

impl ActAck {
    fn new(value: Value, pending: &Value, bytes: usize) -> Result<Self> {
        ensure(
            pending["expected_revision"]
                .as_u64()
                .and_then(|r| r.checked_add(1))
                == value["state_revision"].as_u64(),
            "acknowledgement revision mismatch",
        )?;
        Ok(Self { value, bytes })
    }

    pub(super) fn value(&self) -> &Value {
        &self.value
    }
    pub(super) fn retained_bytes(&self) -> usize {
        self.bytes
    }

    #[cfg(test)]
    pub(super) fn checked_fixture(
        value: Value,
        viewer: u8,
        pending: &Value,
        profile: WireProfile,
        bytes: usize,
    ) -> Result<Self> {
        Http::validate_act_ack_for_profile(&value, viewer, pending, None, profile)?;
        Self::new(value, pending, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deferred_response_rejects_nested_reserved_number_member_before_parsing() {
        let control = Control::new(crate::budget::monotonic() + 5.).unwrap();
        for body in [
            br#"{"events":[{"amount":{"$serde_json::private::Number":"6"}}]}"#.as_slice(),
            br#"{"turns":[{"decisions":[{"amount":{"\u0024serde_json::private::Numb\u0065r":"6"}}]}]}"#,
        ] {
            assert!(matches!(decode_response_body(body, Some(&control)),
                Err(Error::Contract(reason)) if reason == "reserved serde numeric member key"));
            assert!(decode_response_body(body, None).is_ok());
        }
        let ordinary = br#"{"text":"$serde_json::private::Number","events":[{"amount":6}]}"#;
        assert_eq!(decode_response_body(ordinary, Some(&control)).unwrap()["events"][0]["amount"], 6);
        let expired = Control::new(crate::budget::monotonic() / 2.).unwrap();
        assert!(matches!(decode_response_body(ordinary, Some(&expired)), Err(Error::Deadline)));
    }

    #[test]
    fn deferred_catalog_checks_complete_pinned_definition_contents() {
        let control = Control::new(crate::budget::monotonic() + 15.).unwrap();
        let catalog: Value = serde_json::from_slice(include_bytes!(
            "../../../tests/fixtures/card_instance_v2_catalog.json"
        )).unwrap();
        let definitions = catalog["definitions"].as_array().unwrap();
        let verified = VerifiedCatalog::from_public_definitions(definitions.clone(), Some(&control)).unwrap();
        assert_eq!(verified.as_object().unwrap().len(), 296);
        assert_eq!(verified["magical-stick"]["definition_id"], "magical-stick");

        let mut tampered = definitions.clone();
        tampered[0]["classification"]["definition_class"] = json!("foreign");
        assert!(VerifiedCatalog::from_public_definitions(tampered, Some(&control)).is_err());

        let mut duplicate = definitions.clone();
        duplicate[0] = duplicate[1].clone();
        assert!(VerifiedCatalog::from_public_definitions(duplicate, Some(&control)).is_err());

        let mut missing = definitions.clone();
        missing.pop();
        assert!(VerifiedCatalog::from_public_definitions(missing, Some(&control)).is_err());
    }

    #[test]
    fn act_ack_accepts_only_the_draw_form_of_the_concealed_marker() {
        let pending = json!({"command_id":"5d5f7f78-30ec-4a23-b39b-33fc4a378b84",
                             "expected_revision":6});
        let marker = json!({"type":"artifact_drawn","player":1,"definition_id":"concealed"});
        let mut ack = json!({
            "public_event_schema_version":"2",
            "rule_set_version":"true-match-1v1-v2",
            "card_ref_scheme":"aes256-card-ref-v1",
            "command_id":pending["command_id"],
            "previous_revision":6,
            "state_revision":7,
            "status":"active",
            "events":vec![marker; 8],
            "result":null,
            "next_observation":null,
            "action_options":null
        });
        let budget = Budget::new(8 << 20);
        let control = Control::new(f64::MAX).unwrap();
        let recipe = Recipe::corrected(16, &budget, &control).unwrap();
        for reused in [None, Some(&recipe)] {
            let original = ack.clone();
            Http::validate_act_ack_with_recipe(&ack, 1, &pending, reused).unwrap();
            assert_eq!(ack, original);
            assert_eq!(ack["events"].array().unwrap().len(), 8);
        }
        ack["events"][0]["type"] = json!("artifact_used");
        let baseline = Http::validate_act_ack(&ack, 1, &pending).unwrap_err();
        let reused = Http::validate_act_ack_with_recipe(&ack, 1, &pending, Some(&recipe)).unwrap_err();
        assert_eq!(baseline, reused);
    }
}
