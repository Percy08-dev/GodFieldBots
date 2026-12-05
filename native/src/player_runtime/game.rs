//! One external game transition path, used unchanged by both schedulers.
mod capture;
mod rollout_journal;
pub mod storage;
use super::{
    Config, Input,
    baselines::{self, RefreshState},
    batch::Dispatcher,
    ensure, error,
    history::{DeferredFrame, History},
    http::{ActAck, Http, Server, SharedCredentials, SharedSlotReceipt, VerifiedCatalog},
    numeric::ServingRow,
    requests::Identity,
    rng::{PythonRng, search_seed},
    search::{self, CandidateTable, Costs, DeferredGenerated, Generated},
    training::Trajectory,
};
use crate::{
    budget::{Budget, Control},
    error::{Error, Result},
    json::{Value, ValueExt},
    structured_journal::card_instance::{self, WireProfile},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::Arc;
use storage::Mailbox;

// WorkerCaps used by the registered native baseline Journal.
const BASELINE_JOURNAL_INTERVAL_EVENTS: usize = 4096;
const BASELINE_JOURNAL_EPISODE_EVENTS: usize = 262144;

#[derive(Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    pub max_decisions: usize,
    pub max_episode_events: usize,
    pub max_interval_events: usize,
    pub max_candidates: usize,
    pub max_positions: usize,
    pub aggregate_window: usize,
}
#[derive(Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PolicySpec {
    pub kind: String,
    pub seed: u64,
    #[serde(default)]
    pub checkpoint: Option<String>,
    #[serde(default)]
    pub epoch: u64,
    #[serde(default)]
    pub limits: Option<Limits>,
    #[serde(default = "threshold")]
    pub attack_threshold: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numeric_costs: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) model_version: Option<String>,
}
impl PolicySpec {
    fn learned(&self) -> bool {
        matches!(self.kind.as_str(), "mlp" | "gru" | "transformer")
    }
    fn effective_costs<'a>(&'a self, default: &'a Value) -> &'a Value {
        self.numeric_costs.as_ref().unwrap_or(default)
    }
}
fn threshold() -> Value {
    json!(12)
}
pub(super) type SharedCatalog = Arc<tokio::sync::Mutex<Option<Arc<VerifiedCatalog>>>>;

async fn load_pair_catalog(
    cache: &SharedCatalog,
    deadline: f64,
    load: impl std::future::Future<Output = Result<VerifiedCatalog>>,
) -> Result<Arc<VerifiedCatalog>> {
    // Bound only the wait for custody. The actual HTTP call retains its own
    // deadline, transport-error accounting and error classification.
    let wait = super::requests::wait_duration(deadline)?;
    let mut entry = tokio::time::timeout(wait, cache.lock())
        .await
        .map_err(|_| Error::Deadline)?;
    if let Some(value) = entry.as_ref() {
        return Ok(value.clone());
    }
    // On error or cancellation, the empty cell remains available to the other actor.
    let value = Arc::new(load.await?);
    *entry = Some(value.clone());
    Ok(value)
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GameSpec {
    pub episode: String,
    pub run: String,
    pub trial: String,
    pub server: Value,
    pub actions: Value,
    pub rules: Value,
    pub numeric_costs: Value,
    pub policies: [PolicySpec; 2],
    pub max_decisions: usize,
    pub deadline: f64,
    pub cleanup_deadline: f64,
    #[serde(default)]
    pub learner_viewer: Option<u8>,
    #[serde(default)]
    pub learner_viewers: Option<Vec<u8>>,
    #[serde(default)]
    pub native_training: Option<bool>,
    #[serde(default)]
    pub runtime_evidence: Value,
    #[serde(default)]
    pub clock: Value,
    #[serde(skip)]
    pub(super) shared_catalog: Option<SharedCatalog>,
    #[serde(skip)]
    pub(super) prepared: Option<Arc<super::PreparedActorInputs>>,
    #[serde(skip)]
    shared_authorization: Option<reqwest::header::HeaderValue>,
}

pub(super) fn learning_seats(legacy: Option<u8>, explicit: Option<&[u8]>) -> Result<[bool; 2]> {
    match (legacy, explicit) {
        (None, None) => Ok([false, false]),
        (Some(1), None) | (None, Some([1])) => Ok([true, false]),
        (Some(2), None) | (None, Some([2])) => Ok([false, true]),
        (None, Some([1, 2])) => Ok([true, true]),
        _ => Err(error("invalid or ambiguous learner seats")),
    }
}

impl GameSpec {
    pub(super) fn records_learner(&self, viewer: u8) -> bool {
        if let Some(viewers) = &self.learner_viewers {
            self.native_training == Some(true) && viewers.contains(&viewer)
        } else {
            self.learner_viewer == Some(viewer)
        }
    }

    pub(super) fn has_native_learner(&self) -> bool {
        self.records_learner(1) || self.records_learner(2)
    }

    pub(super) fn has_learning_seats(&self) -> bool {
        self.learner_viewer.is_some() || self.learner_viewers.is_some()
    }

    pub fn has_sequence(&self) -> bool {
        self.policies.iter().any(|policy| matches!(policy.kind.as_str(), "gru" | "transformer"))
    }
    pub(super) fn validate(&mut self, credentials: &mut SharedCredentials) -> Result<()> {
        let config = Config::parse(&self.actions, &self.rules)?;
        ensure(
            !self.episode.is_empty()
                && !self.run.is_empty()
                && !self.trial.is_empty()
                && self.max_decisions > 0,
            "invalid game routing/budget",
        )?;
        super::requests::wait_duration(self.deadline)?;
        super::requests::wait_duration(self.cleanup_deadline)?;
        ensure(
            self.cleanup_deadline >= self.deadline,
            "game cleanup deadline must cover execution deadline",
        )?;
        Costs::parse(&self.numeric_costs)?;
        let seats = learning_seats(self.learner_viewer, self.learner_viewers.as_deref())?;
        ensure(
            self.learner_viewers.is_some() == self.native_training.is_some()
                && seats.iter().enumerate().all(|(i, &learns)| {
                    if self.records_learner(i as u8 + 1) {
                        self.policies[i].kind == "mlp"
                    } else {
                        !learns || matches!(self.policies[i].kind.as_str(), "mlp" | "gru" | "transformer")
                    }
                }),
            "learning seats require an explicit compatible capture route",
        )?;
        if seats == [true, true] {
            let [one, two] = &self.policies;
            ensure(
                one.checkpoint.is_some() && one.checkpoint == two.checkpoint
                    && one.kind == two.kind && one.epoch == two.epoch,
                "self-play requires two distinct viewers of the same committed policy",
            )?;
        }
        for p in &self.policies {
            ensure(
                p.model_version
                    .as_deref()
                    .is_none_or(|version| p.kind == "mlp" && version == "5"),
                "native policy version override requires Model5 MLP",
            )?;
            if let Some(costs) = &p.numeric_costs {
                Costs::parse(costs)?;
            }
            ensure(
                p.learned() || matches!(p.kind.as_str(), "random" | "heuristic" | "refresh"),
                "unknown native policy",
            )?;
            if !p.learned() {
                ensure(
                    config.max_sequence_length <= 18,
                    "corrected baseline kind/game capacity required",
                )?;
            } else {
                let checkpoint = p
                    .checkpoint
                    .as_deref()
                    .ok_or_else(|| error("learned policy checkpoint required"))?;
                let l = p
                    .limits
                    .as_ref()
                    .ok_or_else(|| error("configured learned policy limits required"))?;
                ensure(
                    checkpoint.len() == 64
                        && checkpoint
                            .bytes()
                            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                    "invalid checkpoint",
                )?;
                ensure(
                    l.max_decisions > 0
                        && l.max_episode_events > 0
                        && l.max_interval_events > 0
                        && l.max_candidates > 0
                        && (1..=128).contains(&l.max_positions)
                        && (1..=65536).contains(&l.aggregate_window)
                        && config.max_sequence_length <= l.max_positions
                        && config.max_candidates <= l.max_candidates,
                    "configured model capacity mismatch",
                )?;
            }
            baselines::comparison_threshold(&p.attack_threshold)?;
        }
        let server: Server =
            serde_json::from_value(self.server.clone()).map_err(|e| error(e.to_string()))?;
        // Full schema2 receipt validation belongs to the existing Python live
        // process owner/facade. Never reinterpret it as historical schema1.
        ensure(
            self.runtime_evidence["schema_version"].as_u64() == Some(2)
                && self.runtime_evidence["action_contract"] == config.action_contract
                && self.runtime_evidence["source"]["dirty"] == false
                && self.runtime_evidence["source"]["revision"]
                    == config.action_contract["simulator_revision"]
                && self.runtime_evidence["binary"]["sha256"]
                    == config.simulator_binary_sha256()
                && self.runtime_evidence["build"]["spec_inventory_sha256"]
                    == config.action_contract["spec_inventory_sha256"]
                && self.runtime_evidence["executed"]["sha256"]
                    == self.runtime_evidence["binary"]["sha256"]
                && self.runtime_evidence["executed"]["pid"]
                    .as_u64()
                    .is_some_and(|p| p > 0),
            "actual executed shared Simulator receipt required",
        )?;
        if self.server.get("shared").is_some() {
            let profile = super::wire_profile_for_runtime(&config.action_contract)?;
            self.shared_authorization = server.shared_authorization(&self.episode, profile, credentials)?;
            ensure(self.shared_authorization.is_some(), "invalid shared TestServer binding")?;
        }
        Ok(())
    }
}

/// Policy interface is scoped to one participant's input, table and own state.
/// It has no HTTP, routing, storage, rejection diagnostics or other seat access.
trait OwnPolicy: Send {
    fn select(
        &mut self,
        input: &Input,
        config: &Config,
        table: CandidateTable<'_>,
    ) -> Result<Option<usize>>;
    fn state(&self) -> Value;
    fn snapshot(&self) -> capture::PolicySnapshot;
}
struct Baseline {
    kind: String,
    rng: PythonRng,
    refresh: RefreshState,
    threshold: u64,
}
impl OwnPolicy for Baseline {
    fn select(
        &mut self,
        input: &Input,
        config: &Config,
        table: CandidateTable<'_>,
    ) -> Result<Option<usize>> {
        Ok(Some(match self.kind.as_str() {
            "random" => self.rng.range(table.kinds.len() as u64)? as usize,
            "heuristic" => baselines::heuristic(input, config, &table.proposals())?,
            "refresh" => self
                .refresh
                .select_owned(input, config, table, self.threshold)?,
            _ => unreachable!(),
        }))
    }
    fn state(&self) -> Value {
        json!({"rng":self.rng.state(),"refresh":self.refresh})
    }

    fn snapshot(&self) -> capture::PolicySnapshot {
        capture::PolicySnapshot::Baseline {
            rng: Box::new(self.rng.clone()),
            refresh: self.refresh.snapshot(),
        }
    }
}
struct Inference;
impl OwnPolicy for Inference {
    fn select(&mut self, _: &Input, _: &Config, _: CandidateTable<'_>) -> Result<Option<usize>> {
        Ok(None)
    }
    fn state(&self) -> Value {
        Value::Null
    }
    fn snapshot(&self) -> capture::PolicySnapshot {
        capture::PolicySnapshot::Inference
    }
}
struct Participant {
    history: History,
    search: PythonRng,
    policy: Box<dyn OwnPolicy>,
    spec: PolicySpec,
    decisions: usize,
    accepted: Vec<Value>,
}
impl Participant {
    #[cfg(test)]
    fn new(actor: u8, episode: String, spec: PolicySpec, profile: WireProfile) -> Result<Self> {
        Self::new_prepared(actor, episode, spec, profile, None)
    }

    fn new_prepared(
        actor: u8,
        episode: String,
        spec: PolicySpec,
        profile: WireProfile,
        prepared: Option<&super::PreparedActorInputs>,
    ) -> Result<Self> {
        let policy: Box<dyn OwnPolicy> = if spec.learned() {
            Box::new(Inference)
        } else {
            Box::new(Baseline {
                kind: spec.kind.clone(),
                rng: PythonRng::seed(spec.seed),
                refresh: RefreshState::default(),
                threshold: baselines::comparison_threshold(&spec.attack_threshold)?,
            })
        };
        let (history, seed) = if let Some(prepared) = prepared {
            (
                History::new_deferred(actor, episode, profile, prepared.event_recipe.clone()),
                prepared.search_seeds[usize::from(actor - 1)],
            )
        } else {
            (
                History::new_for_profile(actor, episode, profile)?,
                search_seed(spec.seed)?,
            )
        };
        Ok(Self {
            history,
            search: PythonRng::seed(seed),
            policy,
            spec,
            decisions: 0,
            accepted: vec![],
        })
    }
    fn limits(&self) -> Limits {
        self.spec.limits.clone().unwrap_or(Limits {
            max_decisions: usize::MAX,
            max_episode_events: i32::MAX as usize,
            max_interval_events: 65536,
            max_candidates: 65536,
            max_positions: 18,
            aggregate_window: 128,
        })
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct GameReport {
    pub episode: String,
    pub game: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shared_slot: Option<SharedSlotReceipt>,
    pub end_kind: String,
    pub outcome: Value,
    pub simulator_abort_reason: Option<String>,
    pub decisions: usize,
    pub error: Option<String>,
    pub cleanup_errors: Vec<String>,
    pub storage_accepted: bool,
    pub inference_released: bool,
}

impl GameReport {
    pub(super) fn evaluation_seat_accepted(&self) -> bool {
        self.end_kind == "natural"
            && self.shared_slot.is_some()
            && self.error.is_none()
            && self.cleanup_errors.is_empty()
            && self.storage_accepted
            && self.inference_released
    }
}

struct Actor {
    profile: WireProfile,
    spec: GameSpec,
    http: Http,
    game: Option<String>,
    seats: [Participant; 2],
    report: GameReport,
    final_observations: Vec<Value>,
    replays: Vec<Value>,
    training: [Option<Trajectory>; 2],
    history_recording: Option<storage::Reservation>,
}

enum DecisionFrame {
    Wire(Value, Value),
    Deferred(DeferredFrame),
}

impl DecisionFrame {
    fn value(&self) -> &Value {
        match self {
            Self::Wire(frame, _) => frame,
            Self::Deferred(frame) => frame.value(),
        }
    }
}

enum DecisionSearch {
    Wire(Generated),
    Deferred(DeferredGenerated),
}

impl DecisionSearch {
    fn table(&self) -> CandidateTable<'_> {
        match self {
            Self::Wire(generated) => (&generated.table).into(),
            Self::Deferred(generated) => generated.into(),
        }
    }
}

enum ActionResponse {
    Wire(Value),
    Deferred(ActAck),
}

impl ActionResponse {
    fn value(&self) -> &Value {
        match self {
            Self::Wire(value) => value,
            Self::Deferred(ack) => ack.value(),
        }
    }
}
fn command_id() -> Result<String> {
    use std::io::Read;
    let mut b = [0u8; 16];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut b)?;
    b[6] = (b[6] & 15) | 64;
    b[8] = (b[8] & 63) | 128;
    let h: String = b.iter().map(|v| format!("{v:02x}")).collect();
    Ok(format!(
        "{}-{}-{}-{}-{}",
        &h[..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..]
    ))
}
fn action(frame: &Value, table: CandidateTable<'_>, index: usize) -> Result<Value> {
    ensure(
        index < table.kinds.len(),
        "selected candidate outside own table",
    )?;
    let slots = &table.slots[table.offsets[index]..table.offsets[index + 1]];
    let refs = &frame["payload"]["observation"]["own"]["cards"];
    let elements = slots.iter().map(|i| refs[*i]["card_ref"].clone()).collect();
    let action = action_from_parts(
        &table.kinds[index],
        &table.targets[index],
        frame["actor"].as_u64().unwrap(),
        elements,
        &table.numerics[index],
        &table.presence[index],
    )?;
    card_instance::action_value2(&action, Some(&frame["payload"]["observation"]))?;
    Ok(action)
}

// Both callers bind these fields to their own validated frame and candidate row.
pub(super) fn action_from_parts(
    kind: &str,
    target: &str,
    actor: u64,
    elements: Vec<Value>,
    numerics: &[i64; 4],
    presence: &[bool; 4],
) -> Result<Value> {
    let mut a = json!({"type":kind});
    match kind {
        "play_sequence" | "respond" => a["ordered_card_refs"] = json!(elements),
        "discard" | "sacrifice" => a["card_refs"] = json!(elements),
        "exchange" | "sell" | "buy" | "invoke_phenomenon" => {
            a["card_ref"] = elements[0].clone();
            if kind == "sell" {
                a["sold_card_ref"] = elements[1].clone();
            }
        }
        "pray" | "buy_decision" => {}
        _ => return Err(error("unknown typed candidate")),
    }
    if target != "omitted" {
        a["target"] = json!(if target == "self" { actor } else { 3 - actor });
    }
    for (i, k) in ["hp", "mp", "money", "accept"].iter().enumerate() {
        if presence[i] {
            a[*k] = if i == 3 {
                json!(numerics[i] == 1)
            } else {
                json!(numerics[i])
            };
        }
    }
    Ok(a)
}
impl Actor {
    fn new(mut spec: GameSpec, client: reqwest::Client) -> Result<Self> {
        let profile = super::wire_profile_for_runtime(spec.actions.require("action_contract")?)?;
        let http = Http::new(
            client,
            serde_json::from_value(spec.server.clone()).map_err(|e| error(e.to_string()))?,
            spec.deadline,
            profile,
            spec.shared_authorization.take(),
            spec.prepared.is_some(),
        )?;
        let seats = [
            Participant::new_prepared(
                1,
                spec.episode.clone(),
                spec.policies[0].clone(),
                profile,
                spec.prepared.as_deref(),
            )?,
            Participant::new_prepared(
                2,
                spec.episode.clone(),
                spec.policies[1].clone(),
                profile,
                spec.prepared.as_deref(),
            )?,
        ];
        let report = GameReport {
            episode: spec.episode.clone(),
            game: None,
            shared_slot: None,
            end_kind: "incomplete".into(),
            outcome: Value::Null,
            simulator_abort_reason: None,
            decisions: 0,
            error: None,
            cleanup_errors: vec![],
            storage_accepted: false,
            inference_released: false,
        };
        Ok(Self {
            profile,
            spec,
            http,
            game: None,
            seats,
            report,
            final_observations: vec![],
            replays: vec![],
            training: [None, None],
            history_recording: None,
        })
    }
    async fn play(
        &mut self,
        dispatcher: &Arc<Dispatcher>,
        storage: &Arc<Mailbox>,
        cancel: &super::scheduler::Cancellation,
        journal: &mut Option<storage::rollout::ActorJournal>,
        prejoin: Option<PrejoinAdmission>,
        join_started: &mut bool,
    ) -> Result<()> {
        if prejoin.is_none() {
            ensure(
                self.spec.prepared.is_some() == journal.is_some(),
                "prepared game and actor Journal must agree",
            )?;
            if let Some(journal) = journal.as_ref() {
                journal.check_context(&self.spec)?;
            }
        }
        self.http.attest().await?;
        let definitions = if let Some(cache) = &self.spec.shared_catalog {
            load_pair_catalog(cache, self.spec.deadline, self.http.catalog()).await?
        } else {
            Arc::new(self.http.catalog().await?)
        };
        let (game, receipt) = self.http.create().await?;
        dispatcher.metrics.game_lifecycle(&self.spec.episode, "created_ns");
        self.game = Some(game.clone());
        self.report.game = Some(game.clone());
        self.report.shared_slot = receipt;
        self.http.attest().await?; // Required post-Create-before-Join fence.
        if let Some(admission) = prejoin {
            // Activation has checked every Journal against this exact wave.
            *journal = Some(admission.wait(self.spec.deadline).await?);
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            if crate::budget::monotonic() >= self.spec.deadline {
                return Err(Error::Deadline);
            }
        }
        self.training = std::array::from_fn(|seat| {
            self.spec.records_learner(seat as u8 + 1)
                .then(|| Trajectory::new(storage.account().account))
        });
        *join_started = true;
        for viewer in [1, 2] {
            self.http.join(&game, &command_id()?, viewer).await?;
        }
        dispatcher.metrics.game_lifecycle(&self.spec.episode, "joined_ns");
        let legacy_config;
        let legacy_costs;
        let prepared = self.spec.prepared.as_deref();
        let (config, costs) = if let Some(prepared) = prepared {
            (
                prepared.config.as_ref(),
                prepared.costs.each_ref().map(Arc::as_ref),
            )
        } else {
            legacy_config = Config::parse(&self.spec.actions, &self.spec.rules)?;
            legacy_costs = [
                Costs::parse(self.spec.policies[0].effective_costs(&self.spec.numeric_costs))?,
                Costs::parse(self.spec.policies[1].effective_costs(&self.spec.numeric_costs))?,
            ];
            (&legacy_config, legacy_costs.each_ref())
        };
        let budget = Budget::new(12usize << 30);
        let control = Control::new(f64::MAX)?;
        let typed_capture = storage.native_rollout_active();
        let mut obs = self.http.observe(&game, 1).await?;
        loop {
            if !obs["result"].is_null() {
                dispatcher.metrics.game_lifecycle(&self.spec.episode, "terminal_ns");
                self.report.end_kind = "natural".into();
                self.report.outcome = obs["result"].clone();
                break;
            }
            if self.report.decisions >= self.spec.max_decisions {
                self.report.end_kind = "truncated".into();
                return Err(error("decision_limit"));
            }
            let actor = obs["current_player"].integer(1, 2)? as u8;
            if obs["viewer_player_id"] != actor {
                obs = self.http.observe(&game, actor).await?;
            }
            ensure(
                obs["actionable"] == true,
                "unsupported non-actionable actor",
            )?;
            let observation_bytes = self.http.last_response_len();
            let seat_index = usize::from(actor - 1);
            let seat = &mut self.seats[seat_index];
            let mut limits = seat.limits();
            if prepared.is_some() && seat.spec.limits.is_none() {
                limits.max_interval_events = BASELINE_JOURNAL_INTERVAL_EVENTS;
                limits.max_episode_events = BASELINE_JOURNAL_EPISODE_EVENTS;
            }
            ensure(
                seat.decisions < limits.max_decisions,
                "configured own model decision capacity exceeded",
            )?;
            let (events, cursor) = self
                .http
                .events(
                    &game,
                    actor,
                    seat.history.cursor.clone(),
                    limits
                        .max_interval_events
                        .min(limits.max_episode_events - seat.history.events.len()),
                )
                .await?;
            let event_bytes = if events.is_empty() {
                0
            } else {
                self.http.last_response_len()
            };
            if prepared.is_some() && event_bytes > 0 {
                storage.retain_actor_history(
                    &mut self.history_recording,
                    event_bytes,
                    self.spec.deadline,
                )?;
            }
            seat.history.append(
                events,
                cursor,
                limits.max_episode_events,
                limits.max_interval_events,
            )?;
            let options = self.http.options(&game, actor).await?;
            let frame_bytes = observation_bytes * 2
                + self.http.last_response_len()
                + definitions.definition_bytes(&obs);
            let frame = if prepared.is_some() {
                DecisionFrame::Deferred(seat.history.deferred_frame(obs, options, &definitions)?)
            } else {
                let (frame, delta) = seat.history.frame(obs, options, &definitions)?;
                DecisionFrame::Wire(frame, delta)
            };
            let input = match &frame {
                DecisionFrame::Wire(frame, _) => seat.history.input(frame, config)?,
                DecisionFrame::Deferred(frame) => seat.history.deferred_input(frame, config)?,
            };
            let search_before = prepared.is_none().then(|| seat.search.state());
            let policy_before = prepared.is_none().then(|| seat.policy.state());
            let deferred_policy_before = prepared.is_some().then(|| seat.policy.snapshot());
            let mut clock = search::Clock::parse(&self.spec.clock)?;
            let generated = if let Some(prepared) = prepared {
                DecisionSearch::Deferred(search::generate_deferred(
                    &input,
                    config,
                    costs[seat_index],
                    &prepared.search[seat_index],
                    &mut seat.search,
                    &mut clock,
                )?)
            } else {
                DecisionSearch::Wire(search::generate_typed(
                    &input,
                    config,
                    &self.spec.rules,
                    costs[seat_index],
                    &mut seat.search,
                    &mut clock,
                )?)
            };
            let table = generated.table();
            ensure(
                table.kinds.len() <= limits.max_candidates,
                "configured candidate capacity exceeded",
            )?;
            let mut scores = None;
            let mut training_row = None;
            let selected = if let Some(index) = seat.policy.select(&input, config, table)? {
                index
            } else {
                let learner = self.training[seat_index].is_some();
                let row =
                    if let (DecisionFrame::Deferred(frame), DecisionSearch::Deferred(generated)) =
                        (&frame, &generated)
                    {
                        let recipe = prepared.expect("deferred inputs").serving[seat_index]
                            .as_deref()
                            .expect("deferred serving recipe");
                        let account = if learner {
                            let trajectory =
                                self.training[seat_index].as_mut().expect("explicit learner trajectory");
                            trajectory.reserve_next()?;
                            Some(trajectory.account())
                        } else {
                            None
                        };
                        let (serving, kept) = ServingRow::build_deferred(
                            frame,
                            &seat.history.events,
                            &input,
                            config,
                            generated,
                            recipe,
                            limits.max_positions,
                            &budget,
                            &control,
                            account,
                        )?;
                        training_row = kept;
                        serving
                    } else if let CandidateTable::Persisted(table) = table {
                        if learner {
                            let training =
                                self.training[seat_index].as_mut().expect("explicit learner trajectory");
                            training.reserve_next()?;
                            let (serving, kept) = ServingRow::build_training(
                                frame.value(),
                                &seat.history.events,
                                &input,
                                config,
                                table,
                                limits.aggregate_window,
                                limits.max_positions,
                                &budget,
                                &control,
                                training.account(),
                            )?;
                            training_row = Some(kept);
                            serving
                        } else {
                            ServingRow::build_owned(
                                frame.value(),
                                &seat.history.events,
                                &input,
                                config,
                                table,
                                limits.aggregate_window,
                                limits.max_positions,
                                &budget,
                                &control,
                            )?
                        }
                    } else {
                        unreachable!("decision input and search use the same preparation")
                    };
                    let mut measurement = super::metrics::InferenceSpan::new(&dispatcher.metrics);
                    let identity = Identity {
                        run: self.spec.run.clone(),
                        trial: self.spec.trial.clone(),
                        game: game.clone(),
                        player: actor,
                        epoch: seat.spec.epoch,
                        request: seat.decisions as u64,
                        revision: input.revision,
                        checkpoint: seat.spec.checkpoint.clone().unwrap(),
                        deadline: self.spec.deadline,
                    };
                    let result = async {
                    let (_, handle) = dispatcher
                        .enqueue_async(identity.clone(), row, seat.spec.seed)
                        .await?;
                    let answer = handle.wait_async(self.spec.deadline).await?;
                    ensure(
                        answer.identity == identity,
                        "own inference answer identity mismatch",
                    )?;
                    Ok::<_, crate::error::Error>(answer)
                }
                .await;
                measurement.finish(&result);
                let answer = result?;
                let selected = answer.sample;
                scores = Some(capture::Scores {
                    identity: answer.identity,
                    logprob: f64::from(answer.logs[selected]),
                    sample: selected,
                    value: f64::from(answer.value),
                });
                selected
            };
            // Immutable validated pending and writer custody precede the first Act.
            let command_id = command_id()?;
            let command;
            let owned_capture;
            let (command, scores) = match (frame, generated) {
                (DecisionFrame::Deferred(frame), DecisionSearch::Deferred(generated)) => {
                    let journal = journal.as_mut().expect("bound actor Journal");
                    let capture = capture::DeferredPending::new(
                        frame,
                        generated,
                        selected,
                        scores,
                        command_id,
                        deferred_policy_before.expect("deferred policy state"),
                        seat.policy.snapshot(),
                        frame_bytes,
                        event_bytes,
                    )?;
                    journal.accept_action(storage, cancel, &self.spec, &game, actor, capture)?;
                    let pending = journal.pending();
                    (pending.command(), pending.scores())
                }
                (DecisionFrame::Wire(frame, delta), DecisionSearch::Wire(generated)) => {
                    command = json!({"command_id":command_id,"expected_revision":input.revision,
                   "action":action(&frame,(&generated.table).into(),selected)?});
                    let search_before = search_before.expect("legacy search state");
                    let policy_before = policy_before.expect("legacy policy state");
                    let search_after = seat.search.state();
                    let policy_after = seat.policy.state();
                    if typed_capture {
                        owned_capture =
                            Arc::new(capture::OwnedAction::Pending(capture::OwnedPending {
                                schema: "rust-player-pending-v1",
                                run: self.spec.run.clone(),
                                trial: self.spec.trial.clone(),
                                game: game.clone(),
                                episode: self.spec.episode.clone(),
                                actor,
                                frame,
                                delta,
                                generated,
                                selected,
                                scores,
                                command,
                                search_rng_before: search_before,
                                search_rng_after: search_after,
                                policy_state_before: policy_before,
                                policy_state_after: policy_after,
                                sampling_seed: seat.spec.seed,
                                policy: seat.spec.clone(),
                            }));
                        storage
                            .publish_action(&owned_capture, self.spec.deadline)
                            .await?;
                        match &*owned_capture {
                            capture::OwnedAction::Pending(pending) => {
                                (&pending.command, pending.scores.as_ref())
                            }
                            capture::OwnedAction::Ack(_) => unreachable!("published pending"),
                        }
                    } else {
                        let pending = capture::Pending {
                            schema: "rust-player-pending-v1",
                            run: &self.spec.run,
                            trial: &self.spec.trial,
                            game: &game,
                            episode: &self.spec.episode,
                            actor,
                            frame: &frame,
                            delta: &delta,
                            generated: (&generated).into(),
                            selected,
                            scores: scores.as_ref(),
                            command: &command,
                            search_rng_before: &search_before,
                            search_rng_after: &search_after,
                            policy_state_before: &policy_before,
                            policy_state_after: &policy_after,
                            sampling_seed: seat.spec.seed,
                            policy: &seat.spec,
                        };
                        storage
                            .publish(
                                "pending",
                                &self.spec.episode,
                                &game,
                                &pending,
                                None,
                                self.spec.deadline,
                            )
                            .await?;
                        (&command, scores.as_ref())
                    }
                }
                _ => unreachable!("decision input and search use the same preparation"),
            };
            let response = if prepared.is_some() {
                ActionResponse::Deferred(
                    self.http
                        .act_deferred(&game, actor, command, seat.history.event_recipe())
                        .await?,
                )
            } else if typed_capture {
                ActionResponse::Wire(
                    self.http
                        .act_with_recipe(&game, actor, command, Some(seat.history.event_recipe()))
                        .await?,
                )
            } else {
                ActionResponse::Wire(self.http.act(&game, actor, command).await?)
            };
            let ack = response.value();
            if ack["status"] != "aborted"
                && let Some(row) = training_row
            {
                let scores = scores.expect("accepted learner MLP inference");
                self.training[seat_index].as_mut().expect("explicit learner trajectory")
                    .accept(row, scores.identity.request, scores.sample, scores.logprob, scores.value);
            }
            if ack["status"] == "terminal" {
                dispatcher.metrics.game_lifecycle(&self.spec.episode, "terminal_ns");
                self.report.end_kind = "natural".into();
                self.report.outcome = ack["result"].clone();
            } else if ack["status"] == "aborted" {
                self.report.end_kind = "aborted".into();
            }
            seat.accepted.push(command["action"].clone());
            seat.decisions += 1;
            self.report.decisions += 1;
            let active = ack["status"] == "active";
            match response {
                ActionResponse::Deferred(ack) => {
                    journal
                        .as_mut()
                        .expect("bound actor Journal")
                        .accept_ack(storage, cancel, ack)?;
                }
                ActionResponse::Wire(ack) if typed_capture => {
                    let owned_ack = Arc::new(capture::OwnedAction::Ack(capture::OwnedAck {
                        schema: "rust-player-ack-v1",
                        game: game.clone(),
                        episode: self.spec.episode.clone(),
                        actor,
                        command: command.clone(),
                        acknowledgement: ack,
                    }));
                    storage
                        .publish_action(&owned_ack, self.spec.deadline)
                        .await?;
                }
                ActionResponse::Wire(ack) => {
                    let record = capture::Ack {
                        schema: "rust-player-ack-v1",
                        game: &game,
                        episode: &self.spec.episode,
                        actor,
                        command,
                        acknowledgement: &ack,
                    };
                    storage
                        .publish(
                            "ack",
                            &self.spec.episode,
                            &game,
                            &record,
                            None,
                            self.spec.deadline,
                        )
                        .await?;
                }
            }
            if !active {
                break;
            }
            obs = self.http.observe(&game, actor).await?;
            tokio::task::yield_now().await;
        }
        Ok(())
    }
    async fn cleanup(
        &mut self,
        dispatcher: &Arc<Dispatcher>,
        cancel: &super::scheduler::Cancellation,
    ) {
        self.http.deadline = self.spec.cleanup_deadline;
        let Some(game) = self.game.clone() else {
            self.report.inference_released = true;
            return;
        };
        // Ended actor never readmits. Retirement erases private sampling state;
        // release waits actual exported service leases, not merely actor promises.
        for actor in [1, 2] {
            let p = &self.spec.policies[(actor - 1) as usize];
            let identity = Identity {
                run: self.spec.run.clone(),
                trial: self.spec.trial.clone(),
                game: game.clone(),
                player: actor,
                epoch: p.epoch,
                request: 0,
                revision: 0,
                checkpoint: p.checkpoint.clone().unwrap_or_default(),
                deadline: self.http.deadline,
            };
            if let Err(e) = dispatcher.retire(&identity) {
                self.report.cleanup_errors.push(e.to_string());
            }
        }
        let mut closures = vec![];
        for viewer in [1, 2] {
            match self.http.observe(&game, viewer).await {
                Ok(obs) => {
                    if !self.report.outcome.is_null() && obs["result"] != self.report.outcome {
                        self.report
                            .cleanup_errors
                            .push("terminal participant result mismatch".into());
                    }
                    self.final_observations.push(obs);
                }
                Err(e) => self
                    .report
                    .cleanup_errors
                    .push(format!("observe seat{viewer}: {e}")),
            }
            match self.http.replay(&game, viewer).await {
                Ok(replay) => {
                    let accepted: Vec<_> =
                        self.seats[(viewer - 1) as usize].accepted.iter().collect();
                    match card_instance::reconcile_replay_for_profile_with_recipe(
                        &replay,
                        &game,
                        viewer as i128,
                        &accepted,
                        &self.report.outcome,
                        &Budget::new(12usize << 30),
                        &Control::new(f64::MAX).unwrap(),
                        self.profile,
                        self.spec.prepared.as_ref().map(|p| p.event_recipe.as_ref()),
                    ) {
                        Ok(closure) => {
                            closures.push(closure.cloned());
                        }
                        Err(e) => self
                            .report
                            .cleanup_errors
                            .push(format!("Replay seat{viewer}: {e}")),
                    };
                    self.replays.push(replay);
                }
                Err(e) => self
                    .report
                    .cleanup_errors
                    .push(format!("Replay seat{viewer}: {e}")),
            }
        }
        if closures.len() == 2 {
            if closures[0] != closures[1] {
                self.report
                    .cleanup_errors
                    .push("participant Replay closure identities disagree".into());
            } else if let Some(closure) = &closures[0] {
                if self.report.outcome.is_null() {
                    if closure["type"] == "aborted" {
                        let reason = closure["reason"].as_str().unwrap();
                        self.report.simulator_abort_reason = Some(reason.into());
                        self.report.end_kind = if reason == "turn_limit_exceeded" {
                            "truncated"
                        } else {
                            "aborted"
                        }
                        .into();
                    } else {
                        self.report.cleanup_errors.push(
                            "terminal Replay cannot fabricate an unknown natural outcome".into(),
                        );
                    }
                }
            } else if self.report.end_kind == "aborted" {
                self.report
                    .cleanup_errors
                    .push("simulator abort lacks reconciled closure evidence".into());
            }
        }
        if let Err(e) = self.http.delete(&game).await {
            self.report.cleanup_errors.push(format!("Delete: {e}"));
        }
        let sequence = dispatcher.requires_retirement_ack();
        let (run, trial, deadline) = (&self.spec.run, &self.spec.trial, self.http.deadline);
        let release = if sequence {
            dispatcher.release_game_sequence(run, trial, &game, deadline).await
        } else {
            dispatcher.release_game_async(run, trial, &game, deadline).await
        };
        match release {
            Ok(()) => self.report.inference_released = true,
            Err(e) => {
                if sequence {
                    // The owning scheduler's permit is still held here.
                    // Stop queued and future admissions before this failed
                    // game's temporal bank could be replaced.
                    cancel.cancel();
                    dispatcher.close(e.clone());
                }
                self.report.cleanup_errors.push(format!("inference release: {e}"));
            }
        }
    }
}

pub(super) struct PrejoinAdmission {
    assignment: tokio::sync::oneshot::Receiver<storage::rollout::ActorJournal>,
    join_release: tokio::sync::watch::Receiver<bool>,
}

impl PrejoinAdmission {
    pub(super) fn new(
        assignment: tokio::sync::oneshot::Receiver<storage::rollout::ActorJournal>,
        join_release: tokio::sync::watch::Receiver<bool>,
    ) -> Self {
        Self { assignment, join_release }
    }

    pub(super) async fn wait(mut self, deadline: f64) -> Result<storage::rollout::ActorJournal> {
        let journal = tokio::time::timeout(super::requests::wait_duration(deadline)?, self.assignment)
            .await.map_err(|_| Error::Deadline)?.map_err(|_| Error::Cancelled)?;
        // A busy HTTP actor may arrive after the sender has opened and dropped
        // the gate. wait_for checks the latest value even on that closed channel.
        let open = tokio::time::timeout(super::requests::wait_duration(deadline)?,
            self.join_release.wait_for(|open| *open))
            .await.map_err(|_| Error::Deadline)?.map_err(|_| Error::Cancelled)?;
        drop(open);
        Ok(journal)
    }
}

pub(super) async fn run(
    spec: GameSpec,
    client: reqwest::Client,
    dispatcher: Arc<Dispatcher>,
    storage: Arc<Mailbox>,
    cancel: Arc<super::scheduler::Cancellation>,
    mut journal: Option<storage::rollout::ActorJournal>,
    prejoin: Option<PrejoinAdmission>,
) -> GameReport {
    let episode = spec.episode.clone();
    let is_prejoin = prejoin.is_some();
    let mut actor = match Actor::new(spec, client) {
        Ok(v) => v,
        Err(e) => {
            if journal.is_some() || is_prejoin {
                cancel.cancel();
                storage.close(e.clone());
            }
            return GameReport {
                episode,
                game: None,
                shared_slot: None,
                end_kind: "incomplete".into(),
                outcome: Value::Null,
                simulator_abort_reason: None,
                decisions: 0,
                error: Some(e.to_string()),
                cleanup_errors: vec![],
                storage_accepted: false,
                inference_released: false,
            };
        }
    };
    actor.http.metrics = Some(dispatcher.metrics.clone());
    let mut join_started = false;
    let result = tokio::select! {biased;_=cancel.wait()=>Err(Error::Cancelled),
        result=actor.play(&dispatcher,&storage,&cancel,&mut journal,prejoin,&mut join_started)=>result};
    if let Err(e) = result {
        if matches!(e, Error::ResourceLimit(_)) {
            cancel.cancel();
            storage.close(e.clone());
        }
        if actor.report.outcome.is_null()
            && actor.report.end_kind != "aborted"
            && actor.report.end_kind != "truncated"
        {
            actor.report.end_kind = match e {
                Error::Cancelled => "cancelled",
                Error::Deadline => "truncated",
                _ => "incomplete",
            }
            .into();
        }
        actor.report.error = Some(e.to_string());
    }
    if is_prejoin && !join_started {
        // A stopped Create request may have committed without a reply. The
        // shared host owns those slot tasks through graceful shutdown.
        cancel.cancel();
        storage.close(error("prejoin ended before Join"));
        if let Some(game) = actor.game.as_deref() {
            actor.http.deadline = actor.spec.cleanup_deadline;
            if let Err(e) = actor.http.delete(game).await {
                actor.report.cleanup_errors.push(format!("prejoin Delete: {e}"));
            }
        }
        // There were no participants or inference routes. This diagnostic
        // report must not be mistaken for a published terminal Journal.
        actor.report.inference_released = true;
        return actor.report;
    }
    dispatcher.metrics.game_lifecycle(&episode, "play_ended_ns");
    actor.cleanup(&dispatcher, &cancel).await;
    let game = actor.game.as_deref().unwrap_or("");
    let healthy = actor.report.end_kind == "natural"
        && actor.report.error.is_none()
        && actor.report.cleanup_errors.is_empty()
        && actor.report.inference_released
        && actor.replays.len() == 2
        && actor.final_observations.len() == 2;
    let deadline = if journal.is_some() && healthy {
        actor.spec.deadline
    } else {
        actor.spec.cleanup_deadline
    };
    let journal = match journal {
        Some(journal) => match journal.seal_turns(
            &storage,
            deadline,
            &actor.spec,
            Some([&actor.seats[0].history, &actor.seats[1].history]),
            if healthy {
                Some(&mut actor.training)
            } else {
                None
            },
        ) {
            Ok(sealed) => Some(sealed),
            Err(error) => {
                cancel.cancel();
                storage.close(error.clone());
                actor
                    .report
                    .cleanup_errors
                    .push(format!("terminal journal conversion: {error}"));
                return actor.report;
            }
        },
        None => None,
    };
    let training = if healthy {
        let mut episodes = Vec::new();
        for (i, trajectory) in actor.training.into_iter().enumerate() {
            if let Some(trajectory) = trajectory {
                match trajectory.finish(&actor.spec, i as u8 + 1, game, &actor.report.outcome) {
                    Ok(episode) => episodes.push(episode),
                    Err(error) => {
                        actor.report.error = Some(error.to_string());
                        episodes.clear();
                        break;
                    }
                }
            }
        }
        (!episodes.is_empty()).then_some(episodes)
    } else {
        None
    };
    let release_key = if actor.report.inference_released && actor.report.cleanup_errors.is_empty() {
        Some((
            actor.spec.run.clone(),
            actor.spec.trial.clone(),
            episode.clone(),
        ))
    } else {
        None
    };
    let terminal = capture::Terminal {
        schema: "rust-player-terminal-v1",
        report: &actor.report,
        run: &actor.spec.run,
        trial: &actor.spec.trial,
        episode: &actor.spec.episode,
        game: &actor.game,
        runtime_evidence: &actor.spec.runtime_evidence,
        actions: &actor.spec.actions,
        rules: &actor.spec.rules,
        numeric_costs: &actor.spec.numeric_costs,
        clock: &actor.spec.clock,
        policies: &actor.spec.policies,
        terminal_observations: &actor.final_observations,
        replays: &actor.replays,
        banks: [(&actor.seats[0]).into(), (&actor.seats[1]).into()],
    };
    let http_diagnostics = storage::TerminalHttpDiagnostics {
        facts: actor.http.facts,
        abnormal: actor.report.end_kind != "natural"
            || actor.report.error.is_some()
            || !actor.report.cleanup_errors.is_empty()
            || !actor.report.inference_released,
    };
    // Cancellation/failure still reports the explicit final diagnostics through
    // the seam if it remains open; no manufactured archive success.
    match storage
        .publish_terminal(&episode, game, &terminal, release_key, deadline,
            training, Some(http_diagnostics), journal)
        .await
    {
        Ok(()) => {
            dispatcher.metrics.game_lifecycle(&episode, "terminal_storage_ack_ns");
            actor.report.storage_accepted = true;
        }
        Err(e) => {
            cancel.cancel();
            storage.close(e.clone());
            actor
                .report
                .cleanup_errors
                .push(format!("terminal handoff: {e}"));
        }
    };
    actor.report
}


#[cfg(test)]
mod pair_catalog_tests {
    use super::*;
    use crate::budget::monotonic;
    use std::future::{pending, ready};

    #[tokio::test(flavor = "current_thread")]
    async fn catalog_wait_uses_own_deadline_and_failed_owner_does_not_poison_pair() {
        let catalog = SharedCatalog::default();
        let cell = catalog.clone();
        let (started, entered) = tokio::sync::oneshot::channel();
        let initializer = tokio::spawn(async move {
            load_pair_catalog(&cell, monotonic() + 2., async {
                started.send(()).unwrap();
                pending().await
            }).await
        });
        entered.await.unwrap();
        assert!(matches!(load_pair_catalog(&catalog, monotonic() + 0.01, async {
            panic!("waiting caller cannot replace live initializer");
        }).await, Err(Error::Deadline)));
        assert!(!initializer.is_finished());
        initializer.abort();
        assert!(
            initializer
                .await
                .is_err_and(|failure| failure.is_cancelled())
        );
        assert!(
            load_pair_catalog(
                &catalog,
                monotonic() + 2.,
                ready(Err(error("invalid catalog")))
            )
            .await
            .is_err()
        );
        let validated = load_pair_catalog(
            &catalog,
            monotonic() + 2.,
            ready(VerifiedCatalog::from_definitions(json!({"pinned":true}))),
        )
        .await
        .unwrap();
        let shared = load_pair_catalog(&catalog, monotonic() + 2., async {
            panic!("validated catalog must be reused");
        }).await.unwrap();
        assert!(Arc::ptr_eq(&validated, &shared));
    }
}
