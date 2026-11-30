//! Own-participant event bank and corrected-layout decision continuity.
use super::{Config, Input, VisibleEvent, ensure};
use crate::{
    budget::{Budget, BudgetVec, Control},
    error::Result,
    json::{Value, ValueExt},
    structured_journal::{self, card_instance::{self, WireProfile}},
    structured_tokens::Recipe,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::sync::Arc;

pub struct History {
    pub actor: u8,
    pub episode: String,
    pub events: Vec<Value>,
    pub cursor: Option<String>,
    binding: HistoryBinding,
    typed: Arc<Vec<VisibleEvent>>,
    last: usize,
    revision: Option<u64>,
    budget: Arc<Budget>,
    profile: WireProfile,
    recipe: Arc<Recipe>,
}

enum HistoryBinding {
    Persisted(Arc<Vec<[u8; 32]>>),
    Deferred(Arc<()>),
}

#[derive(Clone, Debug)]
pub(super) struct FramePosition {
    owner: Arc<()>,
    pub(super) revision: u64,
    start: usize,
    end: usize,
}

impl FramePosition {
    pub(super) fn same_owner(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.owner, &other.owner)
    }

    pub(super) fn same_frame(&self, other: &Self) -> bool {
        self.same_owner(other) && self.revision == other.revision
    }
}

pub(super) struct DeferredFrame {
    position: FramePosition,
    frame: Value,
}

impl DeferredFrame {
    pub(super) fn value(&self) -> &Value {
        &self.frame
    }

    pub(super) fn position(&self) -> &FramePosition {
        &self.position
    }
}

pub(super) struct SealedFrame {
    frame: DeferredFrame,
    delta: Value,
    encoded_events: Option<Vec<BudgetVec<u8>>>,
}

impl SealedFrame {
    pub(super) fn into_values(self) -> (Value, Value) {
        (self.frame.frame, self.delta)
    }

    pub(super) fn decision(&self) -> (&FramePosition, &str, &str) {
        (
            &self.frame.position,
            self.frame.frame["frame_hash"].as_str().unwrap(),
            self.frame.frame["boundary"]["prefix_hash"]
                .as_str()
                .unwrap(),
        )
    }

    pub(super) fn take_encoded_events(&mut self) -> Option<Vec<BudgetVec<u8>>> {
        self.encoded_events.take()
    }
}

/// Only the terminal consumer advances this historical SHA-256 chain, once per seat.
pub(super) struct DeferredHistorySeal<'a> {
    source: &'a History,
    owner: &'a Arc<()>,
    chain: [u8; 32],
    end: usize,
    revision: Option<u64>,
    budget: Arc<Budget>,
    control: Control,
}

impl DeferredHistorySeal<'_> {
    pub(super) fn prefix(&self) -> [u8; 32] {
        self.chain
    }

    pub(super) fn seal_with_events(
        &mut self,
        mut deferred: DeferredFrame,
        retain_canonical_events: bool,
    ) -> Result<SealedFrame> {
        let position = &deferred.position;
        ensure(
            Arc::ptr_eq(self.owner, &position.owner)
                && position.start == self.end
                && self
                    .revision
                    .is_none_or(|revision| revision < position.revision),
            "deferred history terminal frontier mismatch",
        )?;
        let previous = structured_journal::event_prefix_text(&self.chain);
        let events = self
            .source
            .events
            .get(position.start..position.end)
            .ok_or_else(|| super::error("deferred history terminal range exceeds bank"))?;
        let mut encoded_events = retain_canonical_events.then(|| Vec::with_capacity(events.len()));
        for event in events {
            if let Some(encoded_events) = &mut encoded_events {
                let bytes = crate::json::canonical(event, &self.budget, &self.control)?;
                let mut hash = Sha256::new();
                hash.update(self.chain);
                hash.update(&*bytes);
                self.chain = hash.finalize().into();
                encoded_events.push(bytes);
            } else {
                self.chain = structured_journal::event_prefix_next(
                    &self.chain,
                    event,
                    &self.budget,
                    &self.control,
                )?;
            }
        }
        let mut delta = event_delta(
            self.source.actor,
            &self.source.episode,
            position.start,
            events.to_vec(),
        );
        bind_frame(
            &mut deferred.frame,
            &mut delta,
            previous,
            &self.chain,
            self.source.profile,
            &self.budget,
            &self.control,
        )?;
        self.end = position.end;
        self.revision = Some(position.revision);
        Ok(SealedFrame {
            frame: deferred,
            delta,
            encoded_events,
        })
    }
}

fn event_delta(actor: u8, episode: &str, start: usize, events: Vec<Value>) -> Value {
    let mut delta = json!({"actor":actor,"episode":episode,"start":start});
    delta["events"] = Value::Array(events);
    delta
}

fn bind_frame(
    frame: &mut Value,
    delta: &mut Value,
    previous: String,
    chain: &[u8; 32],
    profile: WireProfile,
    budget: &Arc<Budget>,
    control: &Control,
) -> Result<()> {
    frame["boundary"]["prefix_hash"] = json!(structured_journal::event_prefix_text(chain));
    frame["interval_start_hash"] = json!(previous);
    delta["previous_hash"] = json!(previous);
    let contract = profile.frame_contract();
    for key in ["input_recipe", "policy_input_version"] {
        frame[key] = contract[key].clone();
    }
    frame["action_contract"] = contract.clone();
    let digest = crate::structured_controls::digest(frame, budget, control)?;
    let fields = frame.as_object_mut().unwrap();
    for key in ["input_recipe", "policy_input_version", "action_contract"] {
        fields.remove(key);
    }
    fields.insert("frame_hash".into(), json!(digest));
    Ok(())
}
impl History {
    pub fn new(actor: u8, episode: String) -> Result<Self> {
        Self::new_for_profile(actor, episode, WireProfile::V2)
    }

    pub(super) fn new_for_profile(actor: u8, episode: String, profile: WireProfile) -> Result<Self> {
        let budget = Budget::new(12usize << 30);
        let c = Control::new(f64::MAX)?;
        let initial = structured_journal::event_prefix_initial(
            actor as i128,
            &json!(episode),
            Some(profile.frame_contract()),
            &budget,
            &c,
        )?;
        let recipe = Arc::new(Recipe::corrected(16, &budget, &c)?);
        Ok(Self::with_binding(
            actor,
            episode,
            profile,
            recipe,
            budget,
            HistoryBinding::Persisted(Arc::new(vec![initial])),
        ))
    }

    pub(super) fn new_deferred(
        actor: u8,
        episode: String,
        profile: WireProfile,
        recipe: Arc<Recipe>,
    ) -> Self {
        Self::with_binding(
            actor,
            episode,
            profile,
            recipe,
            Budget::new(12usize << 30),
            HistoryBinding::Deferred(Arc::new(())),
        )
    }

    pub(super) fn terminal_sealer(
        &self,
        budget: &Arc<Budget>,
        control: &Control,
    ) -> Result<DeferredHistorySeal<'_>> {
        let HistoryBinding::Deferred(owner) = &self.binding else {
            return Err(super::error("deferred history binding required"));
        };
        let chain = structured_journal::event_prefix_initial(
            self.actor as i128,
            &json!(self.episode),
            Some(self.profile.frame_contract()),
            budget,
            control,
        )?;
        Ok(DeferredHistorySeal {
            source: self,
            owner,
            chain,
            end: 0,
            revision: None,
            budget: budget.clone(),
            control: control.clone(),
        })
    }

    fn with_binding(
        actor: u8,
        episode: String,
        profile: WireProfile,
        recipe: Arc<Recipe>,
        budget: Arc<Budget>,
        binding: HistoryBinding,
    ) -> Self {
        Self {
            actor,
            episode,
            events: vec![],
            cursor: None,
            binding,
            typed: Arc::new(vec![]),
            last: 0,
            revision: None,
            budget,
            profile,
            recipe,
        }
    }
    pub(super) fn event_recipe(&self) -> &crate::structured_tokens::Recipe {
        &self.recipe
    }

    pub fn append(
        &mut self,
        events: Vec<Value>,
        cursor: Option<String>,
        max_episode: usize,
        max_interval: usize,
    ) -> Result<()> {
        ensure(
            self.events.len() + events.len() <= max_episode,
            "model episode event capacity exceeded",
        )?;
        ensure(
            self.events.len() + events.len() - self.last <= max_interval,
            "model interval event capacity exceeded",
        )?;
        let c = Control::new(f64::MAX)?;
        let deferred = matches!(self.binding, HistoryBinding::Deferred(_));
        for e in &events {
            if deferred {
                card_instance::owned_event_for_profile(
                    e,
                    &self.recipe,
                    &c,
                    self.profile,
                    Some(self.actor as i128),
                )?;
            } else {
                card_instance::event_for_profile(
                    e,
                    &self.recipe,
                    &self.budget,
                    &c,
                    self.profile,
                    Some(self.actor as i128),
                )?;
            }
        }
        let mut prefixes = match &mut self.binding {
            HistoryBinding::Persisted(prefixes) => Some(
                Arc::get_mut(prefixes)
                    .ok_or_else(|| super::error("own prefix still borrowed by a live decision"))?,
            ),
            HistoryBinding::Deferred(_) => None,
        };
        let typed = Arc::get_mut(&mut self.typed)
            .ok_or_else(|| super::error("own typed events still borrowed by a live decision"))?;
        for e in events {
            if let Some(prefixes) = &mut prefixes {
                let chain = structured_journal::event_prefix_next(
                    prefixes.last().unwrap(),
                    &e,
                    &self.budget,
                    &c,
                )?;
                prefixes.push(chain);
            }
            typed.push(match e["type"].as_str().unwrap() {
                "turn_started" => VisibleEvent::Turn(e["turn"].as_u64().unwrap()),
                "damage_applied" => VisibleEvent::Damage {
                    player: e["player"].as_u64().unwrap() as u8,
                    amount: e["amount"].as_i64().unwrap(),
                },
                _ => VisibleEvent::Other,
            });
            self.events.push(e);
        }
        self.cursor = cursor;
        Ok(())
    }
    pub fn input(&self, frame: &Value, config: &Config) -> Result<Input> {
        ensure(self.profile == config.wire_profile(), "history policy profile mismatch")?;
        let HistoryBinding::Persisted(prefixes) = &self.binding else {
            return Err(super::error("persisted history binding required"));
        };
        Input::from_owned_projection(
            frame,
            &self.events,
            config,
            super::InputBinding::Persisted {
                frame_hash: frame["frame_hash"].as_str().unwrap().into(),
                hashes: prefixes.clone(),
            },
            self.typed.clone(),
        )
    }
    pub(super) fn deferred_input(&self, frame: &DeferredFrame, config: &Config) -> Result<Input> {
        let HistoryBinding::Deferred(owner) = &self.binding else {
            return Err(super::error("deferred history binding required"));
        };
        ensure(
            self.profile == config.wire_profile()
                && Arc::ptr_eq(owner, &frame.position.owner)
                && self.revision == Some(frame.position.revision)
                && self.events.len() == frame.position.end,
            "deferred input history binding mismatch",
        )?;
        Input::from_owned_projection(
            frame.value(),
            &self.events,
            config,
            super::InputBinding::Deferred(frame.position.clone()),
            self.typed.clone(),
        )
    }
    pub fn frame(
        &mut self,
        observation: Value,
        options: Value,
        definitions: &Value,
    ) -> Result<(Value, Value)> {
        let HistoryBinding::Persisted(prefixes) = &self.binding else {
            return Err(super::error("persisted history binding required"));
        };
        let chain = *prefixes.last().unwrap();
        let start = self.last;
        let previous = structured_journal::event_prefix_text(&prefixes[start]);
        let mut frame = self.project_frame(observation, options, definitions)?;
        let mut delta = event_delta(
            self.actor,
            &self.episode,
            start,
            self.events[start..].to_vec(),
        );
        bind_frame(
            &mut frame,
            &mut delta,
            previous,
            &chain,
            self.profile,
            &self.budget,
            &Control::new(f64::MAX)?,
        )?;
        Ok((frame, delta))
    }

    pub(super) fn deferred_frame(
        &mut self,
        observation: Value,
        options: Value,
        definitions: &Value,
    ) -> Result<DeferredFrame> {
        let HistoryBinding::Deferred(owner) = &self.binding else {
            return Err(super::error("deferred history binding required"));
        };
        let owner = owner.clone();
        let start = self.last;
        let frame = self.project_frame(observation, options, definitions)?;
        let position = FramePosition {
            owner,
            revision: self.revision.unwrap(),
            start,
            end: self.last,
        };
        Ok(DeferredFrame { position, frame })
    }

    fn project_frame(
        &mut self,
        observation: Value,
        mut options: Value,
        definitions: &Value,
    ) -> Result<Value> {
        let c = Control::new(f64::MAX)?;
        // Http::observe already validated this exact participant observation.
        ensure(
            observation["viewer_player_id"] == self.actor
                && observation["current_player"] == self.actor
                && observation["actionable"] == true,
            "own actionable HTTP observation required",
        )?;
        let revision = observation["state_revision"].as_u64().unwrap();
        ensure(
            self.revision.is_none_or(|r| revision > r),
            "own decision revision must advance",
        )?;
        ensure(
            options["state_revision"] == revision,
            "ActionOptions observation revision mismatch",
        )?;
        options.closed(&["state_revision", "action_options"], &[])?;
        options["viewer_player_id"] = json!(self.actor);
        ensure(observation["rule_set_version"] == self.profile.rule_set(), "history observation profile mismatch")?;
        card_instance::hints_for_profile(&options, &observation, &c, self.profile)?;
        let cards = observation["own"]["cards"].as_array().unwrap();
        let mut catalog = serde_json::Map::new();
        for card in cards {
            let id = card["definition_id"].as_str().unwrap();
            let definition = definitions
                .get(id)
                .ok_or_else(|| super::error("missing perceived own definition"))?;
            ensure(
                definition["classification"]["definition_class"] == "owned_card"
                    && (card["kind"] == "miracle") == (definition["kind"] == "miracles"),
                "perceived kind/class mismatch",
            )?;
            catalog
                .entry(id.to_owned())
                .or_insert_with(|| definition.clone());
        }
        let boundary = json!({"end":self.events.len()});
        let mut payload =
            json!({"typed_metadata":observation["typed_action_schema"], "history_end":self.cursor});
        payload["observation"] = observation;
        payload["catalog"] = Value::Object(catalog);
        payload["action_options"] = options;
        let mut frame = json!({"actor":self.actor,"episode":self.episode,"revision":revision,"interval_start":self.last,"boundary":boundary});
        frame["payload"] = payload;
        // Frame is generated here from validated HTTP and pinned own definitions.
        self.last = self.events.len();
        self.revision = Some(revision);
        Ok(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prefixes(history: &History) -> &Arc<Vec<[u8; 32]>> {
        let HistoryBinding::Persisted(prefixes) = &history.binding else {
            panic!("expected persisted test history");
        };
        prefixes
    }

    fn input_hashes(input: &Input) -> &Arc<Vec<[u8; 32]>> {
        let super::super::InputBinding::Persisted { hashes, .. } = input.binding() else {
            panic!("expected persisted test input");
        };
        hashes
    }

    #[test]
    fn deferred_owner_restores_saved_frames_and_fixed_clock_search() {
        use super::super::{
            baselines::RefreshState,
            game::storage::Mailbox,
            numeric::{ServingRecipe, ServingRow},
            rng::PythonRng,
            search::{self, Costs, SearchRecipe, Table},
            training::Trajectory,
        };
        let fixture: Value = serde_json::from_slice(include_bytes!(
            "../../../tests/fixtures/rust_player_v5/originals.json"
        ))
        .unwrap();
        let budget = Budget::new(256 << 20);
        let control = Control::new(f64::MAX).unwrap();
        let events = Arc::new(Recipe::corrected(16, &budget, &control).unwrap());
        let serving = ServingRecipe::new(128, &budget, &control).unwrap();
        for index in [3, 6, 8] {
            // Empty, large, and multi-turn Refresh.
            let episode = &fixture["episodes"][index];
            let first = &episode["decisions"][0]["frame"];
            let actor = first["actor"].as_u64().unwrap() as u8;
            let name = first["episode"].as_str().unwrap();
            let config = Config::parse(&episode["actions"], &episode["rules"]).unwrap();
            let costs = Costs::parse(&episode["numeric_costs"]).unwrap();
            let recipe = SearchRecipe::new(&config, &episode["rules"], &costs).unwrap();
            let mut history =
                History::new_deferred(actor, name.into(), config.wire_profile(), events.clone());
            let mut live_refresh = RefreshState::default();
            let mut reference_refresh = RefreshState::default();
            let mailbox = Mailbox::new(64 * 1024 * 1024, 1).unwrap();
            let mut trajectory = Trajectory::new(mailbox.account().account);
            let mut captured = vec![];
            for (decision_index, decision) in
                episode["decisions"].as_array().unwrap().iter().enumerate()
            {
                let frame = &decision["frame"];
                let payload = &frame["payload"];
                history
                    .append(
                        decision["delta"]["events"].as_array().unwrap().clone(),
                        payload["history_end"].as_str().map(str::to_owned),
                        262144,
                        65536,
                    )
                    .unwrap();
                let mut options = payload["action_options"].clone();
                options.as_object_mut().unwrap().remove("viewer_player_id");
                let owned = history
                    .deferred_frame(payload["observation"].clone(), options, &payload["catalog"])
                    .unwrap();
                assert!(owned.value().get("frame_hash").is_none());
                assert!(owned.value()["boundary"].get("prefix_hash").is_none());
                let input = history.deferred_input(&owned, &config).unwrap();
                let persisted =
                    Input::parse(frame, &json!(history.events), &config, &budget, &control)
                        .unwrap();
                let clock_values = json!(
                    decision["clock_trace"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|tick| &tick["seconds"])
                        .collect::<Vec<_>>()
                );
                let mut clock = search::Clock::parse(&clock_values).unwrap();
                let mut rng = PythonRng::from_state(&decision["search_rng_before"]).unwrap();
                let generated = search::generate_deferred(
                    &input, &config, &costs, &recipe, &mut rng, &mut clock,
                )
                .unwrap();
                assert!(
                    generated
                        .check_selection(&owned, generated.rows().kinds.len())
                        .is_err()
                );
                let expected_table: Table =
                    serde_json::from_value(decision["generated"]["table"].clone()).unwrap();
                expected_table.validate(&persisted, &config).unwrap();

                let before = live_refresh.snapshot();
                let expected_before = json!(reference_refresh);
                let selected = live_refresh
                    .select_owned(&input, &config, (&generated).into(), 12)
                    .unwrap();
                assert_eq!(
                    selected,
                    reference_refresh
                        .select(&persisted, &config, &expected_table, 12)
                        .unwrap()
                );
                assert_eq!(
                    selected,
                    live_refresh
                        .select_owned(&input, &config, (&generated).into(), 12)
                        .unwrap()
                );
                generated.check_selection(&owned, selected).unwrap();

                if index == 8 && decision_index == 0 {
                    assert_ne!(expected_table.kinds[selected], "pray");
                    let mut malformed = input.clone();
                    malformed.action_kinds.retain(|kind| kind != "pray");
                    let mut scratch_clock = search::Clock::parse(&clock_values).unwrap();
                    let mut scratch_rng =
                        PythonRng::from_state(&decision["search_rng_before"]).unwrap();
                    assert!(
                        search::generate_deferred(
                            &malformed,
                            &config,
                            &costs,
                            &recipe,
                            &mut scratch_rng,
                            &mut scratch_clock
                        )
                        .is_err()
                    );

                    let mut other_owner = History::new_deferred(
                        actor,
                        name.into(),
                        config.wire_profile(),
                        events.clone(),
                    );
                    other_owner
                        .append(history.events.clone(), None, 128, 128)
                        .unwrap();
                    let mut options = payload["action_options"].clone();
                    options.as_object_mut().unwrap().remove("viewer_player_id");
                    let other = other_owner
                        .deferred_frame(
                            payload["observation"].clone(),
                            options,
                            &payload["catalog"],
                        )
                        .unwrap();
                    assert!(history.deferred_input(&other, &config).is_err());
                    assert!(generated.check_selection(&other, selected).is_err());
                }

                trajectory.reserve_next().unwrap();
                let (live_serving, row) = ServingRow::build_deferred(
                    &owned,
                    &history.events,
                    &input,
                    &config,
                    &generated,
                    &serving,
                    18,
                    &budget,
                    &control,
                    Some(trajectory.account()),
                )
                .unwrap();
                let reference_serving = ServingRow::build(
                    frame,
                    &history.events,
                    &persisted,
                    &config,
                    &expected_table,
                    128,
                    18,
                    &budget,
                    &control,
                )
                .unwrap();
                assert_buffers(&live_serving, &reference_serving);

                trajectory.accept(row.unwrap(), decision_index as u64, selected, 0., 0.);
                assert_eq!(
                    clock.calls(),
                    decision["clock_trace"].as_array().unwrap().len()
                );
                captured.push((
                    owned,
                    generated,
                    before,
                    live_refresh.snapshot(),
                    expected_before,
                    json!(reference_refresh),
                    decision,
                ));
            }
            let marker = json!({"type":"safe", "player":actor});
            history
                .append(vec![marker.clone()], None, 262144, 65536)
                .unwrap();
            let mut sealer = history.terminal_sealer(&budget, &control).unwrap();
            let mut previous = None;
            for (
                decision_index,
                (owned, generated, before, after, expected_before, expected_after, decision),
            ) in captured.into_iter().enumerate()
            {
                assert_eq!(before.value(previous.as_ref()).unwrap(), expected_before);
                let mut sealed_frame = sealer.seal_with_events(owned, true).unwrap();
                let encoded = sealed_frame.take_encoded_events().unwrap();
                for (bytes, event) in encoded
                    .iter()
                    .zip(decision["delta"]["events"].as_array().unwrap())
                {
                    assert_eq!(
                        &**bytes,
                        &*crate::json::canonical(event, &budget, &control).unwrap()
                    );
                }
                let (sealed, resolved) = generated.seal(&sealed_frame).unwrap();
                let (sealed_frame, delta) = sealed_frame.into_values();
                assert_eq!(sealed_frame, decision["frame"]);
                assert_eq!(delta, decision["delta"]);
                assert_eq!(sealed.value(), decision["generated"]);
                assert_eq!(after.value(Some(&resolved)).unwrap(), expected_after);
                if let Some(previous) = &previous {
                    assert!(
                        trajectory
                            .bind_row(decision_index as u64, previous)
                            .is_err()
                    );
                }
                trajectory
                    .bind_row(decision_index as u64, &resolved)
                    .unwrap();
                previous = Some(resolved);
            }
            // A frame can fail admission after capture of more HTTP events. The
            // original Bank still owns this tail while the Journal prefix excludes it.
            assert_eq!(history.events.last(), Some(&marker));
            assert_eq!(sealer.end + 1, history.events.len());
        }
    }

    fn defense_v3_fixture() -> Value {
        serde_json::from_slice(include_bytes!("../../tests/fixtures/defense_v3_live_own_view.json"))
            .unwrap()
    }

    #[test]
    fn owned_event_validation_needs_no_copy_and_keeps_closed_schema() {
        let control = Control::new(f64::MAX).unwrap();
        let recipe = Recipe::corrected(16, &Budget::new(8 << 20), &control).unwrap();
        let check = |event: &Value| {
            card_instance::owned_event_for_profile(
                event,
                &recipe,
                &control,
                WireProfile::DefenseV3,
                Some(1),
            )
        };
        let valid = json!({"type":"damage_applied", "player":1, "amount":3, "remaining_hp":12});
        check(&valid).unwrap();
        let mut bad = valid;
        bad["hidden"] = json!("not admitted");
        assert!(check(&bad).is_err());
        bad.as_object_mut().unwrap().remove("hidden");
        bad["amount"] = json!(i64::MAX);
        assert!(check(&bad).is_err());
    }

    #[test]
    fn defense_v3_raw_history_and_tokens_preserve_fog_without_an_attacker() {
        let fixture = defense_v3_fixture();
        let config = Config::parse(&fixture["actions"], &fixture["rules"]).unwrap();
        assert_eq!(
            config.signature(&fixture["rules"]).unwrap(),
            config.wire_profile().rule_signature().as_str().unwrap(),
        );
        let real = &fixture["fog"];
        let original = &real["frame"];
        let payload = &original["payload"];
        let episode = original["episode"].as_str().unwrap();
        let mut history = History::new_for_profile(2, episode.into(), config.wire_profile()).unwrap();
        let control = Control::new(f64::MAX).unwrap();
        let rows = real["events"].as_array().unwrap();
        history.append(rows.clone(), payload["history_end"].as_str().map(str::to_owned), 128, 128).unwrap();
        let mut options = payload["action_options"].clone();
        options.as_object_mut().unwrap().remove("viewer_player_id");
        let (frame, delta) = history
            .frame(payload["observation"].clone(), options, &payload["catalog"])
            .unwrap();
        assert_eq!(frame, *original);
        assert_eq!(delta["events"], real["events"]);
        assert!(card_instance::frame(&frame, &history.budget, &control).is_err());
        Input::parse(&frame, &real["events"], &config, &history.budget, &control).unwrap();

        let tokens = crate::structured_tokens::frame_tokens_for_profile(
            &frame, rows, &history.recipe, &history.budget, &control, config.wire_profile(),
        ).unwrap().value;
        let fog_row = rows.iter().filter(|event| !card_instance::is_concealed_draw(event))
            .position(|event| event["type"] == "attack_declared" && event.get("attacker").is_none())
            .unwrap();
        assert_eq!(tokens["interval_categories"][fog_row][5], 1); // missing attacker
        assert_eq!(tokens["interval_categories"][fog_row][6], 2); // self target
        assert_eq!(tokens["interval_numerics"][fog_row][3], 3); // punch damage
        assert_eq!(tokens["interval_present"][fog_row][3], true);
    }

    #[test]
    fn defense_v3_anonymous_attack_forms_are_closed_and_viewer_bound() {
        let mut legacy = History::new(2, "fog-view".into()).unwrap();
        let mut history = History::new_for_profile(2, "fog-view".into(), WireProfile::DefenseV3).unwrap();
        let declaration = json!({"type":"attack_declared","target":2,"attack":30,
                                 "attribute":"fire","definition_ids":["fireball","fireball"]});
        let miss = json!({"type":"attack_missed","target":2});
        for valid in [declaration.clone(), miss.clone()] {
            assert!(legacy.append(vec![valid.clone()], None, 8, 8).is_err());
            history.append(vec![valid], None, 8, 8).unwrap();
        }
        for (key, bad) in [
            ("attacker", json!(1)),
            ("target", json!(1)),
            ("attribute", json!("neutral")),
            ("definition_ids", json!(["unknown-definition"])),
        ] {
            let mut altered = declaration.clone();
            altered[key] = bad;
            assert!(history.append(vec![altered], None, 8, 8).is_err());
        }
        assert!(history.append(vec![json!({"type":"attack_missed","target":1})], None, 8, 8).is_err());
        assert_eq!(history.events, [declaration, miss]);
        let named = json!({"type":"attack_declared","attacker":2,"target":1,"attack":30});
        legacy.append(vec![named.clone()], None, 8, 8).unwrap();
        history.append(vec![named], None, 8, 8).unwrap();
    }

    #[test]
    fn defense_v3_p46_keeps_cut_cost_support_and_requires_direct_or_first_rainbow() {
        use super::super::{rng::PythonRng, rules::{Card, Family}, search};
        let fixture = defense_v3_fixture();
        let config = Config::parse(&fixture["actions"], &fixture["rules"]).unwrap();
        let budget = Budget::new(256 << 20);
        let control = Control::new(f64::MAX).unwrap();
        let mut input = Input::parse(&fixture["p46"]["frame"], &fixture["p46"]["events"], &config, &budget, &control).unwrap();
        let hood = input.cards.iter().position(|card| card.id == "spiritual-hood").unwrap();
        let turbulence = input.cards.iter().position(|card| card.id == "turbulence").unwrap();
        assert_eq!(input.mp, 0);
        assert_eq!(input.defense_direct, Some(1 << turbulence));
        assert!(input.usable[hood]);
        let costs = search::Costs::parse(&fixture["numeric_costs"]).unwrap();
        let mut rng = PythonRng::seed(17);
        let mut clock = search::Clock::parse(&json!(vec![0.; 256])).unwrap();
        let candidates = search::generate_typed(&input, &config, &fixture["rules"], &costs, &mut rng, &mut clock).unwrap();
        assert_eq!(candidates.table.kinds, ["respond", "respond"]);
        assert_eq!(candidates.table.offsets, [0, 0, 2]);
        assert_eq!(candidates.table.slots, [turbulence, hood]);

        let rainbow = input.cards.len();
        let old: Value = serde_json::from_slice(include_bytes!(
            "../../../tests/fixtures/rust_player_v5/originals.json"
        )).unwrap();
        let payload = &old["episodes"].as_array().unwrap().iter()
            .find(|row| row["name"] == "defense-rainbow-first")
            .unwrap()["decisions"][0]["frame"]["payload"];
        input.cards.push(Card::new(rainbow, &payload["observation"]["own"]["cards"][0],
                                   &payload["catalog"]["rainbow-curtain"]));
        input.usable.push(true);
        input.defense_direct = Some((1 << turbulence) | (1 << rainbow));
        let complete = |input: &Input, refs: &[usize]| {
            search::Space::new(input, &config).unwrap().analysis(Family::Defense, refs).complete
        };
        assert!(complete(&input, &[rainbow, hood]));
        assert!(!complete(&input, &[hood, rainbow]));
        assert!(!complete(&input, &[rainbow, turbulence, hood])); // Turbulence is exclusive
        assert!(!complete(&input, &[turbulence, rainbow, hood]));
        input.flash = true;
        assert!(!complete(&input, &[turbulence, hood]));
        assert!(!complete(&input, &[rainbow, hood]));
        input.defense_direct = Some((1 << turbulence) | (1 << hood));
        assert!(complete(&input, &[hood])); // neutral attack's direct hint
        input.flash = false;
        input.defense_direct = Some(1 << turbulence);
        assert!(!complete(&input, &[rainbow, hood])); // Rainbow needs its own direct hint to clear
    }

    #[test]
    fn defense_v3_direct_group_requires_the_exact_actor_subset_and_usable_order() {
        let fixture = defense_v3_fixture();
        let payload = &fixture["p46"]["frame"]["payload"];
        let observation = &payload["observation"];
        let options = &payload["action_options"];
        let control = Control::new(f64::MAX).unwrap();
        let check = |options: &Value| card_instance::hints_for_profile(options, observation, &control, WireProfile::DefenseV3);
        check(options).unwrap();
        let mut altered = options.clone();
        let groups = altered["action_options"]["candidate_groups"].as_object_mut().unwrap();
        groups.remove("defense:direct");
        assert!(check(&altered).is_err());
        altered["action_options"]["candidate_groups"]["defense:direct"] = json!([]);
        check(&altered).unwrap();
        let mut unordered = options["action_options"]["usable_cards"].as_array().unwrap().clone();
        unordered.reverse();
        altered["action_options"]["candidate_groups"]["defense:direct"] = json!(unordered);
        assert!(check(&altered).is_err());
        altered["action_options"]["candidate_groups"]["defense:direct"] = json!([
            {"card_ref":"c1_ffffffffffffffffffffffffffffffff","definition_id":"turbulence"}
        ]);
        assert!(check(&altered).is_err());
    }

    #[test]
    fn concealed_draws_count_as_raw_events_but_never_serving_or_learner_rows() {
        use super::super::{game::storage::Mailbox, numeric::ServingRow, rng::PythonRng, search};

        let originals: Value = serde_json::from_slice(include_bytes!(
            "../../../tests/fixtures/rust_player_v5/originals.json"
        ))
        .unwrap();
        let episode = &originals["episodes"][3];
        let first = &episode["decisions"][0]["frame"];
        let payload = &first["payload"];
        let actor = first["actor"].as_u64().unwrap() as u8;
        let config = Config::parse(&episode["actions"], &episode["rules"]).unwrap();
        let costs = search::Costs::parse(&episode["numeric_costs"]).unwrap();
        let control = Control::new(f64::MAX).unwrap();
        let owner = Mailbox::new(64 * 1024 * 1024, 1).unwrap();
        let marker =
            json!({"type": "artifact_drawn", "player": actor, "definition_id": "concealed"});
        for count in [0, 1] {
            let mut history = History::new(actor, "concealed-draw".into()).unwrap();
            let mut source = vec![marker.clone(); 8];
            if count == 1 {
                source.insert(
                    4,
                    json!({"type":"artifact_drawn", "player":actor, "definition_id":"bronze-club"}),
                );
            }
            assert!(history.append(source.clone(), None, 16, 7).is_err());
            history.append(source.clone(), None, 16, 16).unwrap();
            let mut options = payload["action_options"].clone();
            options.as_object_mut().unwrap().remove("viewer_player_id");
            let (frame, delta) = history
                .frame(payload["observation"].clone(), options, &payload["catalog"])
                .unwrap();
            assert_eq!(delta["events"], json!(source));
            let input = history.input(&frame, &config).unwrap();
            assert_eq!(input.boundary, count + 8);
            let mut rng = PythonRng::seed(17);
            let mut clock = search::Clock::parse(&json!(vec![0.; 1024])).unwrap();
            let generated = search::generate_typed(
                &input,
                &config,
                &episode["rules"],
                &costs,
                &mut rng,
                &mut clock,
            )
            .unwrap();
            let (serving, _row) = ServingRow::build_training(
                &frame,
                &history.events,
                &input,
                &config,
                &generated.table,
                128,
                18,
                &history.budget,
                &control,
                &owner.account().account,
            )
            .unwrap();
            assert_eq!(serving.events, count);
            for (name, width) in [
                ("interval_numerics", 11),
                ("interval_present", 11),
                ("interval_categories", 12),
            ] {
                assert_eq!(serving.fields[name].shape(), [count, width]);
            }
        }
    }

    #[test]
    fn saved_original_event_banks_frames_and_deltas_remain_exact() {
        let saved: Value = serde_json::from_slice(include_bytes!(
            "../../../tests/fixtures/rust_player_v5/originals.json"
        ))
        .unwrap();
        for episode in saved["episodes"].as_array().unwrap() {
            let first = &episode["decisions"][0]["frame"];
            let mut history = History::new(
                first["actor"].as_u64().unwrap() as u8,
                first["episode"].as_str().unwrap().into(),
            )
            .unwrap();
            for decision in episode["decisions"].as_array().unwrap() {
                let frame = &decision["frame"];
                let payload = &frame["payload"];
                history
                    .append(
                        decision["delta"]["events"].as_array().unwrap().clone(),
                        payload["history_end"].as_str().map(str::to_owned),
                        262144,
                        65536,
                    )
                    .unwrap();
                let mut raw_options = payload["action_options"].clone();
                raw_options
                    .as_object_mut()
                    .unwrap()
                    .remove("viewer_player_id");
                let (actual, delta) = history
                    .frame(
                        payload["observation"].clone(),
                        raw_options,
                        &payload["catalog"],
                    )
                    .unwrap();
                assert_eq!(actual, *frame);
                assert_eq!(delta, decision["delta"]);
                let config = Config::parse(&episode["actions"], &episode["rules"]).unwrap();
                let control = Control::new(f64::MAX).unwrap();
                let trusted = history.input(&actual, &config).unwrap();
                assert!(Arc::ptr_eq(input_hashes(&trusted), prefixes(&history)));
                assert!(Arc::ptr_eq(&trusted.events, &history.typed));
                let checked = Input::parse(
                    &actual,
                    &json!(history.events),
                    &config,
                    &history.budget,
                    &control,
                )
                .unwrap();
                assert_eq!(input_hashes(&trusted), input_hashes(&checked));
                let costs = super::super::search::Costs::parse(&episode["numeric_costs"]).unwrap();
                let make = |input: &Input| {
                    let mut rng =
                        super::super::rng::PythonRng::from_state(&decision["search_rng_before"])
                            .unwrap();
                    let values: Vec<_> = decision["clock_trace"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v["seconds"].clone())
                        .collect();
                    let mut clock = super::super::search::Clock::parse(&json!(values)).unwrap();
                    super::super::search::generate_typed(
                        input,
                        &config,
                        &episode["rules"],
                        &costs,
                        &mut rng,
                        &mut clock,
                    )
                    .unwrap()
                };
                let generated = make(&trusted);
                assert_eq!(generated.value(), make(&checked).value());
                assert_eq!(generated.value(), decision["generated"]);
                let a = super::super::numeric::ServingRow::build_owned(
                    &actual,
                    &history.events,
                    &trusted,
                    &config,
                    &generated.table,
                    128,
                    18,
                    &history.budget,
                    &control,
                )
                .unwrap();
                let b = super::super::numeric::ServingRow::build(
                    &actual,
                    &history.events,
                    &checked,
                    &config,
                    &generated.table,
                    128,
                    18,
                    &history.budget,
                    &control,
                )
                .unwrap();
                assert_buffers(&a, &b);
                drop(trusted);
                drop(checked);
                assert_eq!(Arc::strong_count(prefixes(&history)), 1);
                assert_eq!(Arc::strong_count(&history.typed), 1);
            }
        }
    }
    fn assert_buffers(
        a: &super::super::numeric::ServingRow,
        b: &super::super::numeric::ServingRow,
    ) {
        use super::super::numeric::Buffer;
        assert_eq!(a.fields.len(), b.fields.len());
        for (name, left) in &a.fields {
            match (left, &b.fields[name]) {
                (Buffer::Float(x, xs), Buffer::Float(y, ys)) => {
                    assert_eq!(x, y, "{name}");
                    assert_eq!(xs, ys);
                }
                (Buffer::Long(x, xs), Buffer::Long(y, ys)) => {
                    assert_eq!(x, y, "{name}");
                    assert_eq!(xs, ys);
                }
                (Buffer::Bool(x, xs), Buffer::Bool(y, ys)) => {
                    assert_eq!(x, y, "{name}");
                    assert_eq!(xs, ys);
                }
                _ => panic!("dtype changed: {name}"),
            }
        }
    }
    #[tokio::test(flavor = "current_thread")]
    async fn incremental_owner_rejects_new_bad_delta_and_reclaims_borrows_on_abort_or_error() {
        let saved: Value = serde_json::from_slice(include_bytes!(
            "../../../tests/fixtures/rust_player_v5/originals.json"
        ))
        .unwrap();
        let e = &saved["episodes"][3];
        let frame = &e["decisions"][0]["frame"];
        let config = Config::parse(&e["actions"], &e["rules"]).unwrap();
        let mut history = History::new(1, frame["episode"].as_str().unwrap().into()).unwrap();
        let before = prefixes(&history).clone();
        assert!(
            history
                .append(vec![json!({"type":"private_unknown"})], None, 128, 8)
                .is_err()
        );
        assert!(history.events.is_empty() && Arc::ptr_eq(&before, prefixes(&history)));
        drop(before);
        let input = history.input(frame, &config).unwrap();
        assert!(history.append(vec![], None, 128, 8).is_err());
        let owner = tokio::spawn(async move {
            let _input = input;
            std::future::pending::<()>().await;
        });
        tokio::task::yield_now().await;
        owner.abort();
        assert!(owner.await.unwrap_err().is_cancelled());
        history.append(vec![], None, 128, 8).unwrap();
        let failed = (|| -> Result<()> {
            let _input = history.input(frame, &config)?;
            Err(super::super::error("inference failed"))
        })();
        assert!(failed.is_err());
        history.append(vec![], None, 128, 8).unwrap();
        assert_eq!(Arc::strong_count(prefixes(&history)), 1);
        assert_eq!(Arc::strong_count(&history.typed), 1);
    }
    #[test]
    fn bounded_live_projection_cost_excludes_whole_prefix_validation() {
        use std::time::Instant;
        let saved: Value = serde_json::from_slice(include_bytes!(
            "../../../tests/fixtures/rust_player_v5/originals.json"
        ))
        .unwrap();
        let e = &saved["episodes"][3];
        let original = &e["decisions"][0]["frame"];
        let config = Config::parse(&e["actions"], &e["rules"]).unwrap();
        for size in [0, 1024, 8192] {
            let mut history = History::new(1, "bounded-projection".into()).unwrap();
            let at = Instant::now();
            history.append(vec![json!({"type":"resource_changed","player":1,"hp_delta":0,"mp_delta":0,"money_delta":0});size],None,16384,16384).unwrap();
            let admission = at.elapsed();
            let mut raw = original["payload"]["action_options"].clone();
            raw.as_object_mut().unwrap().remove("viewer_player_id");
            let (frame, _) = history
                .frame(
                    original["payload"]["observation"].clone(),
                    raw,
                    &original["payload"]["catalog"],
                )
                .unwrap();
            let at = Instant::now();
            for _ in 0..100 {
                let input = history.input(&frame, &config).unwrap();
                assert!(Arc::ptr_eq(input_hashes(&input), prefixes(&history)));
                std::hint::black_box(input);
            }
            let typed = at.elapsed();
            let events = json!(history.events);
            let at = Instant::now();
            let checked = Input::parse(
                &frame,
                &events,
                &config,
                &history.budget,
                &Control::new(f64::MAX).unwrap(),
            )
            .unwrap();
            std::hint::black_box(checked);
            eprintln!(
                "history={size} new_event_admission_us={} trusted_100_us={} diagnostic_once_us={}",
                admission.as_micros(),
                typed.as_micros(),
                at.elapsed().as_micros()
            );
        }
    }
}
