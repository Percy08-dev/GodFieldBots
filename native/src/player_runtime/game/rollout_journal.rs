//! Native Journal6 writer for the current owned HPO collection.
//! The caller retains the exact Mailbox record until validation and output
//! custody succeed. This module cannot mint a durable collection or Source.
use super::super::{
    ensure, error,
    http::Http,
    journal_candidates,
    rng::{PythonRng, search_seed},
    search::Table,
    training::Episode,
};
use super::{
    BASELINE_JOURNAL_EPISODE_EVENTS, BASELINE_JOURNAL_INTERVAL_EVENTS, GameSpec,
    capture::{self, OwnedAction, OwnedPending},
};
use crate::{
    budget::{Budget, BudgetVec, Control, JsonAdmission},
    error::Result,
    json::{self as wire, Value, ValueExt},
    python_formatter::PythonFormatter,
    rollout_group_pack::VerifiedCandidate,
    structured_controls::{SourceFormat, digest},
    structured_journal::{
        self as journal, card_instance::{self, WireProfile}, event_prefix_initial, event_prefix_next, event_prefix_text,
    },
    structured_source::episode_digest_context,
};
use serde::{
    Deserializer, Serialize,
    de::{DeserializeSeed, IgnoredAny, MapAccess, Visitor},
};
use serde_json::{Map, json};
use sha2::{Digest, Sha256};
use std::{fmt, io, sync::Arc};

const CODEC: &str = "candidate-columns-v2";
pub(super) enum Member {
    Bytes(String, BudgetVec<u8>),
    Candidate(VerifiedCandidate),
}

impl Member {
    pub(super) fn capacity_bytes(&self) -> usize {
        match self {
            Self::Bytes(_, value) => value.capacity_bytes(),
            Self::Candidate(candidate) => candidate.capacity_bytes(),
        }
    }

    #[cfg(test)]
    fn name(&self) -> &str {
        match self {
            Self::Bytes(name, _) => name,
            Self::Candidate(candidate) => candidate.name().rsplit('/').next().unwrap(),
        }
    }

    #[cfg(test)]
    fn data(&self) -> &[u8] {
        match self {
            Self::Bytes(_, value) => value,
            Self::Candidate(candidate) => candidate.data(),
        }
    }
}

#[derive(Clone, Copy)]
enum PendingProjection {
    Pending,
    Generated,
    Table,
}

impl<'de> DeserializeSeed<'de> for PendingProjection {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Value, D::Error> {
        deserializer.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for PendingProjection {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a pending capture object, generated object or candidate table object")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> std::result::Result<Value, M::Error> {
        let mut result = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            let value = match (self, key.as_str()) {
                (Self::Pending, "generated") => map.next_value_seed(Self::Generated)?,
                (Self::Generated, "table") => map.next_value_seed(Self::Table)?,
                (Self::Table, field)
                    if !matches!(field, "action_contract" | "table_hash" | "kinds" | "slots") =>
                {
                    // The independent typed check still reads every column from
                    // the same original before the pending record is accepted.
                    map.next_value::<IgnoredAny>()?;
                    continue;
                }
                _ => map.next_value()?,
            };
            result.insert(key, value);
        }
        Ok(Value::Object(result))
    }
}

fn parse_pending(original: &[u8], control: &Control) -> Result<Value> {
    control.check()?;
    wire::reject_reserved_number_members(original, control)?;
    let mut decoder = serde_json::Deserializer::from_slice(original);
    let root = PendingProjection::Pending
        .deserialize(&mut decoder)
        .map_err(|failure| error(failure.to_string()))?;
    decoder
        .end()
        .map_err(|failure| error(failure.to_string()))?;
    control.check()?;
    Ok(root)
}

enum CandidateOrigin<'a> {
    Wire {
        table: &'a Value,
        original: &'a [u8],
    },
    Actor(&'a Table),
}

impl CandidateOrigin<'_> {
    fn action_contract(&self) -> &Value {
        match self {
            Self::Wire { table, .. } => &table["action_contract"],
            Self::Actor(table) => &table.action_contract,
        }
    }

    fn report_table(&self) -> journal::ReportTable<'_> {
        match self {
            Self::Wire { table, .. } => journal::ReportTable::Original(table),
            Self::Actor(table) => journal::ReportTable::Typed {
                hash: &table.table_hash,
                kinds: table.kinds.len(),
                slots: table.slots.len(),
            },
        }
    }

    fn check<'a>(
        &'a self,
        frame: &'a Value,
        selected: usize,
        max_positions: usize,
        size: usize,
    ) -> Result<journal_candidates::Candidates<'a>> {
        match self {
            Self::Wire { original, .. } => journal_candidates::check(original, max_positions, size),
            Self::Actor(table) => {
                journal_candidates::check_actor_table(frame, selected, table, max_positions, size)
            }
        }
    }
}

struct PendingFields<'a> {
    run: &'a str,
    trial: &'a str,
    actor: usize,
    frame: &'a Value,
    delta: &'a Value,
    candidates: CandidateOrigin<'a>,
    search: &'a Value,
    selected: usize,
    command: &'a Value,
    scores: &'a Value,
    search_before: &'a Value,
    search_after: &'a Value,
    policy_before: &'a Value,
    policy_after: &'a Value,
    sampling_seed: u64,
    policy: &'a Value,
}

impl<'a> PendingFields<'a> {
    fn from_wire(data: &'a Value, original: &'a [u8]) -> Result<Self> {
        data.closed(
            &[
                "schema",
                "run",
                "trial",
                "game",
                "episode",
                "actor",
                "frame",
                "delta",
                "generated",
                "selected",
                "scores",
                "command",
                "search_rng_before",
                "search_rng_after",
                "policy_state_before",
                "policy_state_after",
                "sampling_seed",
                "policy",
            ],
            &[],
        )?;
        let generated = data.require("generated")?;
        generated.closed(&["table", "report"], &[])?;
        Ok(Self {
            run: data.require("run")?.string()?,
            trial: data.require("trial")?.string()?,
            actor: data.require("actor")?.integer(1, 2)? as usize,
            frame: data.require("frame")?,
            delta: data.require("delta")?,
            candidates: CandidateOrigin::Wire {
                table: generated.require("table")?,
                original,
            },
            search: generated.require("report")?,
            selected: number(data, "selected", usize::MAX)?,
            command: data.require("command")?,
            scores: data.require("scores")?,
            search_before: data.require("search_rng_before")?,
            search_after: data.require("search_rng_after")?,
            policy_before: data.require("policy_state_before")?,
            policy_after: data.require("policy_state_after")?,
            sampling_seed: data
                .require("sampling_seed")?
                .integer(0, u64::MAX as i128)? as u64,
            policy: data.require("policy")?,
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn codec2_aligns_numeric_columns_and_preserves_empty_slots() {
        let (columns, bytes) = candidate_layout(3, 0);
        assert_eq!(bytes, 152);
        assert_eq!(
            columns[2],
            json!({"name":"numerics","dtype":"int64","shape":[3,4],"offset":8,"bytes":96})
        );
        assert_eq!(
            columns[4],
            json!({"name":"offsets","dtype":"int64","shape":[4],"offset":120,"bytes":32})
        );
        assert_eq!(
            columns[5],
            json!({"name":"slots","dtype":"uint8","shape":[0],"offset":152,"bytes":0})
        );
    }

    pub(in crate::player_runtime::game) fn writer_fixture() -> (EpisodeWriter, Value) {
        let fixture: Value = serde_json::from_slice(include_bytes!(
            "../../../../tests/fixtures/rust_player_v5/originals.json"
        ))
        .unwrap();
        let episode = fixture["episodes"][0].clone();
        let original = &episode["decisions"][0];
        let frame = &original["frame"];
        let report = &original["generated"]["report"];
        let seed = episode["sampling_seed"].as_u64().unwrap();
        let deadline = f64::MAX;
        let policy = json!({"kind":"mlp","seed":seed,"epoch":0,
            "checkpoint":"a".repeat(64),"numeric_costs":episode["numeric_costs"]});
        let header = |actor| {
            json!({"kind":"header","schema_version":6,"viewer":actor,
            "purpose":"qualified_game","synthetic_capacity":false,"model_id":"mlp","model_version":"4",
            "bank_episode":frame["episode"],"episode_id":frame["episode"],"run_id":"run",
            "game_id":"registered-context","policy":"mlp-fixture","actions":episode["actions"],
            "runtime_evidence":null,"action_contract":report["action_contract"],"layout_signature":"c".repeat(64),
            "catalog":WireProfile::V2.catalog_metadata(),
            "sampling_seed":seed,"numeric_costs":episode["numeric_costs"],"generator_version":report["generator_version"],
            "action_config_hash":report["config_hash"],"rule_signature":report["rule_signature"],
            "caps":{"max_positions":18,"max_interval_events":128,"max_episode_events":10000,
                    "max_candidates":10000,"max_decisions":1000}})
        };
        let validation =
            JournalValidation::new(&Budget::new(64 << 20), &Control::new(deadline).unwrap())
                .unwrap();
        let writer = EpisodeWriter::new(
            Arc::new(validation),
            [header(1), header(2)],
            "trial".into(),
            [policy.clone(), policy.clone()],
            episode["numeric_costs"].clone(),
            Value::Null,
            1,
            deadline,
            episode["rules"].clone(),
            pick(
                &header(1),
                &[
                    "action_contract",
                    "rule_signature",
                    "layout_signature",
                    "purpose",
                    "synthetic_capacity",
                ],
            )
            .unwrap(),
        )
        .unwrap();
        (writer, episode)
    }

    pub(in crate::player_runtime::game) fn cohort_fixture() -> ([Value; 2], Value) {
        let (writer, _) = writer_fixture();
        let mut templates = writer.seats.map(|seat| seat.header);
        let episode = templates[0]["episode_id"].clone();
        let receipt = json!({"action_contract": templates[0]["action_contract"]});
        for template in &mut templates {
            template["runtime_evidence"] = receipt.clone();
        }
        let encoded = json!({
            "run": "run", "trial": writer.trial,
            "rules": writer.rules, "classification": writer.classification,
            "runtime_evidence": receipt, "episodes": [{
                "episode": episode, "policies": writer.policies,
                "numeric_costs": writer.numeric_costs, "clock": writer.clock,
                "learner_viewer": writer.learners.iter().position(|&learns| learns).unwrap() + 1, "deadline": writer.deadline,
                "template_ids": [0, 1],
            }],
        });
        (templates, encoded)
    }

    pub(in crate::player_runtime::game) fn actor_header_bytes(writer: &mut EpisodeWriter) -> [Vec<u8>; 2] {
        let budget = Budget::new(64 << 20);
        let control = Control::new(f64::MAX).unwrap();
        writer.open_actor("actual-game", [[0; 32]; 2], &budget, &control).unwrap();
        writer.seats.each_ref().map(|seat| seat.journal.as_deref().unwrap().to_vec())
    }

    fn pending_fixture(episode: &Value, policy: &Value) -> Value {
        let original = &episode["decisions"][0];
        let frame = &original["frame"];
        let seed = &episode["sampling_seed"];
        let deadline = f64::MAX;
        let command = json!({"command_id":"9d5cd67b-5999-4b0d-9b30-c7274346dd63",
            "expected_revision":frame["revision"],"action":original["ordered_actions"][0]});
        let capture = json!({"schema":"rust-player-pending-v1","run":"run","trial":"trial","game":"actual-game",
            "episode":frame["episode"],"actor":1,"frame":frame,"delta":original["delta"],
            "generated":original["generated"],"selected":0,"scores":{
                "identity":{"run":"run","trial":"trial","game":"actual-game","player":1,"epoch":0,
                    "request":0,"revision":frame["revision"],"checkpoint":policy["checkpoint"],"deadline":deadline},
                "sample":0,"logprob":-0.0,"value":f64::from(0.1f32)},
            "command":command,"search_rng_before":original["search_rng_before"],"search_rng_after":original["search_rng_after"],
            "policy_state_before":null,"policy_state_after":null,"sampling_seed":seed,"policy":policy});
        capture
    }

    fn terminal_fixture(
        writer: &EpisodeWriter,
        game: Value,
        end_kind: &str,
        reason: Value,
    ) -> Value {
        let header = &writer.seats[0].header;
        let episode = &header["episode_id"];
        json!({
            "schema":"rust-player-terminal-v1", "run":header["run_id"],"trial":writer.trial,
            "game":game,"episode":episode,"runtime_evidence":header["runtime_evidence"],
            "actions":header["actions"],"rules":writer.rules,"numeric_costs":writer.numeric_costs,
            "clock":writer.clock,"policies":writer.policies,"terminal_observations":[],"replays":[],
            "report":{"episode":episode,"game":game,"end_kind":end_kind,"outcome":null,
                "simulator_abort_reason":reason,"decisions":0,"error":"injected failure",
                "cleanup_errors":[],"storage_accepted":false,"inference_released":true},
            "banks":[{"actor":1,"episode":episode,"events":writer.seats[0].events,"cursor":null},
                     {"actor":2,"episode":episode,"events":writer.seats[1].events,"cursor":null}],
        })
    }

    fn consume_fixture(writer: &mut EpisodeWriter, kind: &str, value: &Value) -> Result<()> {
        let budget = Budget::new(64 << 20);
        let control = Control::new(f64::MAX).unwrap();
        writer.consume(kind, &serde_json::to_vec(value).unwrap(), &budget, &control)
    }

    fn journal_rows(members: &[Member], actor: u8) -> Vec<Value> {
        let filename = format!("player-{actor}.jsonl");
        let bytes = members
            .iter()
            .find(|member| member.name() == filename)
            .unwrap()
            .data();
        std::str::from_utf8(bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn ack_fixture(capture: &Value, status: &str, result: Value) -> Value {
        let revision = capture["frame"]["revision"].as_u64().unwrap();
        json!({"schema":"rust-player-ack-v1","game":"actual-game","episode":capture["episode"],"actor":1,
            "command":capture["command"],"acknowledgement":{"public_event_schema_version":"2",
                "rule_set_version":"true-match-1v1-v2","card_ref_scheme":"aes256-card-ref-v1",
                "command_id":capture["command"]["command_id"],"previous_revision":revision,
                "state_revision":revision + 1,"status":status,"events":[],"result":result,
                "next_observation":null,"action_options":null}})
    }

    fn consume_unprojected_pending(
        writer: &mut EpisodeWriter,
        original: &[u8],
        budget: &Arc<Budget>,
        control: &Control,
    ) -> Result<()> {
        let document = wire::parse(original, budget, control)?;
        writer.consume_data("pending", original, &document.root, budget, control)
    }

    #[test]
    fn pending_projection_keeps_only_report_fields_in_the_candidate_table() {
        let (writer, episode) = writer_fixture();
        let capture = pending_fixture(&episode, &writer.policies[0]);
        let original = serde_json::to_vec(&capture).unwrap();
        let control = Control::new(f64::MAX).unwrap();
        let mut expected = capture;
        expected["generated"]["table"]
            .as_object_mut()
            .unwrap()
            .retain(|key, _| {
                matches!(
                    key.as_str(),
                    "action_contract" | "table_hash" | "kinds" | "slots"
                )
            });

        assert_eq!(parse_pending(&original, &control).unwrap(), expected);
    }

    #[test]
    fn pending_projection_preserves_journal_candidate_and_numeric_bytes() {
        let (mut control_writer, episode) = writer_fixture();
        let (mut projected_writer, _) = writer_fixture();
        let capture = pending_fixture(&episode, &control_writer.policies[0]);
        let original = serde_json::to_vec(&capture).unwrap();
        let budget = Budget::new(64 << 20);
        let control = Control::new(f64::MAX).unwrap();
        let ack = ack_fixture(&capture, "active", Value::Null);
        consume_unprojected_pending(&mut control_writer, &original, &budget, &control).unwrap();
        projected_writer
            .consume("pending", &original, &budget, &control)
            .unwrap();
        for writer in [&mut control_writer, &mut projected_writer] {
            consume_fixture(writer, "ack", &ack).unwrap();
        }

        assert_eq!(
            &**control_writer.seats[0].journal.as_ref().unwrap(),
            &**projected_writer.seats[0].journal.as_ref().unwrap()
        );
        assert_eq!(control_writer.members.len(), 1);
        assert_eq!(projected_writer.members.len(), 1);
        assert_eq!(
            control_writer.members[0].data(),
            projected_writer.members[0].data()
        );
        let before = &control_writer.learner_rows()[0];
        let after = &projected_writer.learner_rows()[0];
        assert_eq!(&*before.payload, &*after.payload);
        assert_eq!(before.logprob.to_bits(), after.logprob.to_bits());
        assert_eq!(before.value.to_bits(), after.value.to_bits());
    }

    #[test]
    fn lazy_actor_seed_can_consume_the_first_original_wire_pending() {
        let (mut eager, episode) = writer_fixture();
        let (mut lazy, _) = writer_fixture();
        lazy.seats[0].search_state = None;
        let capture = pending_fixture(&episode, &eager.policies[0]);
        consume_fixture(&mut eager, "pending", &capture).unwrap();
        consume_fixture(&mut lazy, "pending", &capture).unwrap();
        assert_eq!(lazy.seats[0].search_state, eager.seats[0].search_state);
        assert_eq!(lazy.seats[0].journal.as_deref(), eager.seats[0].journal.as_deref());
        assert_eq!(lazy.members[0].data(), eager.members[0].data());
    }

    fn owned_pending_fixture(raw: &Value) -> super::super::capture::OwnedPending {
        use super::super::capture::{OwnedPending, Scores};
        use crate::player_runtime::search::Generated;
        let scores = &raw["scores"];
        OwnedPending {
            schema: "rust-player-pending-v1",
            run: raw["run"].as_str().unwrap().to_owned(),
            trial: raw["trial"].as_str().unwrap().to_owned(),
            game: raw["game"].as_str().unwrap().to_owned(),
            episode: raw["episode"].as_str().unwrap().to_owned(),
            actor: raw["actor"].as_u64().unwrap() as u8,
            frame: raw["frame"].clone(),
            delta: raw["delta"].clone(),
            generated: Generated {
                table: serde_json::from_value(raw["generated"]["table"].clone()).unwrap(),
                report: raw["generated"]["report"].clone(),
            },
            selected: raw["selected"].as_u64().unwrap() as usize,
            scores: Some(Scores {
                identity: serde_json::from_value(scores["identity"].clone()).unwrap(),
                logprob: scores["logprob"].as_f64().unwrap(),
                sample: scores["sample"].as_u64().unwrap() as usize,
                value: scores["value"].as_f64().unwrap(),
            }),
            command: raw["command"].clone(),
            search_rng_before: raw["search_rng_before"].clone(),
            search_rng_after: raw["search_rng_after"].clone(),
            policy_state_before: raw["policy_state_before"].clone(),
            policy_state_after: raw["policy_state_after"].clone(),
            sampling_seed: raw["sampling_seed"].as_u64().unwrap(),
            policy: serde_json::from_value(raw["policy"].clone()).unwrap(),
        }
    }

    #[test]
    fn owned_pending_and_ack_match_wire_journal_codec_and_numeric_bits() {
        use super::super::capture::OwnedAck;

        for (logprob, value) in [
            (-0.0, f64::from(f32::from_bits(1))),
            (-f64::from(f32::from_bits(1)), f64::from(0.1f32)),
        ] {
            let (mut wire_writer, episode) = writer_fixture();
            let (mut actor_writer, _) = writer_fixture();
            for seat in &mut actor_writer.seats {
                seat.search_state = None;
            }
            let capture = pending_fixture(&episode, &wire_writer.policies[0]);
            let mut typed = owned_pending_fixture(&capture);
            let scores = typed.scores.as_mut().unwrap();
            scores.logprob = logprob;
            scores.value = value;
            let policy = serde_json::to_value(&typed.policy).unwrap();
            wire_writer.policies[0] = policy.clone();
            actor_writer.policies[0] = policy;
            let pending = OwnedAction::Pending(typed);
            let original = serde_json::to_vec(&pending).unwrap();
            let budget = Budget::new(64 << 20);
            let control = Control::new(f64::MAX).unwrap();

            wire_writer
                .consume("pending", &original, &budget, &control)
                .unwrap();
            let raw_ack = ack_fixture(&capture, "active", Value::Null);
            let ack = OwnedAction::Ack(OwnedAck {
                schema: "rust-player-ack-v1",
                game: raw_ack["game"].as_str().unwrap().to_owned(),
                episode: raw_ack["episode"].as_str().unwrap().to_owned(),
                actor: raw_ack["actor"].as_u64().unwrap() as u8,
                command: raw_ack["command"].clone(),
                acknowledgement: raw_ack["acknowledgement"].clone(),
            });
            let bytes = serde_json::to_vec(&ack).unwrap();
            wire_writer
                .consume("ack", &bytes, &budget, &control)
                .unwrap();
            let (typed_writer, originals) = super::super::storage::rollout::fixed_actor_actions(
                actor_writer,
                &episode,
                pending,
                Some(ack),
            );
            assert_eq!(originals, [original, bytes]);

            assert_eq!(
                &**wire_writer.seats[0].journal.as_ref().unwrap(),
                &**typed_writer.seats[0].journal.as_ref().unwrap()
            );
            assert_eq!(
                wire_writer.members[0].name(),
                typed_writer.members[0].name()
            );
            assert_eq!(
                wire_writer.members[0].data(),
                typed_writer.members[0].data()
            );
            let expected = &wire_writer.learner_rows()[0];
            let recorded = &typed_writer.learner_rows()[0];
            assert_eq!(&*expected.payload, &*recorded.payload);
            assert_eq!(expected.correspondence, recorded.correspondence);
            assert_eq!(expected.logprob.to_bits(), recorded.logprob.to_bits());
            assert_eq!(expected.value.to_bits(), recorded.value.to_bits());
            assert_eq!(logprob.to_bits(), recorded.logprob.to_bits());
            assert_eq!(value.to_bits(), recorded.value.to_bits());
        }
    }

    #[test]
    fn deferred_pending_without_ack_is_preserved_as_interrupted() {
        let (writer, episode) = writer_fixture();
        let capture = pending_fixture(&episode, &writer.policies[0]);
        let pending = OwnedAction::Pending(owned_pending_fixture(&capture));
        let original = serde_json::to_vec(&pending).unwrap();
        let (mut writer, originals) =
            super::super::storage::rollout::fixed_actor_actions(writer, &episode, pending, None);
        assert_eq!(originals, [original]);
        let terminal = terminal_fixture(&writer, json!("actual-game"), "incomplete", Value::Null);
        consume_fixture(&mut writer, "terminal", &terminal).unwrap();
        let members = writer.into_members().unwrap();
        let rows = journal_rows(&members, 1);
        assert!(rows.iter().all(|row| row["kind"] != "acknowledgement"));
        assert_eq!(rows.last().unwrap()["pending_decisions"], json!([0]));
    }

    pub(in crate::player_runtime::game) fn prepared_actor_fixture(
        episode_id: Option<&str>, deadline: Option<f64>,
    ) -> (EpisodeWriter, GameSpec) {
        use crate::player_runtime::{
            Config, PreparedActorInputs,
            search::{Costs, SearchRecipe},
        };
        let (mut writer, episode) = writer_fixture();
        if let Some(episode_id) = episode_id {
            for seat in &mut writer.seats {
                seat.header["episode_id"] = json!(episode_id);
                seat.header["bank_episode"] = json!(episode_id);
            }
        }
        if let Some(deadline) = deadline {
            writer.deadline = deadline;
        }
        let config = Arc::new(Config::parse(&episode["actions"], &episode["rules"]).unwrap());
        let costs = Arc::new(Costs::parse(&episode["numeric_costs"]).unwrap());
        let recipe = SearchRecipe::new(&config, &episode["rules"], &costs).unwrap();
        let mut spec: GameSpec = serde_json::from_value(json!({
            "run":"run","trial":"trial","episode":writer.seats[0].header["episode_id"],
            "deadline":writer.deadline,"cleanup_deadline":writer.deadline,"server":{},
            "actions":episode["actions"],"rules":episode["rules"],"numeric_costs":episode["numeric_costs"],
            "policies":writer.policies,"max_decisions":2,"learner_viewer":1,
        })).unwrap();
        for (seat, policy) in writer.seats.iter_mut().zip(&mut spec.policies) {
            policy.limits = Some(serde_json::from_value(json!({
                "max_interval_events":128,"max_episode_events":10000,"max_decisions":1000,
                "max_candidates":config.max_candidates,"max_positions":18,"aggregate_window":128,
            })).unwrap());
            seat.header["caps"]["max_candidates"] = json!(config.max_candidates);
            seat.header["caps"]["max_positions"] = json!(config.max_sequence_length);
        }
        writer.policies = spec
            .policies
            .each_ref()
            .map(|policy| serde_json::to_value(policy).unwrap());
        let event_recipe = Arc::new(
            crate::structured_tokens::Recipe::corrected(
                16,
                &Budget::new(64 << 20),
                &Control::new(f64::MAX).unwrap(),
            )
            .unwrap(),
        );
        spec.prepared = Some(Arc::new(PreparedActorInputs {
            config: config.clone(),
            costs: [costs.clone(), costs],
            search: [recipe.clone(), recipe],
            search_seeds: [0, 0],
            event_recipe,
            serving: [None, None],
        }));
        writer.check_actor_context(&spec).unwrap();
        (writer, spec)
    }

    #[test]
    fn registered_actor_rejects_caps_and_search_identity_drift_before_create() {
        let (mut writer, spec) = prepared_actor_fixture(None, None);
        let config = &spec.prepared.as_ref().unwrap().config;
        writer.seats[0].header["caps"]["max_candidates"] = json!(config.max_candidates - 1);
        assert!(
            writer
                .check_actor_context(&spec)
                .unwrap_err()
                .to_string()
                .contains("caps differ")
        );
        writer.seats[0].header["caps"]["max_candidates"] = json!(config.max_candidates);
        writer.seats[1].header["generator_version"] = json!("foreign");
        assert!(writer.check_actor_context(&spec).is_err());
        assert!(writer.game.is_none());
    }

    #[test]
    fn owned_pending_validates_all_candidate_rows_before_custody() {
        let (mut writer, episode) = writer_fixture();
        let mut capture = pending_fixture(&episode, &writer.policies[0]);
        // Candidate 0 is selected. A malformed unselected row must also fail.
        capture["generated"]["table"]["numerics"][1] = json!([1, 0, 0, 0]);
        let pending = owned_pending_fixture(&capture);
        writer.policies[0] = serde_json::to_value(&pending.policy).unwrap();
        let owned = OwnedAction::Pending(pending);
        let original = serde_json::to_vec(&owned).unwrap();
        let budget = Budget::new(64 << 20);
        let control = Control::new(f64::MAX).unwrap();
        assert!(
            writer
                .consume_owned("pending", &original, &owned, &budget, &control)
                .is_err()
        );
        assert!(writer.pending.is_none() && writer.members.is_empty());
        assert!(writer.game.is_none());
    }

    #[test]
    fn pending_projection_rejects_invalid_originals_before_custody() {
        let (writer, episode) = writer_fixture();
        let capture = pending_fixture(&episode, &writer.policies[0]);
        let original = serde_json::to_string(&capture).unwrap();
        let duplicate = original.replacen(r#""numerics":"#, r#""nume\u0072ics":[],"numerics":"#, 1);
        assert_ne!(original, duplicate);
        let mut invalid_row = capture.clone();
        invalid_row["generated"]["table"]["numerics"][1] = json!([0, 0, 0]);
        let mut extra_key = capture.clone();
        extra_key["generated"]["table"]["extra"] = Value::Null;
        let mut reserved_member = capture;
        reserved_member["generated"]["table"]["numerics"][1] =
            json!({"$serde_json::private::Number":"0"});
        for original in [
            duplicate,
            format!("{original} invalid suffix"),
            serde_json::to_string(&invalid_row).unwrap(),
            serde_json::to_string(&extra_key).unwrap(),
            serde_json::to_string(&reserved_member).unwrap(),
        ] {
            let (mut writer, _) = writer_fixture();
            let (mut unprojected, _) = writer_fixture();
            let budget = Budget::new(64 << 20);
            let control = Control::new(f64::MAX).unwrap();
            let bytes = original.as_bytes();
            let failure = writer
                .consume("pending", bytes, &budget, &control)
                .unwrap_err();
            let baseline = consume_unprojected_pending(&mut unprojected, bytes, &budget, &control);
            assert_eq!(failure, baseline.unwrap_err());
            assert!(writer.pending.is_none() && writer.members.is_empty());
        }
    }

    #[test]
    fn original_pending_emits_matching_sidecar_and_waits_for_exact_ack() {
        let (mut writer, episode) = writer_fixture();
        let original = &episode["decisions"][0];
        let frame = &original["frame"];
        let deadline = f64::MAX;
        let mut capture = pending_fixture(&episode, &writer.policies[0]);
        let command = capture["command"].clone();
        let budget = Budget::new(64 << 20);
        let control = Control::new(deadline).unwrap();
        let frame_hash = capture["frame"]["frame_hash"].clone();
        capture["frame"]["frame_hash"] = json!("0".repeat(64));
        assert!(
            writer
                .consume(
                    "pending",
                    &serde_json::to_vec(&capture).unwrap(),
                    &budget,
                    &control
                )
                .is_err()
        );
        assert!(writer.pending.is_none() && writer.members.is_empty());
        capture["frame"]["frame_hash"] = frame_hash;
        writer
            .consume(
                "pending",
                &serde_json::to_vec(&capture).unwrap(),
                &budget,
                &control,
            )
            .unwrap();
        let revision = frame["revision"].as_u64().unwrap();
        let mut ack = ack_fixture(&capture, "active", Value::Null);
        ack["acknowledgement"]["state_revision"] = json!(revision + 2);
        assert!(
            writer
                .consume("ack", &serde_json::to_vec(&ack).unwrap(), &budget, &control)
                .is_err()
        );
        assert_eq!(writer.learner_rows().len(), 0);
        ack["acknowledgement"]["state_revision"] = json!(revision + 1);
        writer
            .consume("ack", &serde_json::to_vec(&ack).unwrap(), &budget, &control)
            .unwrap();
        let bytes = writer.seats[0].journal.as_ref().unwrap();
        let lines: Vec<Value> = std::str::from_utf8(bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0]["game_id"], "actual-game");
        assert_eq!(
            lines[1],
            json!({"kind":"events","delta":original["delta"],"boundary":frame["boundary"]})
        );
        assert_eq!(lines[2]["frame"], *frame);
        assert_eq!(
            lines[2]["table"]["codebook_sha256"],
            "ef5f5f827dd142d45b15dc54f713d337f9dbc5e7e53607a028fa9f46b16e447e"
        );
        assert_eq!(
            lines[2]["table"]["file"],
            "player-1-decision-0000000000.columns"
        );
        assert_eq!(
            lines[2]["table"]["sha256"],
            format!("{:x}", Sha256::digest(writer.members[0].data()))
        );
        assert_eq!(
            lines[3],
            json!({"decision":0,"kind":"acknowledgement","response":{
            "command_id":command["command_id"],"previous_revision":revision,"state_revision":revision + 1,
            "status":"active","result":null}})
        );
        assert_eq!(
            writer.learner_rows()[0].logprob.to_bits(),
            (-0.0f64).to_bits()
        );
        assert_eq!(
            &*writer.learner_rows()[0].payload,
            &*wire::canonical(&frame["payload"], &budget, &control).unwrap()
        );
        assert!(writer.into_members().is_err());
    }

    #[test]
    fn interrupted_terminal_keeps_pending_decision_and_available_replay() {
        let (mut writer, episode) = writer_fixture();
        let capture = pending_fixture(&episode, &writer.policies[0]);
        consume_fixture(&mut writer, "pending", &capture).unwrap();
        let reason = json!("turn_limit_exceeded");
        let mut terminal =
            terminal_fixture(&writer, json!("actual-game"), "truncated", reason.clone());
        terminal["replays"] = json!([{"viewer_player_id":2, "original_evidence":"retained"}]);
        let first = terminal["banks"][0]["events"][0].clone();
        terminal["banks"][0]["events"][0] =
            json!({"type":"turn_started","turn":1,"active_player":1});
        assert!(consume_fixture(&mut writer, "terminal", &terminal).is_err());
        terminal["banks"][0]["events"][0] = first;

        // Events observed after the last pending record remain in its original
        // terminal bank. They cannot create another accepted decision.
        let events = terminal["banks"][0]["events"].as_array_mut().unwrap();
        events.push(json!({"type":"turn_started","turn":"bad-turn","active_player":1}));
        let final_event = events.len() - 1;
        assert!(consume_fixture(&mut writer, "terminal", &terminal).is_err());
        terminal["banks"][0]["events"][final_event] =
            json!({"type":"turn_started","turn":2,"active_player":1});
        consume_fixture(&mut writer, "terminal", &terminal).unwrap();
        assert!(!writer.requires_training());
        let members = writer.into_members().unwrap();
        let rows = journal_rows(&members, 1);
        assert_eq!(rows.len(), 4);
        assert_eq!(
            rows.last().unwrap(),
            &json!({"kind":"end","end_kind":"truncated",
            "outcome":null,"terminal_reward":null,"final_observation":null,"pending_decisions":[0],
            "simulator_abort_reason":reason})
        );
        let other = journal_rows(&members, 2);
        assert_eq!(other.len(), 2);
        assert_eq!(other.last().unwrap()["pending_decisions"], json!([]));
        let replay = members
            .iter()
            .find(|member| member.name() == "replay-player-2.json")
            .unwrap()
            .data();
        assert_eq!(
            serde_json::from_slice::<Value>(replay).unwrap(),
            terminal["replays"][0]
        );
        let original_terminal = members
            .iter()
            .find(|member| member.name() == "native-terminal.json")
            .unwrap()
            .data();
        assert_eq!(
            serde_json::from_slice::<Value>(original_terminal).unwrap()["banks"],
            terminal["banks"],
        );
    }

    #[test]
    fn journal_only_score_is_recorded_without_a_learner_row_and_replay_is_still_required() {
        let (mut writer, episode) = writer_fixture();
        writer.learners = [false; 2];
        let capture = pending_fixture(&episode, &writer.policies[0]);
        consume_fixture(&mut writer, "pending", &capture).unwrap();
        let outcome = json!({"win":{"winner":1}});
        consume_fixture(&mut writer, "ack", &ack_fixture(&capture, "terminal", outcome.clone()))
            .unwrap();
        assert!(writer.seats.iter().all(|seat| seat.rows.is_empty()));

        let mut terminal = terminal_fixture(&writer, json!("actual-game"), "natural", Value::Null);
        terminal["report"]["outcome"] = outcome;
        terminal["report"]["error"] = Value::Null;
        terminal["report"]["decisions"] = json!(1);
        assert!(consume_fixture(&mut writer, "terminal", &terminal).unwrap_err()
            .to_string().contains("healthy rollout terminal evidence differs"));

        terminal["terminal_observations"] = json!([1, 2].map(|viewer| {
            let mut obs = capture["frame"]["payload"]["observation"].clone();
            obs["viewer_player_id"] = json!(viewer);
            obs["own"]["player_id"] = json!(viewer);
            obs["opponent"]["player_id"] = json!(3 - viewer);
            obs["phase"] = json!("terminal");
            obs["required_choice"] = Value::Null;
            obs["current_player"] = Value::Null;
            obs["actionable"] = json!(false);
            obs["typed_action_schema"] = json!([]);
            obs["result"] = terminal["report"]["outcome"].clone();
            obs
        }));
        let replay = |viewer, turns| json!({
            "game_id":"actual-game","viewer_player_id":viewer,"requested_turn":null,
            "rule_set_version":"true-match-1v1-v2","observation_schema_version":"2",
            "public_event_schema_version":"2","card_ref_scheme":"aes256-card-ref-v1",
            "episode_end":{"type":"terminal","result":terminal["report"]["outcome"]},
            "turns":turns
        });
        let turns = json!([{"turn":1,"active_player":1,"decisions":[{
            "actor":1,"observation":capture["frame"]["payload"]["observation"],"action_options":null,
            "visible_action":{"type":"action","action":capture["command"]["action"]},
            "visible_events":[],"aborted":false
        }]}]);
        terminal["replays"] = json!([replay(1, turns), replay(2, json!([]))]);
        consume_fixture(&mut writer, "terminal", &terminal).unwrap();
        assert!(!writer.requires_training());
        let members = writer.into_members().unwrap();
        assert!(members.iter().any(|member| member.name() == "replay-player-1.json"));
        assert!(members.iter().any(|member| member.name() == "replay-player-2.json"));
        let rows = journal_rows(&members, 1);
        assert_eq!(rows[2]["selection"]["value"], capture["scores"]["value"]);
        assert_eq!(rows[2]["selection"]["logprob"], capture["scores"]["logprob"]);
        assert_eq!(rows.last().unwrap()["end_kind"], "natural");
    }

    #[test]
    fn aborted_ack_with_null_result_still_binds_terminal_disposition() {
        let (mut writer, episode) = writer_fixture();
        let capture = pending_fixture(&episode, &writer.policies[0]);
        consume_fixture(&mut writer, "pending", &capture).unwrap();
        consume_fixture(
            &mut writer,
            "ack",
            &ack_fixture(&capture, "aborted", Value::Null),
        )
        .unwrap();

        let mut terminal =
            terminal_fixture(&writer, json!("actual-game"), "truncated", Value::Null);
        assert!(consume_fixture(&mut writer, "terminal", &terminal).is_err());
        terminal["report"]["simulator_abort_reason"] = json!("turn_limit_exceeded");
        consume_fixture(&mut writer, "terminal", &terminal).unwrap();
        assert!(!writer.requires_training());
        let members = writer.into_members().unwrap();
        let rows = journal_rows(&members, 1);
        assert_eq!(rows[3]["kind"], "acknowledgement");
        assert_eq!(rows[4]["pending_decisions"], json!([]));
        assert_eq!(rows[4]["terminal_reward"], Value::Null);
    }

    #[test]
    fn precreation_failure_keeps_original_terminal_without_seat_journals() {
        let (mut writer, _) = writer_fixture();
        let mut terminal = terminal_fixture(&writer, Value::Null, "incomplete", Value::Null);
        terminal["banks"][0]["events"] =
            json!([{"type":"turn_started","turn":1,"active_player":1}]);
        assert!(consume_fixture(&mut writer, "terminal", &terminal).is_err());
        terminal["banks"][0]["events"] = json!([]);
        consume_fixture(&mut writer, "terminal", &terminal).unwrap();
        assert_eq!(writer.game_id(), None);
        assert!(!writer.requires_training());
        let members = writer.into_members().unwrap();
        assert_eq!(members.len(), 1);
        assert_eq!(members[0].name(), "native-terminal.json");
        assert_eq!(
            serde_json::from_slice::<Value>(members[0].data()).unwrap(),
            pick(&terminal, &["report", "banks", "terminal_observations"]).unwrap()
        );
    }

    #[test]
    fn a_created_game_without_decisions_keeps_both_seat_journals() {
        let (mut writer, _) = writer_fixture();
        let terminal = terminal_fixture(&writer, json!("actual-game"), "incomplete", Value::Null);
        consume_fixture(&mut writer, "terminal", &terminal).unwrap();
        assert_eq!(writer.game_id(), Some("actual-game"));
        let members = writer.into_members().unwrap();
        assert_eq!(members.len(), 3);
        for actor in [1, 2] {
            let rows = journal_rows(&members, actor);
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0]["game_id"], "actual-game");
            assert_eq!(rows[1]["end_kind"], "incomplete");
        }
    }

    #[test]
    fn natural_terminal_with_cleanup_error_keeps_real_rewards_without_learner_evidence() {
        let (mut writer, episode) = writer_fixture();
        let capture = pending_fixture(&episode, &writer.policies[0]);
        consume_fixture(&mut writer, "pending", &capture).unwrap();
        let outcome = json!({"win":{"winner":1}});
        consume_fixture(
            &mut writer,
            "ack",
            &ack_fixture(&capture, "terminal", outcome.clone()),
        )
        .unwrap();

        let mut terminal = terminal_fixture(&writer, json!("actual-game"), "natural", Value::Null);
        terminal["report"]["outcome"] = outcome.clone();
        terminal["report"]["error"] = Value::Null;
        terminal["report"]["cleanup_errors"] = json!(["unable to fetch seat2 Replay"]);
        let observations: Vec<_> = [1, 2]
            .into_iter()
            .map(|actor| {
                let mut obs = capture["frame"]["payload"]["observation"].clone();
                obs["viewer_player_id"] = json!(actor);
                obs["own"]["player_id"] = json!(actor);
                obs["opponent"]["player_id"] = json!(3 - actor);
                obs["phase"] = json!("terminal");
                obs["required_choice"] = Value::Null;
                obs["current_player"] = Value::Null;
                obs["actionable"] = json!(false);
                obs["typed_action_schema"] = json!([]);
                obs["result"] = outcome.clone();
                obs
            })
            .collect();
        terminal["terminal_observations"] = json!(observations);
        consume_fixture(&mut writer, "terminal", &terminal).unwrap();
        assert!(!writer.requires_training());
        let members = writer.into_members().unwrap();
        let first = journal_rows(&members, 1);
        let second = journal_rows(&members, 2);
        assert_eq!(first[4]["kind"], "transition");
        assert_eq!(first[4]["terminal"], true);
        assert_eq!(first[5]["terminal_reward"], 1);
        assert_eq!(first[5]["final_observation"], observations[0]);
        assert_eq!(second.len(), 2);
        assert_eq!(second[1]["terminal_reward"], -1);
        assert_eq!(second[1]["final_observation"], observations[1]);
    }
}

pub(super) struct RowProof {
    pub revision: u64,
    pub frame_hash: String,
    pub table_hash: String,
    pub candidates: usize,
    pub selected: i64,
    pub logprob: f64,
    pub value: f64,
    pub correspondence: Value,
    pub payload: BudgetVec<u8>,
}

pub(super) struct LearnerEvidence {
    pub rows: Vec<RowProof>,
    pub events: Vec<BudgetVec<u8>>,
    pub boundary: Value,
    pub outcome: Value,
    pub facts: Value,
    _admission: Arc<JsonAdmission>,
}
impl LearnerEvidence {
    pub(super) fn retained_bytes(&self) -> usize {
        self.events
            .iter()
            .map(BudgetVec::capacity_bytes)
            .sum::<usize>()
            + self
                .rows
                .iter()
                .map(|row| row.payload.capacity_bytes())
                .sum::<usize>()
    }
}

enum LifecycleAck {
    Natural(Value),
    Aborted,
}

struct Seat {
    header: Value,
    journal: Option<BudgetVec<u8>>,
    events: Vec<Value>,
    prefix: [u8; 32],
    search_state: Option<Value>,
    policy_state: Option<Value>,
    accepted: Vec<Value>,
    rows: Vec<RowProof>,
    last_revision: Option<u64>,
    last_accepted: Option<usize>,
    decisions: usize,
    lifecycle_ack: Option<LifecycleAck>,
    owned: Vec<Arc<JsonAdmission>>,
    actor_event_heap: usize,
}
impl Seat {
    fn initial_search_state(header: &Value) -> Result<Value> {
        Ok(PythonRng::seed(search_seed(seed(header)?)?).state())
    }

    fn new(header: Value, lazy_search_state: bool) -> Result<Self> {
        let search_state = (!lazy_search_state)
            .then(|| Self::initial_search_state(&header))
            .transpose()?;
        Ok(Self {
            header,
            journal: None,
            events: Vec::new(),
            prefix: [0; 32],
            search_state,
            policy_state: None,
            accepted: Vec::new(),
            rows: Vec::new(),
            last_revision: None,
            last_accepted: None,
            decisions: 0,
            lifecycle_ack: None,
            owned: Vec::new(),
            actor_event_heap: 0,
        })
    }

    fn reserve_line_bytes(&mut self, size: usize) -> Result<()> {
        self.journal.as_mut().expect("opened journal").reserve(size)
    }
    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        self.journal
            .as_mut()
            .expect("opened journal")
            .extend_from_slice(bytes)
    }
}

struct Pending {
    viewer: usize,
    command: Value,
    proof: Option<RowProof>,
}

pub(super) struct EpisodeWriter {
    validation: Arc<JournalValidation>,
    profile: WireProfile,
    seats: [Seat; 2],
    trial: String,
    policies: [Value; 2],
    numeric_costs: Value,
    clock: Value,
    learners: [bool; 2],
    deadline: f64,
    rules: Arc<Value>,
    classification: Arc<Value>,
    game: Option<String>,
    pending: Option<Pending>,
    revision: Option<u64>,
    terminal: Option<Value>,
    members: Vec<Member>,
    actor_member_bytes: usize,
    actor_row_bytes: usize,
    actor_encoded_events: [Option<Vec<BudgetVec<u8>>>; 2],
    actor_encoded_event_bytes: usize,
}

fn seed(header: &Value) -> Result<u64> {
    Ok(header
        .require("sampling_seed")?
        .integer(0, u64::MAX as i128)? as u64)
}

fn pinned_frame_contract() -> &'static Value {
    &card_instance::embedded_pins()["action_contract"]
}

fn number(object: &Value, key: &str, max: usize) -> Result<usize> {
    Ok(object.require(key)?.integer(0, max as i128)? as usize)
}

fn candidate_layout(count: usize, elements: usize) -> (Vec<Value>, usize) {
    let mut offset = 0usize;
    let mut columns = Vec::with_capacity(6);
    for (name, dtype, shape, bytes) in [
        ("kinds", "uint8", vec![count], count),
        ("targets", "uint8", vec![count], count),
        ("numerics", "int64", vec![count, 4], 32 * count),
        ("presence", "uint8", vec![count, 4], 4 * count),
        ("offsets", "int64", vec![count + 1], 8 * (count + 1)),
        ("slots", "uint8", vec![elements], elements),
    ] {
        if dtype == "int64" {
            offset = offset.next_multiple_of(8);
        }
        columns
            .push(json!({"name":name,"dtype":dtype,"shape":shape,"offset":offset,"bytes":bytes}));
        offset += bytes;
    }
    (columns, offset)
}

fn emit(
    rows: impl IntoIterator<Item = Value>,
    budget: &Arc<Budget>,
    control: &Control,
) -> Result<BudgetVec<u8>> {
    let mut output = BudgetVec::new(budget);
    for row in rows {
        let bytes = wire::canonical(&row, budget, control)?;
        output.extend_from_slice(&bytes)?;
        output.push(b'\n')?;
    }
    Ok(output)
}

struct LineSink<'a> {
    bytes: &'a mut BudgetVec<u8>,
    failure: Option<crate::error::Error>,
}

impl io::Write for LineSink<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.bytes.extend_from_slice(bytes).map_err(|failure| {
            self.failure = Some(failure);
            io::Error::other("actor Journal line admission failed")
        })?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn append_line<T: Serialize>(out: &mut BudgetVec<u8>, row: &T, control: &Control) -> Result<()> {
    control.check()?;
    let mut sink = LineSink {
        bytes: out,
        failure: None,
    };
    row.serialize(&mut serde_json::Serializer::with_formatter(
        &mut sink,
        PythonFormatter,
    ))
    .map_err(|error_value| {
        sink.failure
            .unwrap_or_else(|| error(error_value.to_string()))
    })?;
    out.push(b'\n')
}

// Field order is the canonical object key order used by the raw Journal path.
#[derive(Serialize)]
struct ActorEventLine<'a> {
    boundary: &'a Value,
    delta: &'a Value,
    kind: &'static str,
}

#[derive(Serialize)]
struct ActorDecisionLine<'a> {
    command: &'a Value,
    decision: usize,
    frame: &'a Value,
    kind: &'static str,
    search_report: &'a Value,
    selection: &'a Value,
    table: &'a Value,
    timings: &'a Value,
}

fn encode_object(value: &Value, budget: &Arc<Budget>, control: &Control) -> Result<BudgetVec<u8>> {
    wire::canonical(value, budget, control)
}

fn pick(source: &Value, names: &[&str]) -> Result<Value> {
    Ok(Value::Object(
        names
            .iter()
            .map(|key| Ok(((*key).into(), source.require(key)?.clone())))
            .collect::<Result<_>>()?,
    ))
}

pub(super) struct JournalValidation {
    recipe: crate::structured_tokens::Recipe,
    codebook_sha256: String,
}

impl JournalValidation {
    pub(super) fn new(budget: &Arc<Budget>, control: &Control) -> Result<Self> {
        let recipe = crate::structured_tokens::Recipe::corrected(16, budget, control)?;
        let codebook_sha256 = digest(
            &json!({"codec":CODEC,"contract":pinned_frame_contract(),
                "action_kinds":card_instance::KINDS,"targets":journal::TARGETS}),
            budget,
            control,
        )?;
        Ok(Self {
            recipe,
            codebook_sha256,
        })
    }
}

fn healthy_terminal(report: &Value) -> bool {
    report["end_kind"] == "natural"
        && report["error"].is_null()
        && report["cleanup_errors"]
            .as_array()
            .is_some_and(Vec::is_empty)
        && report["inference_released"] == true
}

impl EpisodeWriter {
    pub(super) fn new(
        validation: Arc<JournalValidation>,
        headers: [Value; 2],
        trial: String,
        policies: [Value; 2],
        numeric_costs: Value,
        clock: Value,
        learner_viewer: u8,
        deadline: f64,
        rules: Value,
        classification: Value,
    ) -> Result<Self> {
        Self::with_shared_declarations(
            validation, headers, trial, policies, numeric_costs, clock, super::learning_seats(Some(learner_viewer), None)?,
            deadline, Arc::new(rules), Arc::new(classification), false,
        )
    }

    pub(super) fn with_shared_declarations(
        validation: Arc<JournalValidation>,
        headers: [Value; 2],
        trial: String,
        policies: [Value; 2],
        numeric_costs: Value,
        clock: Value,
        learners: [bool; 2],
        deadline: f64,
        rules: Arc<Value>,
        classification: Arc<Value>,
        lazy_search_state: bool,
    ) -> Result<Self> {
        const CLASSIFICATION: &[&str] = &[
            "action_contract",
            "rule_signature",
            "layout_signature",
            "purpose",
            "synthetic_capacity",
        ];
        classification.closed(CLASSIFICATION, &[])?;
        let profile = super::super::wire_profile_for_runtime(classification.require("action_contract")?)?;
        ensure(
            !trial.is_empty(),
            "invalid rollout writer context",
        )?;
        ensure(
            deadline.is_finite() && deadline > 0.0,
            "invalid rollout writer deadline",
        )?;
        ensure(
            learners.iter().enumerate().all(|(seat, &learns)| !learns || policies[seat]["kind"] == "mlp"),
            "rollout writer learner must be MLP",
        )?;
        for (i, (header, policy)) in headers.iter().zip(&policies).enumerate() {
            let kind = policy.require("kind")?.string()?;
            let version = match (kind, policy.get("model_version")) {
                ("mlp", Some(value)) if value == "5" => "5",
                ("mlp", None) => "4",
                (_, None) => "1",
                _ => return Err(error("rollout writer policy version override requires Model5 MLP")),
            };
            if version == "5" {
                let options = header.require("neural")?.require("policy_options")?;
                ensure(
                    options["version"] == version
                        && options["model"]["version"] == version
                        && options["model"]["model_id"] == kind
                        && options["expected_manifest_digest"] == policy["checkpoint"],
                    "rollout writer Model5 descriptor differs from the native policy",
                )?;
            }
            let model = if kind == "refresh" {
                "heuristic_refresh"
            } else {
                kind
            };
            ensure(
                matches!(kind, "mlp" | "heuristic" | "random" | "refresh")
                    && header["kind"] == "header"
                    && header["schema_version"] == 6
                    && header["viewer"] == i + 1
                    && header["purpose"] == "qualified_game"
                    && header["synthetic_capacity"] == false
                    && header["model_id"] == model
                    && header["model_version"] == version
                    && header["bank_episode"] == header["episode_id"]
                    && header["episode_id"] == headers[0]["episode_id"]
                    && header["run_id"] == headers[0]["run_id"]
                    && header["actions"] == headers[0]["actions"]
                    && header["actions"]["action_contract"] == header["action_contract"]
                    && header["generator_version"] == header["actions"]["generator"]
                    && header["catalog"] == profile.catalog_metadata()
                    && header["runtime_evidence"] == headers[0]["runtime_evidence"]
                    && super::super::is_shared_card_instance_contract(&header["action_contract"])
                    && CLASSIFICATION
                        .iter()
                        .all(|k| header[*k] == classification[*k]),
                "rollout writer header or policy binding differs",
            )?;
            ensure(
                header["numeric_costs"] == *policy.get("numeric_costs").unwrap_or(&numeric_costs)
                    && policy["seed"] == seed(header)?,
                "rollout writer costs or policy seed differ",
            )?;
            ensure(
                !header.require("episode_id")?.string()?.is_empty()
                    && !header.require("run_id")?.string()?.is_empty(),
                "empty rollout identity",
            )?;
        }
        let [first, second] = headers;
        Ok(Self {
            validation,
            profile,
            seats: [
                Seat::new(first, lazy_search_state)?,
                Seat::new(second, lazy_search_state)?,
            ],
            trial,
            policies,
            numeric_costs,
            clock,
            learners,
            deadline,
            rules,
            classification,
            game: None,
            pending: None,
            revision: None,
            terminal: None,
            members: Vec::new(),
            actor_member_bytes: 0,
            actor_row_bytes: 0,
            actor_encoded_events: [None, None],
            actor_encoded_event_bytes: 0,
        })
    }

    pub(super) fn consume(
        &mut self,
        kind: &str,
        original: &[u8],
        budget: &Arc<Budget>,
        control: &Control,
    ) -> Result<()> {
        control.check()?;
        ensure(self.terminal.is_none(), "rollout record after terminal")?;
        if kind == "pending" {
            let _admission = wire::admit(original.len(), budget)?;
            let data = parse_pending(original, control)?;
            self.consume_data(kind, original, &data, budget, control)
        } else {
            let document = wire::parse(original, budget, control)?;
            self.consume_data(kind, original, &document.root, budget, control)
        }
    }

    pub(super) fn consume_owned(
        &mut self,
        kind: &str,
        original: &[u8],
        capture: &OwnedAction,
        budget: &Arc<Budget>,
        control: &Control,
    ) -> Result<()> {
        control.check()?;
        ensure(self.terminal.is_none(), "rollout record after terminal")?;
        // The mailbox serializes this exact immutable capture before enqueue.
        // Preserve original-byte admission and the reserved-member scan while
        // borrowing the actor's values instead of decoding another copy.
        let _admission = wire::admit(original.len(), budget)?;
        wire::reject_reserved_number_members(original, control)?;
        match capture {
            OwnedAction::Pending(pending) => {
                ensure(kind == "pending", "rollout typed pending kind differs")?;
                self.check_original_binding(
                    kind,
                    pending.schema,
                    &pending.episode,
                    Some(&pending.game),
                )?;
                let policy = serde_json::to_value(&pending.policy)
                    .map_err(|failure| error(failure.to_string()))?;
                let scores = serde_json::to_value(&pending.scores)
                    .map_err(|failure| error(failure.to_string()))?;
                self.consume_pending(
                    PendingFields {
                        run: &pending.run,
                        trial: &pending.trial,
                        actor: usize::from(pending.actor),
                        frame: &pending.frame,
                        delta: &pending.delta,
                        candidates: CandidateOrigin::Actor(&pending.generated.table),
                        search: &pending.generated.report,
                        selected: pending.selected,
                        command: &pending.command,
                        scores: &scores,
                        search_before: &pending.search_rng_before,
                        search_after: &pending.search_rng_after,
                        policy_before: &pending.policy_state_before,
                        policy_after: &pending.policy_state_after,
                        sampling_seed: pending.sampling_seed,
                        policy: &policy,
                    },
                    &pending.game,
                    budget,
                    control,
                )
            }
            OwnedAction::Ack(ack) => {
                ensure(kind == "ack", "rollout typed ACK kind differs")?;
                self.check_original_binding(kind, ack.schema, &ack.episode, Some(&ack.game))?;
                self.apply_ack(
                    usize::from(ack.actor),
                    &ack.command,
                    &ack.acknowledgement,
                    budget,
                    control,
                )
            }
        }
    }

    pub(super) fn profile(&self) -> WireProfile {
        self.profile
    }

    pub(super) fn check_actor_context(&self, spec: &GameSpec) -> Result<()> {
        let header = &self.seats[0].header;
        ensure(
            header["run_id"] == spec.run
                && header["episode_id"] == spec.episode
                && header["actions"] == spec.actions
                && self.trial == spec.trial
                && self.rules.as_ref() == &spec.rules
                && self.numeric_costs == spec.numeric_costs
                && self.clock == spec.clock
                && [spec.records_learner(1), spec.records_learner(2)] == self.learners
                && self.deadline == spec.deadline,
            "actor Journal registered context differs from the game",
        )?;
        let prepared = spec
            .prepared
            .as_ref()
            .ok_or_else(|| error("prepared actor Journal inputs required"))?;
        for (i, (writer, actor)) in self.policies.iter().zip(&spec.policies).enumerate() {
            let policy =
                serde_json::to_value(actor).map_err(|failure| error(failure.to_string()))?;
            ensure(
                writer == &policy,
                "actor Journal registered policy differs from the game",
            )?;
            let header = &self.seats[i].header;
            prepared.search[i].check_journal_header(header)?;
            let (interval, episode, decisions) = actor.limits.as_ref().map_or(
                (
                    BASELINE_JOURNAL_INTERVAL_EVENTS,
                    BASELINE_JOURNAL_EPISODE_EVENTS,
                    None,
                ),
                |limits| {
                    (
                        limits.max_interval_events,
                        limits.max_episode_events,
                        Some(limits.max_decisions),
                    )
                },
            );
            let caps = &header["caps"];
            ensure(
                caps["max_interval_events"] == interval
                    && caps["max_episode_events"] == episode
                    && caps["max_decisions"].as_u64() == decisions.map(|n| n as u64)
                    && (decisions.is_some()
                        || caps.get("max_decisions").is_some_and(Value::is_null))
                    && caps["max_candidates"] == prepared.config.max_candidates
                    && caps["max_positions"] == prepared.config.max_sequence_length
                    && actor.limits.as_ref().is_none_or(|limits| {
                        prepared.config.max_candidates <= limits.max_candidates
                            && prepared.config.max_sequence_length <= limits.max_positions
                    }),
                "actor Journal registered caps differ from the game",
            )?;
        }
        Ok(())
    }

    pub(super) fn open_actor(
        &mut self,
        game: &str,
        prefixes: [[u8; 32]; 2],
        budget: &Arc<Budget>,
        control: &Control,
    ) -> Result<()> {
        for (seat, prefix) in self.seats.iter_mut().zip(prefixes) {
            seat.header["game_id"] = json!(game);
            seat.prefix = prefix;
            seat.journal = Some(emit([seat.header.clone()], budget, control)?);
        }
        self.game = Some(game.into());
        Ok(())
    }

    /// Terminal output for a pending captured by the match task. The original
    /// ingress, chronology and selection are already bound before Act.
    pub(super) fn write_actor_pending(
        &mut self,
        data: &mut OwnedPending,
        prefix: [u8; 32],
        event_bytes: usize,
        budget: &Arc<Budget>,
        control: &Control,
    ) -> Result<()> {
        let actor = data.actor;
        let viewer = usize::from(actor - 1);
        let seat = &mut self.seats[viewer];
        let count = seat.decisions;
        let frame = &data.frame;
        let delta = &data.delta;
        let table = &data.generated.table;
        let revision = frame["revision"].as_u64().expect("owned frame revision");
        let candidates = table.kinds.len();
        let elements = table.slots.len();
        let (columns, size) = candidate_layout(candidates, elements);
        let name = format!("player-{actor}-decision-{count:010}.columns");
        let candidate = VerifiedCandidate::new(
            format!("{}/{}", data.episode, name),
            journal_candidates::encode_generated(table, size, budget, control)?,
            control,
        )?;
        let descriptor = json!({"schema_version":2,"codec":CODEC,"file":name,"count":candidates,
            "elements":elements,"bytes":size,"sha256":candidate.sha256_hex(),"frame_hash":table.frame_hash,
            "table_hash":table.table_hash,"columns":columns,"action_contract":seat.header["action_contract"],
            "purpose":"qualified_game","synthetic_capacity":false,"codebook_sha256":self.validation.codebook_sha256});
        let logprob = data.scores.as_ref().map(|score| score.logprob);
        let value = data.scores.as_ref().map(|score| score.value);
        let selection = json!({"table_hash":table.table_hash,"index":data.selected,"policy_version":seat.header["policy"],
            "logprob":logprob,"value":value});
        let proof = if self.learners[viewer] {
            let payload = wire::canonical(&frame["payload"], budget, control)?;
            let proof = RowProof {
                revision,
                frame_hash: table.frame_hash.clone(),
                table_hash: table.table_hash.clone(),
                candidates,
                selected: data.selected as i64,
                logprob: logprob.expect("admitted learner score"),
                value: value.expect("admitted learner score"),
                correspondence: json!({"frame_hash":frame["frame_hash"],"payload_sha256":format!("{:x}",Sha256::digest(&*payload)),
                    "revision":revision,"interval_start":frame["interval_start"],"interval_start_hash":frame["interval_start_hash"],
                    "boundary":frame["boundary"],"table_hash":table.table_hash,"selection":selection}),
                payload,
            };
            self.actor_row_bytes += proof.payload.capacity_bytes()
                + std::mem::size_of::<RowProof>()
                + proof.frame_hash.capacity()
                + proof.table_hash.capacity();
            Some(proof)
        } else {
            None
        };
        let journal = seat.journal.as_mut().expect("opened actor Journal");
        if let Some(last) = seat.last_accepted {
            append_line(
                journal,
                &json!({"kind":"transition","decision":last,"next_decision":count,
                "reward":0,"terminal":false}),
                control,
            )?;
        }
        append_line(
            journal,
            &ActorEventLine {
                boundary: &frame["boundary"],
                delta,
                kind: "events",
            },
            control,
        )?;
        append_line(
            journal,
            &ActorDecisionLine {
                command: &data.command,
                decision: count,
                frame,
                kind: "decision",
                search_report: &data.generated.report,
                selection: &selection,
                table: &descriptor,
                timings: &json!({}),
            },
            control,
        )?;
        self.actor_member_bytes += candidate.capacity_bytes();
        self.members.push(Member::Candidate(candidate));
        // This retained Replay-reconciliation copy coexists with the typed
        // input for the current conversion. Match its JSON input charge.
        seat.actor_event_heap += event_bytes * 32;
        let Value::Array(events) = std::mem::take(&mut data.delta["events"]) else {
            unreachable!("owned history delta");
        };
        seat.events.extend(events);
        seat.prefix = prefix;
        seat.last_accepted = None;
        seat.last_revision = Some(revision);
        seat.decisions += 1;
        self.pending = Some(Pending {
            viewer,
            command: data.command.clone(),
            proof,
        });
        Ok(())
    }

    pub(super) fn write_actor_ack(
        &mut self,
        data: &capture::Ack<'_>,
        control: &Control,
    ) -> Result<()> {
        let pending = self.pending.take().expect("seal after matching pending");
        let actual = data.acknowledgement;
        let response = pick(
            actual,
            &[
                "command_id",
                "previous_revision",
                "state_revision",
                "status",
                "result",
            ],
        )?;
        let seat = &mut self.seats[pending.viewer];
        let index = seat.decisions - 1;
        append_line(
            seat.journal.as_mut().expect("opened actor Journal"),
            &json!({"kind":"acknowledgement","decision":index,"response":response}),
            control,
        )?;
        self.record_ack(pending, actual, index);
        Ok(())
    }

    pub(super) fn actor_retained_bytes(&self) -> usize {
        self.actor_member_bytes
            + self.actor_row_bytes
            + self.actor_encoded_event_bytes
            + self
                .seats
                .iter()
                .map(|seat| {
                    seat.journal.as_ref().map_or(0, BudgetVec::capacity_bytes)
                        + seat.actor_event_heap
                        + seat.events.capacity() * std::mem::size_of::<Value>()
                })
                .sum::<usize>()
    }

    pub(super) fn retain_actor_encoded_events(&mut self, seat: usize, events: Option<Vec<BudgetVec<u8>>>) {
        if let Some(events) = events {
            self.actor_encoded_event_bytes +=
                events.iter().map(BudgetVec::capacity_bytes).sum::<usize>();
            self.actor_encoded_events[seat]
                .get_or_insert_with(Vec::new)
                .extend(events);
        }
    }

    fn check_original_binding(
        &self,
        kind: &str,
        schema: &str,
        episode: &str,
        game: Option<&str>,
    ) -> Result<()> {
        let expected_schema = match kind {
            "pending" => "rust-player-pending-v1",
            "ack" => "rust-player-ack-v1",
            "terminal" => "rust-player-terminal-v1",
            _ => return Err(error("unknown rollout storage record")),
        };
        ensure(
            schema == expected_schema && self.seats[0].header["episode_id"] == episode,
            "rollout record kind/episode differs",
        )?;
        ensure(
            game.is_none_or(|game| !game.is_empty()),
            "empty rollout game identity",
        )?;
        ensure(
            self.game.as_deref().is_none_or(|id| Some(id) == game),
            "rollout original game differs",
        )
    }

    fn consume_data(
        &mut self,
        kind: &str,
        original: &[u8],
        data: &Value,
        budget: &Arc<Budget>,
        control: &Control,
    ) -> Result<()> {
        let raw_game = data.require("game")?;
        let game = if kind == "terminal" && raw_game.is_null() {
            None
        } else {
            Some(raw_game.string()?)
        };
        self.check_original_binding(
            kind,
            data.require("schema")?.string()?,
            data.require("episode")?.string()?,
            game,
        )?;
        match kind {
            "pending" => self.consume_pending(
                PendingFields::from_wire(data, original)?,
                game.expect("pending game checked"),
                budget,
                control,
            ),
            "ack" => self.consume_ack(data, budget, control),
            "terminal" => self.consume_terminal(data, game, budget, control),
            _ => unreachable!("record kind checked"),
        }
    }

    fn open(&mut self, game: &str, budget: &Arc<Budget>, control: &Control) -> Result<()> {
        if self.game.is_some() {
            return Ok(());
        }
        for (index, seat) in self.seats.iter_mut().enumerate() {
            seat.header["game_id"] = json!(game);
            seat.prefix = event_prefix_initial(
                (index + 1) as i128,
                seat.header.require("bank_episode")?,
                Some(self.profile.frame_contract()),
                budget,
                control,
            )?;
            seat.journal = Some(emit([seat.header.clone()], budget, control)?);
        }
        self.game = Some(game.into());
        Ok(())
    }

    fn consume_pending(
        &mut self,
        data: PendingFields<'_>,
        game: &str,
        budget: &Arc<Budget>,
        control: &Control,
    ) -> Result<()> {
        let actor = data.actor;
        ensure(matches!(actor, 1 | 2), "invalid rollout pending actor")?;
        let viewer = actor - 1;
        let seat = &self.seats[viewer];
        let policy = &self.policies[viewer];
        ensure(
            self.pending.is_none()
                && !self.seats.iter().any(|s| s.lifecycle_ack.is_some())
                && seat.header["run_id"] == data.run
                && data.trial == self.trial
                && data.policy == policy
                && seat.header["sampling_seed"] == data.sampling_seed,
            "rollout pending chronology or context differs",
        )?;
        let frame = data.frame;
        card_instance::frame_for_rollout(frame, budget, control, self.profile)?;
        let revision = frame.require("revision")?.integer(0, u64::MAX as i128)? as u64;
        ensure(
            self.revision.is_none_or(|previous| previous == revision)
                && seat
                    .last_revision
                    .is_none_or(|previous| previous < revision)
                && frame["actor"] == actor
                && frame["episode"] == seat.header["bank_episode"],
            "rollout frame/accepted revision mismatch",
        )?;
        let delta = data.delta;
        delta.closed(
            &["actor", "episode", "start", "previous_hash", "events"],
            &[],
        )?;
        let events = delta.require("events")?.array()?;
        let caps = seat.header.require("caps")?;
        let interval_cap = number(caps, "max_interval_events", 65536)?;
        let episode_cap = number(caps, "max_episode_events", i32::MAX as usize)?;
        let original_prefix = if self.game.is_none() {
            event_prefix_initial(
                actor as i128,
                seat.header.require("bank_episode")?,
                Some(self.profile.frame_contract()),
                budget,
                control,
            )?
        } else {
            seat.prefix
        };
        ensure(
            delta["actor"] == actor
                && delta["episode"] == frame["episode"]
                && delta["start"] == seat.events.len()
                && frame["interval_start"] == delta["start"]
                && delta["previous_hash"] == event_prefix_text(&original_prefix)
                && delta["previous_hash"] == frame["interval_start_hash"]
                && events.len() <= interval_cap
                && seat.events.len() + events.len() <= episode_cap
                && frame["boundary"]["end"] == seat.events.len() + events.len(),
            "rollout event delta original prefix differs",
        )?;
        let mut prefix = original_prefix;
        for event in events {
            card_instance::event_for_profile(event, &self.validation.recipe, budget, control, self.profile, Some(actor as i128))?;
            prefix = event_prefix_next(&prefix, event, budget, control)?;
        }
        ensure(
            frame["boundary"]["prefix_hash"] == event_prefix_text(&prefix),
            "rollout frame event boundary differs",
        )?;
        let search = data.search;
        ensure(
            data.candidates.action_contract() == &seat.header["action_contract"]
                && &search["rng_before"] == data.search_before
                && &search["rng_after"] == data.search_after,
            "rollout candidate contract or original RNG differs",
        )?;
        let initial_search_state;
        let search_state = match &seat.search_state {
            Some(state) => state,
            None => {
                // Actor capture owns its RNG state. Construct the wire state
                // only if this writer actually consumes a wire pending.
                initial_search_state = Seat::initial_search_state(&seat.header)?;
                &initial_search_state
            }
        };
        journal::report_context_for_table(
            search,
            &seat.header,
            data.candidates.report_table(),
            search_state,
            budget,
            control,
            true,
        )?;
        let candidates = search
            .require("selected")?
            .integer(1, number(caps, "max_candidates", 65536)? as i128)?
            as usize;
        let elements = number(search, "selected_elements", 18 * candidates)?;
        let selected = data.selected;
        ensure(selected < candidates, "selected candidate outside table")?;
        let (columns, size) = candidate_layout(candidates, elements);
        let max_positions = caps.require("max_positions")?.integer(1, 18)? as usize;
        let count = seat.decisions;
        ensure(
            count <= u32::MAX as usize
                && (caps["max_decisions"].is_null()
                    || count < number(caps, "max_decisions", usize::MAX)?),
            "rollout decision capacity exceeded",
        )?;
        let temporary = budget.reserve(size)?;
        let sidecar = data
            .candidates
            .check(frame, selected, max_positions, size)?;
        ensure(
            sidecar.frame_hash == frame["frame_hash"]
                && sidecar.table_hash == search["table_hash"]
                && sidecar.selected == selected
                && sidecar.count == candidates
                && sidecar.elements == elements,
            "rollout frame/table/report binding differs",
        )?;
        let command = data.command;
        let action = wire::parse(&sidecar.action, budget, control)?;
        journal::command(command, frame, &action.root, budget, control)?;
        let learned = policy["kind"] == "mlp";
        let raw_scores = data.scores;
        let (logprob, value, policy_state) = if learned {
            raw_scores.closed(&["identity", "logprob", "sample", "value"], &[])?;
            let expected = json!({"run":seat.header["run_id"],"trial":self.trial,"game":game,
                "player":actor,"epoch":policy["epoch"],"request":count,"revision":revision,
                "checkpoint":policy["checkpoint"],"deadline":self.deadline});
            ensure(
                raw_scores["identity"] == expected
                    && raw_scores["sample"] == selected
                    && data.policy_before.is_null()
                    && data.policy_after.is_null(),
                "rollout learned policy score identity differs",
            )?;
            let score = |key| {
                raw_scores
                    .require(key)?
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| error("rollout score must be finite"))
            };
            (Some(score("logprob")?), Some(score("value")?), None)
        } else {
            ensure(
                raw_scores.is_null() && !self.learners[viewer],
                "rollout baseline provided learned scores",
            )?;
            let before = data.policy_before;
            let after = data.policy_after;
            before.closed(&["rng", "refresh"], &[])?;
            after.closed(&["rng", "refresh"], &[])?;
            let mut rng = PythonRng::from_state(before.require("rng")?)?;
            ensure(
                match &seat.policy_state {
                    Some(previous) => previous == before,
                    None => before["rng"] == PythonRng::seed(seed(&seat.header)?).state(),
                },
                "rollout baseline RNG continuity differs",
            )?;
            if policy["kind"] == "random" {
                ensure(
                    rng.range(candidates as u64)? == selected as u64,
                    "rollout Random selection differs",
                )?;
            }
            ensure(
                rng.state() == after["rng"],
                "rollout baseline RNG transition differs",
            )?;
            (None, None, Some(after.clone()))
        };
        let name = format!("player-{actor}-decision-{count:010}.columns");
        let descriptor = json!({"schema_version":2,"codec":CODEC,"file":name,"count":candidates,
            "elements":elements,"bytes":size,"sha256":sidecar.sha256,"frame_hash":sidecar.frame_hash,
            "table_hash":sidecar.table_hash,"columns":columns,"action_contract":seat.header["action_contract"],
            "purpose":"qualified_game","synthetic_capacity":false,"codebook_sha256":self.validation.codebook_sha256});
        let selection = json!({"table_hash":sidecar.table_hash,"index":selected,"policy_version":seat.header["policy"],
            "logprob":raw_scores["logprob"],"value":raw_scores["value"]});
        let proof = if self.learners[viewer] {
            let payload = wire::canonical(frame.require("payload")?, budget, control)?;
            Some(RowProof {
                revision,
                frame_hash: sidecar.frame_hash.into(),
                table_hash: sidecar.table_hash.into(),
                candidates,
                selected: selected as i64,
                logprob: logprob.ok_or_else(|| error("learner logprob absent"))?,
                value: value.ok_or_else(|| error("learner value absent"))?,
                correspondence: json!({"frame_hash":frame["frame_hash"],"payload_sha256":format!("{:x}",Sha256::digest(&*payload)),
                    "revision":revision,"interval_start":frame["interval_start"],"interval_start_hash":frame["interval_start_hash"],
                    "boundary":frame["boundary"],"table_hash":sidecar.table_hash,"selection":selection}),
                payload,
            })
        } else {
            None
        };
        let mut rows = Vec::with_capacity(3);
        if let Some(last) = seat.last_accepted {
            rows.push(json!({"kind":"transition","decision":last,"next_decision":count,"reward":0,"terminal":false}));
        }
        rows.push(json!({"kind":"events","delta":delta,"boundary":frame["boundary"]}));
        rows.push(
            json!({"kind":"decision","decision":count,"frame":frame,"table":descriptor,
            "search_report":search,"selection":selection,"command":command,"timings":{}}),
        );
        let lines = emit(rows, budget, control)?;
        let mut member = BudgetVec::with_capacity(budget, size)?;
        member.extend_from_slice(&sidecar.payload)?;
        drop(sidecar);
        drop(temporary);
        // Owned parsed event/policy state and row proof outlive the transport parse.
        let retained = wire::canonical(
            &json!({"events":events,"search":search["rng_after"],"policy":policy_state,
            "row":proof.as_ref().map(|p| &p.correspondence),"command":command}),
            budget,
            control,
        )?;
        let owned = wire::admit(retained.len(), budget)?;
        self.open(game, budget, control)?;
        let seat = &mut self.seats[viewer];
        seat.reserve_line_bytes(lines.len())?;
        control.check()?;
        seat.append(&lines)?;
        self.members.push(Member::Bytes(name, member));
        seat.owned.push(owned);
        seat.events.extend(events.iter().cloned());
        seat.prefix = prefix;
        seat.search_state = Some(search["rng_after"].clone());
        seat.policy_state = policy_state;
        seat.last_accepted = None;
        seat.last_revision = Some(revision);
        seat.decisions += 1;
        self.pending = Some(Pending {
            viewer,
            command: command.clone(),
            proof,
        });
        Ok(())
    }

    fn consume_ack(&mut self, data: &Value, budget: &Arc<Budget>, control: &Control) -> Result<()> {
        data.closed(
            &[
                "schema",
                "game",
                "episode",
                "actor",
                "command",
                "acknowledgement",
            ],
            &[],
        )?;
        self.apply_ack(
            data.require("actor")?.integer(1, 2)? as usize,
            data.require("command")?,
            data.require("acknowledgement")?,
            budget,
            control,
        )
    }

    fn apply_ack(
        &mut self,
        actor: usize,
        command: &Value,
        actual: &Value,
        budget: &Arc<Budget>,
        control: &Control,
    ) -> Result<()> {
        let pending = self
            .pending
            .as_ref()
            .ok_or_else(|| error("rollout ACK lacks pending original"))?;
        let viewer = pending.viewer;
        ensure(
            actor == viewer + 1 && command == &pending.command,
            "rollout ACK command/actor differs",
        )?;
        Http::validate_act_ack_for_profile(
            actual,
            (viewer + 1) as u8,
            &pending.command,
            Some(&self.validation.recipe),
            self.profile,
        )?;
        let ack = pick(
            actual,
            &[
                "command_id",
                "previous_revision",
                "state_revision",
                "status",
                "result",
            ],
        )?;
        journal::acknowledgement(&ack, &pending.command)?;
        let seat = &mut self.seats[viewer];
        let index = seat.decisions - 1;
        let append = emit(
            [json!({"kind":"acknowledgement","decision":index,"response":ack})],
            budget,
            control,
        )?;
        seat.reserve_line_bytes(append.len())?;
        control.check()?;
        seat.append(&append)?;
        let pending = self.pending.take().expect("checked pending");
        self.record_ack(pending, actual, index);
        Ok(())
    }

    fn record_ack(&mut self, pending: Pending, actual: &Value, index: usize) {
        self.revision = actual["state_revision"].as_u64();
        let seat = &mut self.seats[pending.viewer];
        seat.last_accepted = Some(index);
        match actual["status"].as_str().expect("validated status") {
            "terminal" => {
                seat.lifecycle_ack = Some(LifecycleAck::Natural(actual["result"].clone()))
            }
            "aborted" => seat.lifecycle_ack = Some(LifecycleAck::Aborted),
            _ => {}
        }
        if actual["status"] == "active" || actual["status"] == "terminal" {
            seat.accepted.push(pending.command["action"].clone());
            if let Some(proof) = pending.proof {
                seat.rows.push(proof);
            }
        }
    }

    fn consume_terminal(
        &mut self,
        data: &Value,
        game: Option<&str>,
        budget: &Arc<Budget>,
        control: &Control,
    ) -> Result<()> {
        data.closed(
            &[
                "schema",
                "report",
                "run",
                "trial",
                "episode",
                "game",
                "runtime_evidence",
                "actions",
                "rules",
                "numeric_costs",
                "clock",
                "policies",
                "terminal_observations",
                "replays",
                "banks",
            ],
            &[],
        )?;
        let header = &self.seats[0].header;
        ensure(
            data["run"] == header["run_id"]
                && data["trial"] == self.trial
                && data["runtime_evidence"] == header["runtime_evidence"]
                && data["actions"] == header["actions"]
                && &data["rules"] == self.rules.as_ref()
                && data["numeric_costs"] == self.numeric_costs
                && data["clock"] == self.clock
                && data["policies"].array()? == self.policies,
            "rollout terminal controls differ",
        )?;
        let report = data.require("report")?;
        report.closed(
            &[
                "episode",
                "game",
                "end_kind",
                "outcome",
                "simulator_abort_reason",
                "decisions",
                "error",
                "cleanup_errors",
                "storage_accepted",
                "inference_released",
            ],
            &["shared_slot"],
        )?;
        ensure(
            report["episode"] == data["episode"]
                && report["game"] == data["game"]
                && report["storage_accepted"] == false,
            "rollout terminal report identity differs",
        )?;
        if let Some(receipt) = report.get("shared_slot") {
            super::super::http::validate_committed_slot(
                receipt, data["episode"].string()?, data["game"].string()?,
            )?;
        }
        if !report["error"].is_null() {
            report["error"].string()?;
        }
        for error in report["cleanup_errors"].array()? {
            error.string()?;
        }
        report["inference_released"].boolean()?;
        let end_kind = report.require("end_kind")?.string()?;
        ensure(
            matches!(
                end_kind,
                "natural" | "truncated" | "aborted" | "cancelled" | "incomplete"
            ),
            "unknown rollout terminal disposition",
        )?;
        let reason = report.require("simulator_abort_reason")?;
        let abort_kind = if reason.is_null() {
            "aborted"
        } else {
            crate::validation::text_value(reason)?;
            let kind = if reason == "turn_limit_exceeded" {
                "truncated"
            } else {
                "aborted"
            };
            ensure(end_kind == kind, "rollout abort reason/disposition differs")?;
            kind
        };
        let outcome = report.require("outcome")?;
        let natural = end_kind == "natural";
        let healthy = healthy_terminal(report);
        let observations = data.require("terminal_observations")?.array()?;
        let banks = data.require("banks")?.array()?;
        let replays = data.require("replays")?.array()?;
        ensure(banks.len() == 2, "both original rollout banks required")?;
        if natural {
            crate::validation::result(outcome)?;
            ensure(
                game.is_some() && !outcome.is_null() && self.pending.is_none(),
                "natural rollout requires a game, an outcome and no pending decisions",
            )?;
        }
        if healthy {
            ensure(
                observations.len() == 2
                    && replays.len() == 2
                    && report["decisions"] == self.seats.iter().map(|s| s.decisions).sum::<usize>()
                    && self.learners.iter().enumerate().all(|(seat, &learns)| {
                        !learns || self.seats[seat].decisions == self.seats[seat].rows.len()
                    }),
                "healthy rollout terminal evidence differs",
            )?;
        }

        let winner = outcome.get("win").and_then(|v| v["winner"].as_u64());
        let mut terminal_lines = Vec::with_capacity(2);
        for (viewer, seat) in self.seats.iter().enumerate() {
            let actor = viewer + 1;
            let bank = &banks[viewer];
            bank.closed(&["actor", "episode", "events", "cursor"], &[])?;
            let events = bank["events"].array()?;
            ensure(
                bank["actor"] == actor
                    && bank["episode"] == data["episode"]
                    && events.starts_with(&seat.events),
                "rollout terminal bank differs from journal event prefix",
            )?;
            if game.is_none() {
                ensure(
                    events.is_empty(),
                    "rollout bank events without a created game",
                )?;
                continue;
            }
            for event in events {
                card_instance::event_for_profile(event, &self.validation.recipe, budget, control, self.profile, Some(actor as i128))?;
            }
            if let Some(ack) = &seat.lifecycle_ack {
                let (expected, ack_outcome) = match ack {
                    LifecycleAck::Natural(result) => ("natural", result),
                    LifecycleAck::Aborted => (abort_kind, &Value::Null),
                };
                ensure(
                    end_kind == expected && ack_outcome == outcome,
                    "rollout lifecycle ACK differs from terminal disposition",
                )?;
            }
            let mut rows = Vec::with_capacity(2);
            let (reward, observation) = if natural {
                let observation = observations
                    .iter()
                    .rfind(|v| v["viewer_player_id"] == actor)
                    .ok_or_else(|| error("missing own terminal observation"))?;
                card_instance::observation_for_profile(observation, Some(actor as i128), budget, control, false, self.profile)?;
                ensure(
                    observation["phase"] == "terminal" && observation["result"] == *outcome,
                    "rollout final observation/outcome differs",
                )?;
                let reward = winner.map_or(0, |winner| if winner == actor as u64 { 1 } else { -1 });
                if let Some(last) = seat.last_accepted {
                    rows.push(
                        json!({"kind":"transition","decision":last,"next_decision":null,
                        "reward":reward,"terminal":true}),
                    );
                }
                (json!(reward), observation)
            } else {
                (Value::Null, &Value::Null)
            };
            let pending: Vec<_> = self
                .pending
                .as_ref()
                .filter(|p| p.viewer == viewer)
                .map(|_| seat.decisions - 1)
                .into_iter()
                .collect();
            rows.push(json!({"kind":"end","end_kind":end_kind,
                "outcome": if natural { outcome } else { &Value::Null },
                "terminal_reward":reward,"final_observation":observation,
                "pending_decisions":pending,"simulator_abort_reason":reason}));
            terminal_lines.push(emit(rows, budget, control)?);
        }

        // In an unhealthy game a participant Replay can be unavailable or its
        // reconciliation can be the error under investigation. Preserve the
        // bytes the actor actually got. Only a healthy terminal qualifies them
        // as accepted terminal evidence for this game.
        let mut replay_members = [false; 2];
        let mut members = Vec::with_capacity(replays.len() + 1);
        for replay in replays {
            let viewer = replay
                .get("viewer_player_id")
                .or_else(|| replay.get("viewer"))
                .ok_or_else(|| error("rollout Replay viewer required"))?
                .integer(1, 2)? as usize;
            ensure(
                !replay_members[viewer - 1],
                "duplicate rollout Replay viewer",
            )?;
            replay_members[viewer - 1] = true;
            if healthy {
                let accepted: Vec<_> = self.seats[viewer - 1].accepted.iter().collect();
                let closure = card_instance::reconcile_replay_for_profile(
                    replay,
                    game.expect("natural rollout game checked"),
                    viewer as i128,
                    &accepted,
                    outcome,
                    budget,
                    control,
                    self.profile,
                )?;
                ensure(
                    closure.is_some_and(|v| v["type"] == "terminal" && v["result"] == *outcome),
                    "rollout Replay terminal closure differs",
                )?;
            }
            members.push(Member::Bytes(
                format!("replay-player-{viewer}.json"),
                encode_object(replay, budget, control)?,
            ));
        }
        members.push(Member::Bytes(
            "native-terminal.json".into(),
            encode_object(
                &pick(data, &["report", "banks", "terminal_observations"])?,
                budget,
                control,
            )?,
        ));
        if let Some(game) = game {
            self.open(game, budget, control)?;
            for (seat, end) in self.seats.iter_mut().zip(&terminal_lines) {
                seat.reserve_line_bytes(end.len())?;
            }
            control.check()?;
            for (seat, end) in self.seats.iter_mut().zip(&terminal_lines) {
                seat.append(end)?;
            }
        }
        self.members.extend(members);
        self.terminal = Some(report.clone());
        Ok(())
    }

    pub(super) fn retained_bytes(&self) -> usize {
        self.members
            .iter()
            .map(Member::capacity_bytes)
            .sum::<usize>()
            + self
                .seats
                .iter()
                .map(|seat| {
                    seat.journal.as_ref().map_or(0, BudgetVec::capacity_bytes)
                        + seat.actor_event_heap
                        + seat
                            .rows
                            .iter()
                            .map(|r| r.payload.capacity_bytes())
                            .sum::<usize>()
                })
                .sum::<usize>()
            + self
                .pending
                .as_ref()
                .and_then(|p| p.proof.as_ref())
                .map_or(0, |r| r.payload.capacity_bytes())
            + self.actor_encoded_event_bytes
    }

    #[cfg(test)]
    fn learner_rows(&self) -> &[RowProof] {
        &self.seats[self.learners.iter().position(|&learns| learns).unwrap()].rows
    }
    fn learner_boundary(&self, learner: usize) -> Value {
        let seat = &self.seats[learner];
        json!({"end":seat.events.len(),"prefix_hash":event_prefix_text(&seat.prefix)})
    }
    pub(super) fn game_id(&self) -> Option<&str> {
        self.game.as_deref()
    }

    pub(super) fn terminal(&self) -> Option<&Value> {
        self.terminal.as_ref()
    }
    pub(super) fn requires_training(&self) -> bool {
        self.learners.contains(&true) && self.terminal.as_ref().is_some_and(healthy_terminal)
    }

    pub(super) fn into_completed(
        mut self,
        training: &[Arc<Episode>],
        budget: &Arc<Budget>,
        control: &Control,
    ) -> Result<(Vec<Member>, Vec<LearnerEvidence>)> {
        ensure(
            self.requires_training() && training.len() == self.learners.iter().filter(|&&learns| learns).count(),
            "rollout learner evidence requires all planned natural terminal seats",
        )?;
        let mut evidence = Vec::with_capacity(training.len());
        for (seat, numeric) in self.learners.into_iter().enumerate()
            .filter_map(|(seat, learns)| learns.then_some(seat)).zip(training)
        {
            evidence.push(self.complete_learner(seat, numeric, budget, control)?);
        }
        Ok((self.into_members()?, evidence))
    }

    fn complete_learner(
        &mut self, learner_seat: usize, training: &Episode, budget: &Arc<Budget>, control: &Control,
    ) -> Result<LearnerEvidence> {
        control.check()?;
        let terminal = self
            .terminal
            .as_ref()
            .ok_or_else(|| error("rollout evidence requires the original terminal"))?;
        let outcome = terminal.require("outcome")?;
        let winner = if outcome == "draw" {
            None
        } else {
            Some(outcome.require("win")?.require("winner")?.integer(1, 2)? as u8)
        };
        let learner = &self.seats[learner_seat];
        let game = self
            .game
            .as_deref()
            .ok_or_else(|| error("rollout terminal lacks original game identity"))?;
        let header = &learner.header;
        let policy = &self.policies[learner_seat];
        let viewer = (learner_seat + 1) as u8;
        let checkpoint = policy.require("checkpoint")?.string()?;
        let epoch = policy.require("epoch")?.integer(0, u64::MAX as i128)? as u64;
        let episode = header.require("episode_id")?;
        training.require_identity(
            header.require("run_id")?.string()?,
            &self.trial,
            episode.string()?,
            game,
            viewer,
            checkpoint,
            epoch,
            learner.rows.len(),
            winner,
        )?;
        for (decision, row) in learner.rows.iter().enumerate() {
            control.check()?;
            training.require_row(
                decision,
                row.revision,
                &row.frame_hash,
                &row.table_hash,
                row.candidates,
                row.selected,
                row.logprob,
                row.value,
            )?;
        }

        let boundary = self.learner_boundary(learner_seat);
        let digest = episode_digest_context(
            &self.classification,
            &json!(viewer),
            header.require("bank_episode")?,
            &boundary,
            learner.rows.iter().map(|row| &row.correspondence),
            terminal.require("end_kind")?,
            outcome,
            terminal.require("simulator_abort_reason")?,
            budget,
            control,
            SourceFormat::Corrected,
        )?;
        let facts = json!({"episode_id":episode,"game_id":game,"viewer":viewer,"checkpoint":checkpoint,
            "epoch":epoch,"decisions":learner.rows.len(),"episode_digest":digest});
        let events = match self.actor_encoded_events[learner_seat].take() {
            Some(events) => events,
            None => learner
                .events
                .iter()
                .map(|event| wire::canonical(event, budget, control))
                .collect::<Result<Vec<_>>>()?,
        };
        let mut retained = 0usize;
        for data in learner
            .rows
            .iter()
            .map(|row| &row.correspondence)
            .chain([&facts, &boundary, outcome])
        {
            let len = wire::canonical(data, budget, control)?.len();
            retained = retained
                .checked_add(len)
                .ok_or_else(|| crate::error::Error::resource("learner evidence size overflow"))?;
        }
        let _admission = wire::admit(retained, budget)?;
        let outcome = outcome.clone();
        let rows = std::mem::take(&mut self.seats[learner_seat].rows);
        Ok(LearnerEvidence {
            rows,
            events,
            boundary,
            outcome,
            facts,
            _admission,
        })
    }

    pub(super) fn into_members(mut self) -> Result<Vec<Member>> {
        ensure(
            self.terminal.is_some(),
            "rollout journal original terminal required",
        )?;
        if self.game.is_some() {
            for (viewer, seat) in self.seats.into_iter().enumerate() {
                self.members.push(Member::Bytes(
                    format!("player-{}.jsonl", viewer + 1),
                    seat.journal
                        .ok_or_else(|| error("rollout journal not opened"))?,
                ));
            }
        }
        Ok(self.members)
    }
}
