//! Semantic Eval8 audit of admitted in-memory Pack members. Original-file
//! custody, SQLite checks, and publication remain with the caller.
use super::{card_instance, field, healthy_group, nullable, require};
use crate::{
    budget::{Budget, BudgetVec, Control},
    episode_pool,
    error::{Error, Result},
    json::{self, Document, Value, ValueExt},
    logical_artifacts,
    structured_journal::{
        Journal, JournalInputs,
        card_instance::{self as dto, WireProfile},
    },
    telemetry::Telemetry,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};
use rayon::prelude::*;
use std::{
    path::Path,
    sync::{Arc, Mutex},
};

struct Member {
    name: BudgetVec<u8>,
    bytes: BudgetVec<u8>,
}
struct PairInput {
    context: BudgetVec<u8>,
    members: BudgetVec<Member>,
}

fn copy_bytes(input: &[u8], budget: &Arc<Budget>) -> Result<BudgetVec<u8>> {
    let mut output = BudgetVec::with_capacity(budget, input.len())?;
    output.extend_from_slice(input)?;
    Ok(output)
}

struct Snapshot<'a> {
    members: &'a [Member],
    used: BudgetVec<bool>,
    budget: &'a Arc<Budget>,
    control: &'a Control,
    max_source_bytes: usize,
}

impl<'a> Snapshot<'a> {
    fn new(
        members: &'a [Member],
        budget: &'a Arc<Budget>,
        control: &'a Control,
        max_source_bytes: usize,
    ) -> Result<Self> {
        let mut used = BudgetVec::with_capacity(budget, members.len())?;
        used.resize(members.len(), false)?;
        Ok(Self {
            members,
            used,
            budget,
            control,
            max_source_bytes,
        })
    }

    fn read(&mut self, path: &Path, limit: usize) -> Result<&[u8]> {
        self.control.check()?;
        let name = path
            .to_str()
            .ok_or_else(|| Error::contract("Eval8 member name requires UTF-8"))?;
        logical_artifacts::member_name(name)?;
        let index = self
            .members
            .binary_search_by(|member| member.name[..].cmp(name.as_bytes()))
            .map_err(|_| Error::contract("missing Eval8 original member"))?;
        require(
            !self.used[index],
            "duplicate Eval8 original member reference",
        )?;
        let bytes = &self.members[index].bytes;
        if bytes.len() > limit.min(self.max_source_bytes) {
            return Err(Error::resource("bounded Eval8 original member required"));
        }
        self.used[index] = true;
        Ok(bytes)
    }

    fn object(&mut self, path: &Path) -> Result<Document> {
        let control = self.control;
        let budget = self.budget;
        let max_bytes = self.max_source_bytes;
        logical_artifacts::parse(self.read(path, max_bytes)?, budget, control)
    }
}

struct JournalSnapshot<'a, 'b> {
    episode: &'a Path,
    snapshot: &'a mut Snapshot<'b>,
}

impl JournalInputs for JournalSnapshot<'_, '_> {
    fn root(&self) -> &Path {
        self.episode
    }

    fn bytes(&mut self, path: &Path, limit: usize) -> Result<BudgetVec<u8>> {
        let leaf = path
            .strip_prefix(self.episode)
            .ok()
            .and_then(Path::to_str)
            .ok_or_else(|| Error::contract("foreign Eval8 Journal member path"))?;
        crate::structured_controls::basename(leaf)?;
        let budget = self.snapshot.budget;
        copy_bytes(self.snapshot.read(path, limit)?, budget)
    }

    fn parse_json(&self, bytes: &[u8]) -> Result<Document> {
        logical_artifacts::parse(bytes, self.snapshot.budget, self.snapshot.control)
    }

    fn recheck(&self) -> Result<()> {
        self.snapshot.control.check()
    }
}

fn both(value: &Value) -> Result<&[Value; 2]> {
    value
        .array()?
        .try_into()
        .map_err(|_| Error::contract("exact Eval8 seat pair required"))
}

fn check_result_and_terminal(
    snapshot: &mut Snapshot<'_>,
    episode: &Value,
    index: &Value,
    slot: &Value,
    group_id: &str,
    name: &str,
) -> Result<()> {
    let root = Path::new(name);
    let first_player = episode.require("first_player")?.integer(1, 2)?;
    let result = snapshot.object(&root.join("result.json"))?;
    for (key, expected) in episode.object()? {
        require(
            nullable(&result.root, key) == expected,
            "Eval8 original result differs from manifest",
        )?;
    }
    let terminal = snapshot.object(&root.join("native-terminal.json"))?;
    let report = terminal.root.require("report")?;
    let observations = both(terminal.root.require("terminal_observations")?)?;
    require(
        field(report, "episode")? == name
            && report.require("game")? == episode.require("game_id")?
            && report.require("end_kind")? == episode.require("end_kind")?
            && report.require("error")? == episode.require("failure")?
            && report.require("outcome")? == episode.require("outcome")?
            && report.require("decisions")? == episode.require("decisions")?
            && report.require("shared_slot")? == slot
            && report.require("inference_released")?.boolean()?
            && observations.iter().all(|view| {
                view.get("first_player")
                    .is_some_and(|value| value.integer(first_player, first_player).is_ok())
            }),
        "native archived terminal differs from the original actor and result",
    )?;
    index.closed(&["episode_id", "game_id", "group_id", "record"], &[])?;
    require(
        field(index, "episode_id")? == name
            && field(index, "group_id")? == group_id
            && index.require("game_id")? == episode.require("game_id")?
            && index.require("record")? == report,
        "packed episode index differs from original result",
    )
}

fn check_journals(
    snapshot: &mut Snapshot<'_>,
    root: &Path,
    episode: &Value,
    spec: &Value,
    role: &card_instance::RoleContext<'_>,
    profile: WireProfile,
    max_record_bytes: usize,
) -> Result<usize> {
    let budget = snapshot.budget;
    let control = snapshot.control;
    let mut accepted_sum = 0;
    for (viewer, journal_name, replay_name) in [
        (1, "player-1.jsonl", "replay-player-1.json"),
        (2, "player-2.jsonl", "replay-player-2.json"),
    ] {
        let max_source = snapshot.max_source_bytes;
        let journal = Journal::parse_eval8(
            &mut JournalSnapshot {
                snapshot,
                episode: root,
            },
            journal_name,
            budget.clone(),
            control.clone(),
            max_source,
            max_record_bytes,
        )?;
        // The parser already ran header6, including the canonical LF-terminated
        // inference-manifest hash and model, contract, and generation binding.
        card_instance::check_role(
            journal.header_value(),
            role,
            episode,
            spec,
            viewer,
            budget,
            control,
        )?;
        let binding = role
            .policy_bindings
            .require(field(journal.header_value(), "policy")?)?;
        let expected_version = match field(binding, "model_id")? {
            "heuristic" | "heuristic_refresh" => "1",
            "mlp" => "5",
            _ => return Err(Error::contract("unsupported Eval8 policy role")),
        };
        require(
            field(journal.header_value(), "model_version")? == expected_version,
            "Eval8 frozen model version mismatch",
        )?;
        let end = journal.end_value();
        require(
            field(end, "end_kind")? == "natural"
                && end.require("outcome")? == episode.require("outcome")?
                && end.require("simulator_abort_reason")?.is_null(),
            "original Eval8 Journal outcome/terminal differs",
        )?;
        let replay = snapshot.object(&root.join(replay_name))?;
        let _accepted_refs =
            budget.reserve(journal.accepted_count() * std::mem::size_of::<&Value>())?;
        let actions = journal.accepted_actions()?;
        let closure = dto::reconcile_replay_for_profile(
            &replay.root,
            field(episode, "game_id")?,
            viewer,
            &actions,
            episode.require("outcome")?,
            budget,
            control,
            profile,
        )?
        .ok_or_else(|| Error::contract("natural Eval8 Replay requires a terminal closure"))?;
        require(
            field(closure, "type")? == "terminal"
                && closure.require("result")? == episode.require("outcome")?,
            "Eval8 Replay terminal result differs",
        )?;
        accepted_sum += journal.accepted_count();
    }
    Ok(accepted_sum)
}

struct PairFacts {
    value: Value,
    _admission: crate::budget::Lease,
}

fn audit_pair(
    pair: &PairInput,
    shared: &Value,
    budget: &Arc<Budget>,
    control: &Control,
    max_source_bytes: usize,
    max_record_bytes: usize,
) -> Result<PairFacts> {
    control.check()?;
    let document = logical_artifacts::parse(&pair.context, budget, control)?;
    let data = &document.root;
    data.closed(
        &[
            "group",
            "group_health",
            "runtime_evidence",
            "episodes",
            "index_group",
            "index_episodes",
        ],
        &[],
    )?;
    let group = data.require("group")?;
    let specs = both(group.require("episodes")?)?;
    let episodes = both(data.require("episodes")?)?;
    let indexes = both(data.require("index_episodes")?)?;
    let health = data.require("group_health")?;
    let slots = both(health.require("shared_slots")?)?;
    let runtime = data.require("runtime_evidence")?;
    let group_id = field(&specs[0], "episode_id")?;
    let other = field(&specs[1], "episode_id")?;
    require(group_id != other, "duplicate Eval8 episode")?;
    require(
        healthy_group(health)? && health.require("runtime_evidence")? == runtime,
        "Eval8 group health or runtime declaration differs",
    )?;

    let index_group = data.require("index_group")?;
    index_group.closed(&["seed", "episode_ids"], &[])?;
    let index_ids = both(index_group.require("episode_ids")?)?;
    require(
        index_group.require("seed")? == group.require("seed")?
            && index_ids[0].string()? == group_id
            && index_ids[1].string()? == other,
        "packed group index differs from original Eval8 schedule",
    )?;

    let actions = shared.require("actions")?;
    let profile = WireProfile::expected(actions.require("action_contract")?)?;
    require(
        matches!(profile, WireProfile::DefenseV3SharedServer)
            && field(actions, "generator")? == dto::GROUPED_GENERATOR_V7,
        "original grouped v7 shared Simulator Eval8 required",
    )?;
    let role = card_instance::RoleContext {
        run_id: shared.require("run_id")?,
        actions,
        policy_bindings: shared.require("policy_bindings")?,
        neural_inputs: Some(shared.require("neural_inputs")?),
        tree_inputs: None,
        runtime,
    };
    let mut snapshot = Snapshot::new(&pair.members, budget, control, max_source_bytes)?;
    let mut accepted = 0;
    for position in 0..2 {
        let spec = &specs[position];
        let expected = &episodes[position];
        let name = field(spec, "episode_id")?;
        crate::structured_controls::basename(name)?;
        let game_id = expected.require("game_id")?;
        require(
            field(expected, "episode_id")? == name
                && expected.require("policies")? == spec.require("policies")?
                && expected.require("seed")? == group.require("seed")?
                && expected.require("pair_id")? == spec.require("pair_id")?
                && field(expected, "end_kind")? == "natural"
                && expected.require("simulator_abort_reason")?.is_null()
                && expected.require("failure")?.is_null()
                && !expected
                    .require("health")?
                    .object()?
                    .values()
                    .any(json::truthy)
                && expected.require("replay_reconciled")?.boolean()?,
            "Eval8 natural result/plan mismatch",
        )?;
        let slot = slots
            .iter()
            .find(|slot| slot.get("slot_id").and_then(Value::as_str) == Some(name))
            .ok_or_else(|| Error::contract("missing Eval8 shared slot"))?;
        require(
            slot.require("game_id")? == game_id,
            "Eval8 shared slot game mismatch",
        )?;
        check_result_and_terminal(
            &mut snapshot,
            expected,
            &indexes[position],
            slot,
            group_id,
            name,
        )?;
        let episode_count = check_journals(
            &mut snapshot,
            Path::new(name),
            expected,
            spec,
            &role,
            profile,
            max_record_bytes,
        )?;
        expected
            .require("decisions")?
            .integer(episode_count as i128, episode_count as i128)?;
        accepted += episode_count;
    }
    require(
        snapshot.used.iter().all(|&used| used),
        "extra Eval8 original members or candidate columns",
    )?;
    // Every selected candidate is represented by one already-checked member;
    // reserve the compact fact's strings, Value entries, and containers.
    let fact_bytes = pair
        .members
        .iter()
        .filter(|m| m.name.ends_with(b".columns"))
        .try_fold(1024 + group_id.len(), |size, m| {
            size.checked_add(128 + m.name.len())
                .ok_or_else(|| Error::resource("Eval8 validation facts size overflow"))
        })?;
    let admission = budget.reserve(fact_bytes)?;
    let names = pair
        .members
        .iter()
        .filter(|m| m.name.ends_with(b".columns"))
        .map(|m| {
            json::text(std::str::from_utf8(&m.name).expect("validated immutable member name"))
        });
    let value = json::object([
        ("group_id", json::text(group_id)),
        ("accepted_decisions", json::integer(accepted as i128)),
        ("candidate_names", json::array(names)),
    ]);
    Ok(PairFacts {
        value,
        _admission: admission,
    })
}

fn audit_batch(
    shared_bytes: &[u8],
    pairs: &[PairInput],
    workers: usize,
    budget: &Arc<Budget>,
    control: &Control,
    max_source_bytes: usize,
    max_record_bytes: usize,
) -> Result<BudgetVec<u8>> {
    control.check()?;
    require(
        !pairs.is_empty()
            && workers > 0
            && max_record_bytes > 0
            && max_record_bytes <= max_source_bytes,
        "positive bounded Eval8 audit batch required",
    )?;
    let shared = logical_artifacts::parse(shared_bytes, budget, control)?;
    shared.root.closed(
        &["run_id", "actions", "policy_bindings", "neural_inputs"],
        &[],
    )?;
    let workers = workers.min(pairs.len());
    let mut rows = BudgetVec::with_capacity(budget, pairs.len())?;
    for _ in pairs {
        rows.push(None::<PairFacts>)?;
    }
    let first_error = Mutex::new(None);
    let verify = |(out, pair): (&mut Option<PairFacts>, &PairInput)| match audit_pair(
        pair,
        &shared.root,
        budget,
        control,
        max_source_bytes,
        max_record_bytes,
    ) {
        Ok(facts) => *out = Some(facts),
        Err(error) => {
            first_error
                .lock()
                .expect("Eval8 failure lock")
                .get_or_insert(error);
            control.cancel();
        }
    };
    let _pool_control = budget.reserve(65536)?;
    let telemetry = Arc::new(Telemetry::default());
    episode_pool::with_pool(workers, budget, &telemetry, |pool| {
        if let Some(pool) = pool {
            pool.install(|| rows.par_iter_mut().zip(pairs.par_iter()).for_each(verify));
        } else {
            for task in rows.iter_mut().zip(pairs) {
                verify(task);
                if control.check().is_err() {
                    break;
                }
            }
        }
        Ok(())
    })?;
    if let Some(error) = first_error.into_inner().map_err(|_| Error::Closed)? {
        return Err(error);
    }
    // Workers have joined; retain fact leases until final serialization.
    let _array = budget.reserve(rows.len() * std::mem::size_of::<Value>())?;
    let value = json::array(rows.iter_mut().map(|row| {
        std::mem::take(
            &mut row
                .as_mut()
                .expect("one verified fact per input pair")
                .value,
        )
    }));
    json::canonical(&value, budget, control)
}

#[pyfunction]
pub(crate) fn audit_eval8_pairs<'py>(
    py: Python<'py>,
    shared: &[u8],
    pairs: &Bound<'_, PyTuple>,
    workers: usize,
    memory_bytes: usize,
    max_source_bytes: usize,
    max_record_bytes: usize,
    deadline: f64,
) -> PyResult<Bound<'py, PyBytes>> {
    let control = Control::new(deadline).map_err(crate::python_error)?;
    let budget = Budget::new(memory_bytes);
    let shared = copy_bytes(shared, &budget).map_err(crate::python_error)?;
    let mut snapshots =
        BudgetVec::with_capacity(&budget, pairs.len()).map_err(crate::python_error)?;
    for item in pairs.iter() {
        control.check().map_err(crate::python_error)?;
        let (context, payload): (Bound<'_, PyBytes>, Bound<'_, PyTuple>) = item.extract()?;
        let context = copy_bytes(context.as_bytes(), &budget).map_err(crate::python_error)?;
        let mut members =
            BudgetVec::with_capacity(&budget, payload.len()).map_err(crate::python_error)?;
        for row in payload.iter() {
            control.check().map_err(crate::python_error)?;
            let (name, value): (&str, Bound<'_, PyBytes>) = row.extract()?;
            logical_artifacts::member_name(name).map_err(crate::python_error)?;
            if value.as_bytes().len() > max_source_bytes {
                return Err(crate::python_error(Error::resource(
                    "bounded Eval8 original member required",
                )));
            }
            members
                .push(Member {
                    name: copy_bytes(name.as_bytes(), &budget).map_err(crate::python_error)?,
                    bytes: copy_bytes(value.as_bytes(), &budget).map_err(crate::python_error)?,
                })
                .map_err(crate::python_error)?;
        }
        crate::budget::sort_unstable_by(&mut members, |a, b| a.name[..].cmp(&b.name[..]), &control)
            .map_err(crate::python_error)?;
        require(
            !members
                .windows(2)
                .any(|pair| pair[0].name[..] == pair[1].name[..]),
            "duplicate Eval8 snapshot member",
        )
        .map_err(crate::python_error)?;
        snapshots
            .push(PairInput { context, members })
            .map_err(crate::python_error)?;
    }
    let bytes = py
        .detach(|| {
            audit_batch(
                &shared,
                &snapshots,
                workers,
                &budget,
                &control,
                max_source_bytes,
                max_record_bytes,
            )
        })
        .map_err(crate::python_error)?;
    let _export = budget.reserve(bytes.len()).map_err(crate::python_error)?;
    Ok(PyBytes::new(py, &bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json as value;

    fn controls() -> (Arc<Budget>, Control) {
        (
            Budget::new(32 << 20),
            Control::new(crate::budget::monotonic() + 15.).unwrap(),
        )
    }

    fn member(name: &str, bytes: &[u8], budget: &Arc<Budget>) -> Member {
        Member {
            name: copy_bytes(name.as_bytes(), budget).unwrap(),
            bytes: copy_bytes(bytes, budget).unwrap(),
        }
    }

    #[test]
    fn snapshot_is_scoped_bounded_and_consumes_each_original_once() {
        let (budget, control) = controls();
        let members = [member("seat0/player-1.jsonl", b"{}\n", &budget)];
        let mut snapshot = Snapshot::new(&members, &budget, &control, 32).unwrap();
        let mut journal = JournalSnapshot {
            snapshot: &mut snapshot,
            episode: Path::new("seat0"),
        };
        for foreign in [
            "../seat0/player-1.jsonl",
            "seat1/player-1.jsonl",
            "seat0/../player-1.jsonl",
        ] {
            assert!(journal.bytes(Path::new(foreign), 32).is_err());
        }
        assert!(matches!(
            journal.bytes(Path::new("seat0/player-1.jsonl"), 2),
            Err(Error::ResourceLimit(_))
        ));
        assert_eq!(
            &*journal
                .bytes(Path::new("seat0/player-1.jsonl"), 32)
                .unwrap(),
            b"{}\n"
        );
        assert!(
            journal
                .bytes(Path::new("seat0/player-1.jsonl"), 32)
                .is_err()
        );
        assert!(journal.parse_json(br#"{"a":1,"a":2}"#).is_err());
    }

    #[test]
    fn original_result_terminal_and_index_are_all_required() {
        let (budget, control) = controls();
        let episode = value!({
            "episode_id": "seat0", "game_id": "game", "end_kind": "natural",
            "failure": null, "first_player": 1, "outcome": "draw", "decisions": 0,
        });
        let slot = value!({"slot_id": "seat0", "game_id": "game", "state": "created"});
        let report = value!({
            "episode": "seat0", "game": "game", "end_kind": "natural", "error": null,
            "outcome": "draw", "decisions": 0, "shared_slot": slot, "inference_released": true,
        });
        let index = value!({"episode_id": "seat0", "group_id": "seat0", "game_id": "game", "record": report});
        for mutation in [
            "none",
            "result",
            "observation",
            "index",
            "slot",
            "inference",
            "first_player_missing",
            "first_player_null",
            "first_player_bool",
            "first_player_string",
            "first_player_float",
            "first_player_out_of_range",
        ] {
            let mut episode = episode.clone();
            let mut result = episode.clone();
            let mut terminal = value!({
                "report": report,
                "terminal_observations": [{"first_player": 1}, {"first_player": 1}],
            });
            let mut index = index.clone();
            match mutation {
                "result" => result["outcome"] = value!({"win": {"winner": 1}}),
                "observation" => terminal["terminal_observations"][0]["first_player"] = value!(2),
                "index" => index["game_id"] = value!("foreign"),
                "slot" => terminal["report"]["shared_slot"]["slot_id"] = value!("foreign"),
                "inference" => terminal["report"]["inference_released"] = value!(false),
                "first_player_missing" => {
                    episode.as_object_mut().unwrap().remove("first_player");
                    result.as_object_mut().unwrap().remove("first_player");
                    terminal["terminal_observations"] = value!([{}, {}]);
                }
                "first_player_null"
                | "first_player_bool"
                | "first_player_string"
                | "first_player_float"
                | "first_player_out_of_range" => {
                    let invalid = match mutation {
                        "first_player_null" => Value::Null,
                        "first_player_bool" => value!(true),
                        "first_player_string" => value!("1"),
                        "first_player_float" => value!(1.0),
                        _ => value!(3),
                    };
                    episode["first_player"] = invalid.clone();
                    result["first_player"] = invalid.clone();
                    terminal["terminal_observations"] =
                        value!([{"first_player": invalid}, {"first_player": invalid}]);
                }
                _ => {}
            }
            let members = [
                member(
                    "seat0/native-terminal.json",
                    &serde_json::to_vec(&terminal).unwrap(),
                    &budget,
                ),
                member(
                    "seat0/result.json",
                    &serde_json::to_vec(&result).unwrap(),
                    &budget,
                ),
            ];
            let mut snapshot = Snapshot::new(&members, &budget, &control, 8192).unwrap();
            assert_eq!(
                check_result_and_terminal(&mut snapshot, &episode, &index, &slot, "seat0", "seat0")
                    .is_ok(),
                mutation == "none",
                "{mutation}"
            );
        }
    }

    #[test]
    fn worker_error_or_cancellation_releases_batch_scratch_without_facts() {
        let (budget, control) = controls();
        let pairs = [
            PairInput {
                context: copy_bytes(b"{}", &budget).unwrap(),
                members: BudgetVec::new(&budget),
            },
            PairInput {
                context: copy_bytes(b"{}", &budget).unwrap(),
                members: BudgetVec::new(&budget),
            },
        ];
        let shared = br#"{"run_id":"eval","actions":{},"policy_bindings":{},"neural_inputs":{}}"#;
        let retained = budget.used();
        let partial = audit_batch(shared, &pairs, 2, &budget, &control, 512, 512);
        assert!(matches!(partial, Err(Error::Contract(_))));
        assert!(control.check().is_err()); // Failed worker cancelled the rest of the batch.
        assert_eq!(budget.used(), retained);
        assert!(audit_batch(shared, &pairs, 1, &budget, &control, 512, 512).is_err());
        assert_eq!(budget.used(), retained);

        let small = Budget::new(512);
        let deadline = Control::new(crate::budget::monotonic() + 15.).unwrap();
        assert!(matches!(
            audit_batch(shared, &pairs, 1, &small, &deadline, 512, 512),
            Err(Error::ResourceLimit(_))
        ));
        assert_eq!(small.used(), 0);
    }
}
