//! Detached Journal generation over the original mailbox lease.

use super::{
    Mailbox, NativeRolloutLease, Record, Reservation, StorageBundle,
    super::{GameSpec, capture::{self, DeferredPending, OwnedAction, OwnedPending}},
};
use crate::player_runtime::{
    history::History, http::ActAck, requests::wait_duration,
    scheduler::Cancellation, search::SealedDecision, training::Trajectory,
};
use ndarray::Array1;
use crate::{
    budget::{Budget, Control, Lease, monotonic},
    episode_pool::STACK_BYTES,
    error::{Error, Result},
    player_runtime::{
        ensure, error,
        game::rollout_journal::{EpisodeWriter, JournalValidation, LearnerEvidence, Member},
    },
    python_error,
    rollout_group_pack::{self, PackInput, VerifiedCandidate},
};
use pyo3::{prelude::*, types::PyBytes};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    mem::size_of,
    sync::{Arc, Condvar, Mutex},
    thread::JoinHandle,
    time::Instant,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Context {
    episode: String,
    headers: Option<[Value; 2]>,
    template_ids: Option<[usize; 2]>,
    run: Option<String>,
    runtime_evidence: Option<Value>,
    trial: String,
    policies: [Value; 2],
    numeric_costs: Value,
    clock: Value,
    learner_viewer: Option<u8>,
    learner_viewers: Option<Vec<u8>>,
    deadline: f64,
    rules: Value,
    classification: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ActorCohort {
    run: String,
    trial: String,
    rules: Value,
    classification: Value,
    runtime_evidence: Value,
    episodes: Vec<ActorEpisode>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ActorEpisode {
    episode: String,
    policies: [Value; 2],
    numeric_costs: Value,
    clock: Value,
    learner_viewer: Option<u8>,
    learner_viewers: Option<Vec<u8>>,
    deadline: f64,
    template_ids: [usize; 2],
}

struct Active {
    writer: EpisodeWriter,
    originals: Vec<Arc<Record>>,
    retained: Reservation,
    control: Control,
}

type GameKey = (String, String, String);

struct ActorBinding {
    runtime_evidence: Arc<Value>,
    deadline: f64,
    active: Active,
}

enum Registration {
    Open,
    Ready,
    ReadyForMoreWaves,
    Claimed,
    Closed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Claim {
    Training,
    Evaluation,
    CurriculumWave,
}

struct ActorRegistration {
    phase: Registration,
    games: HashMap<GameKey, ActorBinding>,
    cohort_deadline: Option<f64>,
    explicit_training_cohort: bool,
}

#[derive(Default)]
struct ActorOwners {
    live: Mutex<usize>,
    retired: Condvar,
}

struct ActorLease(Arc<ActorOwners>);

impl Drop for ActorLease {
    fn drop(&mut self) {
        let mut live = self.0.live.lock().unwrap();
        *live -= 1;
        if *live == 0 {
            self.0.retired.notify_all();
        }
    }
}

pub(in crate::player_runtime) struct ActorJournals {
    evaluation: bool,
    registration: Mutex<ActorRegistration>,
    owners: Arc<ActorOwners>,
    budget: Arc<Budget>,
}

impl ActorJournals {
    fn new(budget: Arc<Budget>, evaluation: bool) -> Arc<Self> {
        Arc::new(Self {
            evaluation,
            registration: Mutex::new(ActorRegistration {
                phase: Registration::Open,
                games: HashMap::new(),
                cohort_deadline: None,
                explicit_training_cohort: false,
            }),
            owners: Arc::new(ActorOwners::default()),
            budget,
        })
    }

    fn bind(&self, key: GameKey, runtime_evidence: Value, deadline: f64, active: Active) -> Result<()> {
        let mut registry = self.registration.lock().unwrap();
        ensure(matches!(registry.phase, Registration::Open) && registry.cohort_deadline.is_none(),
            "actor Journal registration is closed")?;
        let std::collections::hash_map::Entry::Vacant(entry) = registry.games.entry(key) else {
            return Err(error("actor Journal context already bound"));
        };
        entry.insert(ActorBinding { runtime_evidence: Arc::new(runtime_evidence), deadline, active });
        Ok(())
    }

    fn install_cohort(
        &self, games: HashMap<GameKey, ActorBinding>, earliest_deadline: f64,
        explicit_training_cohort: bool,
    ) -> Result<()> {
        let mut registry = self.registration.lock().unwrap();
        ensure(
            matches!(registry.phase, Registration::Open)
                && registry.games.is_empty()
                && !games.is_empty(),
            "actor Journal cohort requires empty open registration",
        )?;
        if monotonic() >= earliest_deadline {
            return Err(Error::Deadline);
        }
        registry.games = games;
        registry.cohort_deadline = Some(earliest_deadline);
        registry.explicit_training_cohort = explicit_training_cohort;
        Ok(())
    }

    fn finish_registration(&self) -> Result<()> {
        let mut registry = self.registration.lock().unwrap();
        ensure(
            matches!(registry.phase, Registration::Open) && !registry.games.is_empty(),
            "actor Journal registration must finalize exactly one nonempty cohort",
        )?;
        if registry.cohort_deadline.is_some_and(|deadline| monotonic() >= deadline) {
            return Err(Error::Deadline);
        }
        registry.phase = Registration::Ready;
        Ok(())
    }

    pub(in crate::player_runtime) fn claim(&self, games: &[GameSpec]) -> Result<Vec<ActorJournal>> {
        self.claim_for_mode(games, Claim::Training)
    }

    pub(in crate::player_runtime) fn claim_evaluation(&self, games: &[GameSpec]) -> Result<Vec<ActorJournal>> {
        self.claim_for_mode(games, Claim::Evaluation)
    }

    pub(in crate::player_runtime) fn claim_curriculum_wave(&self, games: &[GameSpec]) -> Result<Vec<ActorJournal>> {
        self.claim_for_mode(games, Claim::CurriculumWave)
    }

    pub(in crate::player_runtime) fn require_prejoin_mode(&self) -> Result<()> {
        let registry = self.registration.lock().unwrap();
        ensure(
            matches!(registry.phase, Registration::Open | Registration::Ready),
            "prejoin requires an unclaimed actor Journal registration",
        )
    }

    fn claim_for_mode(&self, games: &[GameSpec], mode: Claim) -> Result<Vec<ActorJournal>> {
        ensure(self.evaluation == (mode == Claim::Evaluation), "actor Journal claim mode differs from writer")?;
        let mut registry = self.registration.lock().unwrap();
        if mode == Claim::CurriculumWave {
            ensure(
                matches!(registry.phase, Registration::Ready | Registration::ReadyForMoreWaves)
                    && registry.explicit_training_cohort && !games.is_empty()
                    && games.len() <= registry.games.len()
                    && games.iter().all(|game| game.learner_viewers.is_some()),
                "curriculum wave requires an original ready training actor Journal cohort",
            )?;
        } else {
            ensure(
                matches!(registry.phase, Registration::Ready) && registry.games.len() == games.len(),
                "actor Journal claim requires the exact finalized cohort",
            )?;
        }
        let mut live = self.owners.live.lock().unwrap();
        if mode == Claim::CurriculumWave {
            ensure(*live == 0, "previous curriculum actor Journal owners have not retired")?;
        }
        let mut keys = std::collections::HashSet::with_capacity(games.len());
        let mut ordered = Vec::with_capacity(games.len());
        for game in games {
            let key = (game.run.clone(), game.trial.clone(), game.episode.clone());
            let bound = registry.games.get(&key)
                .ok_or_else(|| error("game lacks the original bound actor Journal"))?;
            ensure(
                keys.insert(key.clone())
                    && bound.runtime_evidence.as_ref() == &game.runtime_evidence
                    && bound.deadline == game.deadline,
                "actor Journal claim differs from the registered game binding",
            )?;
            if mode != Claim::Training {
                bound.active.writer.check_actor_context(game)?;
            }
            ordered.push(key);
        }
        *live += ordered.len();
        registry.phase = if ordered.len() == registry.games.len() {
            Registration::Claimed
        } else {
            Registration::ReadyForMoreWaves
        };
        Ok(ordered.into_iter().map(|key| {
            let bound = registry.games.remove(&key).expect("validated unique game binding");
            ActorJournal {
                active: bound.active,
                key,
                deadline: bound.deadline,
                budget: self.budget.clone(),
                live: LiveTurns::default(),
                _owner: ActorLease(self.owners.clone()),
            }
        }).collect())
    }

    fn close_registration(&self) {
        let mut registry = self.registration.lock().unwrap();
        registry.phase = Registration::Closed;
        registry.games.clear();
    }

    fn wait_retired(&self, deadline: f64) -> Result<()> {
        let mut live = self.owners.live.lock().unwrap();
        while *live != 0 {
            if monotonic() >= deadline {
                return Err(Error::Deadline);
            }
            live = self.owners.retired.wait_timeout(live, wait_duration(deadline)?).unwrap().0;
        }
        Ok(())
    }

    fn verify_retired(&self) -> Result<()> {
        let registry = self.registration.lock().unwrap();
        ensure(
            registry.games.is_empty() && *self.owners.live.lock().unwrap() == 0,
            "unfinished actor Journal ownership",
        )
    }
}

pub(in crate::player_runtime) struct ActorJournal {
    active: Active,
    key: GameKey,
    deadline: f64,
    budget: Arc<Budget>,
    live: LiveTurns,
    // Drop the writer, retained originals and reservations before confirming retirement.
    _owner: ActorLease,
}

pub(in crate::player_runtime::game) struct SealedActorJournal {
    active: Active,
    key: GameKey,
    _owner: ActorLease,
}

struct VerifiedActorTerminal {
    journal: SealedActorJournal,
    record: Arc<Record>,
}

impl VerifiedActorTerminal {
    fn take(record: Arc<Record>, journals: &ActorJournals) -> Result<Self> {
        ensure(record.kind == "terminal" && record.actor_terminal, "actor Journal terminal required")?;
        let journal = record.take_terminal_journal()
            .ok_or_else(|| error("terminal lacks the original actor Journal"))?;
        ensure(
            Arc::ptr_eq(&journal._owner.0, &journals.owners) && journal.key.2 == record.episode,
            "foreign actor Journal terminal",
        )?;
        // Only the native mailbox producer can attach this sealed Journal,
        // after hashing this immutable record within the same publication.
        Ok(Self { journal, record })
    }
}

enum TerminalInput {
    Stock(Active, Arc<Record>),
    Actor(VerifiedActorTerminal),
}

#[derive(Default)]
struct LiveTurns {
    turns: Vec<Box<AdmittedTurn>>,
    index_reservation: Option<Reservation>,
    game: Option<String>,
    next_revision: Option<u64>,
    lifecycle_ack: bool,
    counts: [usize; 2],
    last_by_seat: [Option<usize>; 2],
}

struct AdmittedTurn {
    id: u64,
    viewer: u8,
    input: DeferredPending,
    acknowledgement: Option<AdmittedAck>,
    _reservation: Reservation,
}

struct AdmittedAck {
    id: u64,
    value: ActAck,
    _reservation: Reservation,
}

impl ActorJournal {
    fn check_action(&self, mailbox: &Mailbox, cancel: &Cancellation) -> Result<()> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        self.active.control.check()?;
        mailbox.require_open()
    }

    pub(in crate::player_runtime) fn check_context(&self, spec: &GameSpec) -> Result<()> {
        self.active.writer.check_actor_context(spec)
    }

    pub(in crate::player_runtime::game) fn accept_action(
        &mut self,
        mailbox: &Mailbox,
        cancel: &Cancellation,
        spec: &GameSpec,
        game: &str,
        viewer: u8,
        capture: DeferredPending,
    ) -> Result<()> {
        self.check_action(mailbox, cancel)?;
        let result = self.admit_action(mailbox, spec, game, viewer, capture);
        Self::close_on_error(mailbox, cancel, result)?;
        self.check_action(mailbox, cancel)
    }

    fn admit_action(
        &mut self, mailbox: &Mailbox, spec: &GameSpec, game: &str, viewer: u8,
        capture: DeferredPending,
    ) -> Result<()> {
        let seat = usize::from(viewer - 1);
        let policy = &spec.policies[seat];
        let count = self.live.counts[seat];
        let frame = capture.frame();
        let revision = frame["revision"].as_u64().expect("owned frame revision");
        ensure(
            !game.is_empty()
                && self.live.game.as_deref().is_none_or(|previous| previous == game)
                && self.live.turns.last().is_none_or(|turn| turn.acknowledgement.is_some())
                && !self.live.lifecycle_ack
                && self.live.next_revision.is_none_or(|expected| expected == revision)
                && frame["actor"] == viewer
                && frame["episode"] == self.key.2
                && capture.command()["expected_revision"] == revision,
            "original pending chronology or context differs",
        )?;
        if let Some(previous) = self.live.last_by_seat[seat] {
            ensure(capture.follows_rng(&self.live.turns[previous].input),
                "rollout participant RNG continuity differs")?;
        }
        match capture.scores() {
            Some(scores) => {
                let identity = &scores.identity;
                ensure(policy.kind == "mlp"
                    && identity.run == self.key.0 && identity.trial == self.key.1
                    && identity.game == game && identity.player == viewer
                    && identity.epoch == policy.epoch && identity.request == count as u64
                    && identity.revision == revision && identity.deadline == self.deadline
                    && Some(&identity.checkpoint) == policy.checkpoint.as_ref()
                    && scores.sample == capture.selected()
                    && scores.logprob.is_finite() && scores.value.is_finite(),
                    "rollout learned policy score identity differs",
                )?;
            }
            None => ensure(policy.kind != "mlp", "rollout learned scores absent")?,
        }
        let bytes = capture.retained_bytes()?;
        self.push_turn(mailbox, game, viewer, capture, bytes)
    }

    fn push_turn(
        &mut self, mailbox: &Mailbox, game: &str, viewer: u8, input: DeferredPending, bytes: usize,
    ) -> Result<()> {
        let reservation = mailbox.account.reserve_until(
            size_of::<AdmittedTurn>() + bytes, true, Some(self.deadline),
        )?;
        let turns = &mut self.live.turns;
        if turns.len() == turns.capacity() {
            let capacity = turns.capacity().max(2) * 2;
            let mut replacement = mailbox.account.reserve_until(
                capacity * size_of::<Box<AdmittedTurn>>(), true, Some(self.deadline),
            )?;
            let mut grown = Vec::new();
            grown.try_reserve_exact(capacity)
                .map_err(|_| Error::resource("actor Journal decision index allocation failed"))?;
            if grown.capacity() != capacity {
                replacement.resize_until(grown.capacity() * size_of::<Box<AdmittedTurn>>(), self.deadline)?;
            }
            grown.append(turns);
            *turns = grown;
            self.live.index_reservation = Some(replacement);
        }
        self.active.control.check()?;
        mailbox.require_open()?;
        if self.live.game.is_none() {
            self.live.game = Some(game.to_owned());
        }
        turns.push(Box::new(AdmittedTurn {
            id: mailbox.next_id(),
            viewer, input, acknowledgement: None, _reservation: reservation,
        }));
        self.live.last_by_seat[usize::from(viewer - 1)] = Some(turns.len() - 1);
        Ok(())
    }

    pub(in crate::player_runtime::game) fn pending(&self) -> &DeferredPending {
        let turn = self.live.turns.last().expect("accepted pending");
        &turn.input
    }

    pub(in crate::player_runtime::game) fn accept_ack(
        &mut self, mailbox: &Mailbox, cancel: &Cancellation, capture: ActAck,
    ) -> Result<()> {
        // This Act response has already been consumed by the actor. Retain
        // its ACK even if an inference-only cancellation just arrived.
        self.active.control.check()?;
        mailbox.require_open()?;
        let result = self.admit_ack(mailbox, capture);
        Self::close_on_error(mailbox, cancel, result)?;
        self.check_action(mailbox, cancel)
    }

    fn close_on_error(mailbox: &Mailbox, cancel: &Cancellation, result: Result<()>) -> Result<()> {
        result.inspect_err(|failure| {
            cancel.cancel();
            mailbox.close(failure.clone());
        })
    }

    fn admit_ack(&mut self, mailbox: &Mailbox, capture: ActAck) -> Result<()> {
        let value = capture.value();
        let reservation = mailbox.account.reserve_until(
            capture::json_recording_bytes(capture.retained_bytes())?, true, Some(self.deadline),
        )?;
        let turn = self.live.turns.last_mut()
            .ok_or_else(|| error("rollout ACK lacks pending original"))?;
        let command = turn.input.command();
        ensure(turn.acknowledgement.is_none()
            && value["command_id"] == command["command_id"]
            && value["previous_revision"] == command["expected_revision"],
            "rollout ACK command differs",
        )?;
        self.active.control.check()?;
        mailbox.require_open()?;
        self.live.next_revision = value["state_revision"].as_u64();
        self.live.lifecycle_ack = value["status"] != "active";
        self.live.counts[usize::from(turn.viewer - 1)] += 1;
        turn.acknowledgement = Some(AdmittedAck {
            id: mailbox.next_id(), value: capture, _reservation: reservation,
        });
        Ok(())
    }

    pub(in crate::player_runtime::game) fn seal_turns(
        mut self, mailbox: &Mailbox, deadline: f64, spec: &GameSpec,
        histories: Option<[&History; 2]>,
        mut trajectories: Option<&mut [Option<Trajectory>; 2]>,
    ) -> Result<SealedActorJournal> {
        let control = self.active.control.at_deadline(deadline)?;
        control.check()?;
        mailbox.require_open()?;
        self.active.control = control.clone();
        let Some(game) = self.live.game.take() else {
            return Ok(SealedActorJournal { active: self.active, key: self.key, _owner: self._owner });
        };
        let [first, second] = histories.expect("deferred turns require their original histories");
        let mut histories = [
            first.terminal_sealer(&self.budget, &control)?,
            second.terminal_sealer(&self.budget, &control)?,
        ];
        self.active.writer.open_actor(
            &game, [histories[0].prefix(), histories[1].prefix()], &self.budget, &control,
        )?;
        let mut previous: [Option<SealedDecision>; 2] = [None, None];
        for turn in std::mem::take(&mut self.live.turns) {
            control.check()?;
            let AdmittedTurn { id, viewer, input, acknowledgement, _reservation } = *turn;
            let seat = usize::from(viewer - 1);
            let trajectory = trajectories.as_deref_mut().and_then(|seats| seats[seat].as_mut());
            let event_bytes = input.event_bytes();
            let (mut pending, decision, encoded_events) = input.seal(
                &mut histories[seat], previous[seat].as_ref(),
                (&self.key.0, &self.key.1, &self.key.2, &game, viewer, &spec.policies[seat]),
                &self.budget, &control,
                trajectory.is_some(),
            )?;
            self.active.writer.retain_actor_encoded_events(seat, encoded_events);
            let prefix = histories[seat].prefix();
            if let (Some(trajectory), Some(ack)) =
                (trajectory, acknowledgement.as_ref())
                && ack.value.value()["status"] != "aborted"
            {
                trajectory.bind_row(
                    pending.scores.as_ref().expect("learner score").identity.request,
                    &decision,
                )?;
            }
            previous[seat] = Some(decision);
            self.encode_pending(mailbox, deadline, &control, id, &mut pending, prefix, event_bytes)?;
            self.active.retained.resize_until(self.active.writer.actor_retained_bytes(), deadline)?;
            let command = std::mem::take(&mut pending.command);
            drop(pending);
            drop(_reservation);
            if let Some(ack) = acknowledgement {
                let record = capture::Ack {
                    schema: "rust-player-ack-v1", game: &game, episode: &self.key.2,
                    actor: viewer, command: &command, acknowledgement: ack.value.value(),
                };
                let (raw, reservation) = mailbox.encode_capture(&record, deadline)?;
                self.active.writer.write_actor_ack(&record, &control)?;
                let record = Self::original(ack.id, "ack", &self.key.2, &game, raw, reservation);
                self.active.originals.push(record);
                self.active.retained.resize_until(self.active.writer.actor_retained_bytes(), deadline)?;
            }
        }
        self.live.index_reservation.take();
        control.check()?;
        Ok(SealedActorJournal { active: self.active, key: self.key, _owner: self._owner })
    }

    fn encode_pending(
        &mut self, mailbox: &Mailbox, deadline: f64, control: &Control,
        id: u64, pending: &mut OwnedPending, prefix: [u8; 32], event_bytes: usize,
    ) -> Result<()> {
        let (raw, reservation) = mailbox.encode_capture(pending, deadline)?;
        self.active.writer.write_actor_pending(pending, prefix, event_bytes, &self.budget, control)?;
        self.active.originals.push(Self::original(id, "pending", &pending.episode, &pending.game, raw, reservation));
        Ok(())
    }

    fn original(
        id: u64, kind: &str, episode: &str, game: &str, raw: Vec<u8>, reservation: Reservation,
    ) -> Arc<Record> {
        // The native terminal consumer receives the same sealed stream as the
        // stock mailbox writer. The original globally ordered IDs were assigned live.
        let transport_sha256 = format!("{:x}", Sha256::digest(&raw));
        Arc::new(Record {
            id,
            kind: kind.into(),
            episode: episode.into(),
            game: game.into(),
            array: Array1::from_vec(raw),
            transport_sha256,
            release_key: None,
            training: None,
            http_diagnostics: None,
            action_capture: Mutex::new(None),
            actor_terminal: false,
            terminal_journal: Mutex::new(None),
            _reservation: reservation,
        })
    }
}

#[derive(Serialize)]
struct Receipt {
    id: u64,
    kind: String,
    episode: String,
    game: String,
    transport_sha256: String,
    bytes: usize,
}

#[pyclass(frozen)]
pub(crate) struct RolloutTerminal {
    record: Arc<Record>,
    receipts: Vec<Receipt>,
    // The old writer held these to pair commit. This capability has the same lifetime.
    _originals: Vec<Arc<Record>>,
    output: Mutex<Option<Output>>,
    report: Value,
    proof: Mutex<Option<Vec<EvidenceOutput>>>,
}

struct Output {
    members: Vec<Member>,
    _retained: Reservation,
}

impl Output {
    fn take_candidates(&mut self) -> Result<Vec<(String, RolloutCandidateMember)>> {
        self.members
            .extract_if(.., |member| matches!(member, Member::Candidate(_)))
            .map(|member| {
                let Member::Candidate(candidate) = member else {
                    unreachable!("filtered candidate members")
                };
                let retained = self._retained.split(candidate.capacity_bytes())?;
                Ok((
                    candidate.name().to_owned(),
                    RolloutCandidateMember { candidate, retained },
                ))
            })
            .collect()
    }
}

#[pyclass(frozen, name = "_RolloutCandidateMember", module = "gf_native")]
pub(crate) struct RolloutCandidateMember {
    candidate: VerifiedCandidate,
    retained: Reservation,
}

struct EvidenceOutput {
    evidence: LearnerEvidence,
    _retained: Reservation,
}

type EvidencePayload<'py> = (
    Bound<'py, PyBytes>,
    Vec<Bound<'py, PyBytes>>,
    Vec<Bound<'py, PyBytes>>,
);

#[pymethods]
impl RolloutTerminal {
    fn bundle(&self) -> StorageBundle {
        StorageBundle {
            record: self.record.clone(),
        }
    }

    fn same_original(&self, bundle: &StorageBundle) -> bool {
        Arc::ptr_eq(&self.record, &bundle.record)
    }

    fn prior_receipts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py
            .detach(|| serde_json::to_vec(&self.receipts))
            .map_err(|e| python_error(error(e.to_string())))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn members(&self) -> PyResult<Vec<(String, usize)>> {
        let output = self.output.lock().unwrap();
        let output = output.as_ref().ok_or_else(|| python_error(Error::Closed))?;
        Ok(output
            .members
            .iter()
            .map(|member| match member {
                Member::Bytes(name, data) => (name.clone(), data.len()),
                Member::Candidate(candidate) => (
                    candidate
                        .name()
                        .rsplit('/')
                        .next()
                        .expect("candidate name")
                        .to_owned(),
                    candidate.data().len(),
                ),
            })
            .collect())
    }

    fn copy_member<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyBytes>> {
        let output = self.output.lock().unwrap();
        let member = output
            .as_ref()
            .and_then(|o| o.members.get(index))
            .ok_or_else(|| python_error(error("unknown completed member")))?;
        let bytes = match member {
            Member::Bytes(_, bytes) => &**bytes,
            Member::Candidate(candidate) => candidate.data(),
        };
        Ok(PyBytes::new(py, bytes))
    }

    fn take_candidates(&self) -> PyResult<Vec<(String, RolloutCandidateMember)>> {
        let mut output = self.output.lock().unwrap();
        let output = output.as_mut().ok_or_else(|| python_error(Error::Closed))?;
        output.take_candidates().map_err(python_error)
    }

    fn has_evidence(&self) -> bool {
        self.proof.lock().unwrap().is_some()
    }

    fn report_json<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py
            .detach(|| serde_json::to_vec(&self.report))
            .map_err(|e| python_error(error(e.to_string())))?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (index=0))]
    fn evidence_bytes(&self, index: usize) -> PyResult<usize> {
        let owner = self.proof.lock().unwrap();
        let proof = &owner
            .as_ref()
            .and_then(|proof| proof.get(index))
            .ok_or_else(|| python_error(Error::Closed))?
            .evidence;
        Ok(proof.events.iter().map(|v| v.len()).sum::<usize>()
            + proof.rows.iter().map(|v| v.payload.len()).sum::<usize>())
    }

    #[pyo3(signature = (index=0))]
    fn copy_evidence<'py>(&self, py: Python<'py>, index: usize) -> PyResult<EvidencePayload<'py>> {
        let meta = py
            .detach(|| -> Result<Vec<u8>> {
                let owner = self.proof.lock().unwrap();
                let proof = &owner.as_ref().and_then(|proof| proof.get(index)).ok_or(Error::Closed)?.evidence;
                let rows = proof
                    .rows
                    .iter()
                    .map(|row| (&row.correspondence, row.candidates))
                    .collect::<Vec<_>>();
                serde_json::to_vec(
                    &serde_json::json!({"facts":proof.facts,"boundary":proof.boundary,
                "outcome":proof.outcome,"rows":rows,"report":self.report}),
                )
                .map_err(|e| error(e.to_string()))
            })
            .map_err(python_error)?;
        let owner = self.proof.lock().unwrap();
        let proof = &owner
            .as_ref()
            .and_then(|proof| proof.get(index))
            .ok_or_else(|| python_error(Error::Closed))?
            .evidence;
        Ok((
            PyBytes::new(py, &meta),
            proof
                .events
                .iter()
                .map(|bytes| PyBytes::new(py, bytes))
                .collect(),
            proof
                .rows
                .iter()
                .map(|row| PyBytes::new(py, &row.payload))
                .collect(),
        ))
    }

    fn release_evidence(&self) {
        self.proof.lock().unwrap().take();
    }

    // Transferred candidates have their own lease. Other members are copied
    // only after the sink has admitted the new allocation.
    fn release_members(&self) {
        self.output.lock().unwrap().take();
    }
}

#[derive(Default, Serialize)]
struct Stage {
    count: u64,
    wall_seconds: f64,
}
impl Stage {
    fn observe(&mut self, start: Instant) {
        self.count += 1;
        self.wall_seconds += start.elapsed().as_secs_f64();
    }
}

#[derive(Default, Serialize)]
struct Stages {
    journal_workers: usize,
    mailbox: Stage,
    pending: Stage,
    ack: Stage,
    terminal: Stage,
    parallel_batches: Stage,
    parallel_items: usize,
}

struct WriterThreads {
    pool: Option<rayon::ThreadPool>,
    handles: Vec<JoinHandle<()>>,
    _stacks: Lease,
}

impl WriterThreads {
    fn start(workers: usize, budget: &Arc<Budget>) -> Result<Self> {
        let stacks = workers
            .checked_mul(STACK_BYTES)
            .ok_or_else(|| Error::resource("rollout writer stack size overflow"))?;
        let mut owner = Self {
            pool: None,
            handles: Vec::new(),
            _stacks: budget.reserve(stacks)?,
        };
        owner.pool = Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .thread_name(|i| format!("gf-rollout-writer-{i}"))
                .spawn_handler(|thread| {
                    let mut builder = std::thread::Builder::new().stack_size(STACK_BYTES);
                    if let Some(name) = thread.name() {
                        builder = builder.name(name.to_owned());
                    }
                    owner.handles.push(builder.spawn(move || thread.run())?);
                    Ok(())
                })
                .build()
                .map_err(|e| {
                    Error::resource(format!("native Journal pool construction failed: {e}"))
                })?,
        );
        Ok(owner)
    }

    fn join(&mut self) -> Result<()> {
        // Drop the last owning Rayon pool first, which signals idle workers.
        self.pool.take();
        let mut failed = false;
        for handle in self.handles.drain(..) {
            failed |= handle.join().is_err();
        }
        ensure(!failed, "native Journal worker panicked")
    }
}

impl Drop for WriterThreads {
    fn drop(&mut self) {
        let _ = self.join();
    }
}

#[derive(Default)]
struct Contexts {
    active: HashMap<String, Active>,
    validation: Option<Arc<JournalValidation>>,
    lease: Option<NativeRolloutLease>,
}

impl Contexts {
    fn require_lease(&self) -> Result<()> {
        self.lease.as_ref().map(|_| ()).ok_or(Error::Closed)
    }
}

#[pyclass(frozen)]
pub(crate) struct RolloutWriter {
    mailbox: Arc<Mailbox>,
    templates: Mutex<Vec<Value>>,
    budget: Arc<Budget>,
    stages: Mutex<Stages>,
    workers: Mutex<Option<WriterThreads>>,
    actor_journals: Option<Arc<ActorJournals>>,
    // In the implicit drop path, the workers join before the mailbox lease drops.
    contexts: Mutex<Contexts>,
}

impl RolloutWriter {
    #[cfg(test)]
    pub(crate) fn new(mailbox: Arc<Mailbox>, bytes: usize, workers: usize) -> Result<Self> {
        Self::with_actor_journals(mailbox, bytes, workers, false)
    }

    pub(crate) fn with_actor_journals(
        mailbox: Arc<Mailbox>, bytes: usize, workers: usize, enabled: bool,
    ) -> Result<Self> {
        Self::with_mode(mailbox, bytes, workers, enabled, false)
    }

    pub(crate) fn with_journal_only_actors(
        mailbox: Arc<Mailbox>, bytes: usize, workers: usize,
    ) -> Result<Self> {
        Self::with_mode(mailbox, bytes, workers, true, true)
    }

    fn with_mode(
        mailbox: Arc<Mailbox>, bytes: usize, workers: usize, enabled: bool, evaluation: bool,
    ) -> Result<Self> {
        ensure(
            bytes != 0 && workers != 0,
            "actual rollout workspace and workers required",
        )?;
        let budget = Budget::new(bytes);
        let threads = if workers == 1 || enabled {
            None
        } else {
            Some(WriterThreads::start(workers, &budget)?)
        };
        let actor_journals = enabled.then(|| ActorJournals::new(budget.clone(), evaluation));
        let lease = mailbox.claim_rollout(actor_journals.as_ref())?;
        Ok(Self {
            mailbox,
            templates: Mutex::new(Vec::new()),
            budget,
            stages: Mutex::new(Stages {
                journal_workers: if enabled { 1 } else { workers },
                ..Stages::default()
            }),
            workers: Mutex::new(threads),
            actor_journals,
            contexts: Mutex::new(Contexts {
                lease: Some(lease),
                ..Contexts::default()
            }),
        })
    }

    fn join_workers(&self) -> Result<()> {
        if let Some(mut owner) = self.workers.lock().unwrap().take() {
            owner.join()?;
        }
        Ok(())
    }

    fn bind_actor_cohort_inner(&self, cohort: ActorCohort) -> Result<()> {
        let journals = self.actor_journals.as_ref()
            .ok_or_else(|| error("cohort binding requires the actor-owned writer"))?;
        let ActorCohort { run, trial, rules, classification, runtime_evidence, episodes } = cohort;
        ensure(
            !run.is_empty() && !trial.is_empty() && !episodes.is_empty(),
            "nonempty actor Journal cohort required",
        )?;
        let mut contexts = self.contexts.lock().unwrap();
        contexts.require_lease()?;
        let templates = self.templates.lock().unwrap();
        ensure(
            templates.iter().all(|header| {
                header["runtime_evidence"] == runtime_evidence
                    && header["action_contract"] == runtime_evidence["action_contract"]
            }),
            "actor Journal cohort template receipt differs",
        )?;
        let mut validation = contexts.validation.clone();
        let rules = Arc::new(rules);
        let classification = Arc::new(classification);
        let runtime_evidence = Arc::new(runtime_evidence);
        let mut staged = HashMap::with_capacity(episodes.len());
        let mut earliest_deadline = f64::MAX;
        let mut explicit_training_cohort = !journals.evaluation;
        for episode in episodes {
            ensure(!episode.episode.is_empty(), "actor Journal episode identity required")?;
            let seats = super::super::learning_seats(episode.learner_viewer, episode.learner_viewers.as_deref())?;
            explicit_training_cohort &= episode.learner_viewers.is_some();
            ensure(
                seats.contains(&true) != journals.evaluation,
                "actor Journal cohort learner seat differs from its writer mode",
            )?;
            let key = (run.clone(), trial.clone(), episode.episode.clone());
            let std::collections::hash_map::Entry::Vacant(entry) = staged.entry(key) else {
                return Err(error("duplicate actor Journal cohort episode"));
            };
            let control = Control::new(episode.deadline)?;
            control.check()?;
            earliest_deadline = earliest_deadline.min(episode.deadline);
            let instantiate = |i: usize| -> Result<Value> {
                let mut header = templates.get(episode.template_ids[i])
                    .ok_or_else(|| error("unknown actor Journal header template"))?.clone();
                let seed = episode.policies[i]["seed"].as_u64()
                    .ok_or_else(|| error("planned rollout seed required"))?;
                header["run_id"] = serde_json::json!(run);
                header["episode_id"] = serde_json::json!(episode.episode);
                header["bank_episode"] = serde_json::json!(episode.episode);
                header["viewer"] = serde_json::json!(i + 1);
                header["sampling_seed"] = serde_json::json!(seed);
                Ok(header)
            };
            let headers = [instantiate(0)?, instantiate(1)?];
            let validator = match &validation {
                Some(shared) => shared.clone(),
                None => {
                    let shared = Arc::new(JournalValidation::new(&self.budget, &control)?);
                    validation = Some(shared.clone());
                    shared
                }
            };
            let writer = EpisodeWriter::with_shared_declarations(
                validator, headers, trial.clone(), episode.policies, episode.numeric_costs,
                episode.clock, seats, episode.deadline, rules.clone(),
                classification.clone(), true,
            )?;
            let retained = self.mailbox.account.reserve(0, true)?;
            control.check()?;
            let active = Active { writer, originals: vec![], retained, control };
            entry.insert(ActorBinding {
                runtime_evidence: runtime_evidence.clone(), deadline: episode.deadline, active,
            });
        }
        self.mailbox.with_open_actor_journals(journals, || {
            journals.install_cohort(staged, earliest_deadline, explicit_training_cohort)
        })?;
        contexts.validation = validation;
        Ok(())
    }

    fn finish_registration(&self) -> Result<()> {
        if let Some(journals) = &self.actor_journals {
            self.mailbox.with_open_actor_journals(journals, || journals.finish_registration())?;
        }
        self.templates.lock().unwrap().clear();
        Ok(())
    }

    fn abort_actor_journals(&self, deadline: f64) -> Result<()> {
        if let Some(journals) = &self.actor_journals {
            // Never take the reader-held context lock to close a waiting dequeue.
            self.mailbox.close_actor_journals(journals);
            journals.close_registration();
            journals.wait_retired(deadline)?;
        }
        Ok(())
    }

    fn retire(&self, failed: bool) -> Result<()> {
        let mut contexts = self.contexts.lock().unwrap();
        if failed {
            contexts.active.clear();
        } else {
            ensure(
                contexts.active.is_empty(),
                "unfinished original Journal contexts",
            )?;
        }
        if let Some(journals) = &self.actor_journals {
            journals.verify_retired()?;
        }
        contexts.validation.take();
        self.templates.lock().unwrap().clear();
        self.join_workers()?;
        drop(contexts.lease.take());
        Ok(())
    }

    fn prepare(&self, active: &mut Active, record: &Arc<Record>) -> Result<()> {
        let raw = record.array.as_slice().expect("own contiguous original");
        ensure(
            format!("{:x}", Sha256::digest(raw)) == record.transport_sha256,
            "rollout original transport SHA differs",
        )?;
        self.consume_original(active, record, raw)
    }

    fn consume_original(&self, active: &mut Active, record: &Record, raw: &[u8]) -> Result<()> {
        if let Some(owned) = record.take_action_capture().and_then(|weak| weak.upgrade()) {
            active.writer.consume_owned(
                &record.kind,
                raw,
                &owned,
                &self.budget,
                &active.control,
            )?;
        } else {
            active
                .writer
                .consume(&record.kind, raw, &self.budget, &active.control)?;
        }
        ensure(
            active.writer.game_id() == (!record.game.is_empty()).then_some(record.game.as_str()),
            "rollout original record game differs from body",
        )?;
        active.retained.resize(active.writer.retained_bytes())
    }

    fn receipt(record: &Record) -> Receipt {
        Receipt {
            id: record.id,
            kind: record.kind.clone(),
            episode: record.episode.clone(),
            game: record.game.clone(),
            transport_sha256: record.transport_sha256.clone(),
            bytes: record.array.len(),
        }
    }

    fn prepare_parallel(
        &self,
        pool: &rayon::ThreadPool,
        records: Vec<Arc<Record>>,
        contexts: &mut HashMap<String, Active>,
        stages: &mut Stages,
        receipts: &mut Vec<Receipt>,
    ) -> Result<()> {
        for (i, record) in records.iter().enumerate() {
            ensure(
                contexts.contains_key(&record.episode)
                    && records[..i].iter().all(|r| r.episode != record.episode),
                "parallel rollout requires distinct original bound episodes",
            )?;
        }
        let began = Instant::now();
        let jobs: Vec<_> = records
            .iter()
            .map(|r| (r.clone(), contexts.remove(&r.episode).unwrap()))
            .collect();
        let prepared: Vec<_> = pool.install(|| {
            jobs.into_par_iter()
                .map(|(record, mut active)| {
                    let start = Instant::now();
                    let result = self.prepare(&mut active, &record);
                    (record, active, result, start.elapsed().as_secs_f64())
                })
                .collect()
        });
        let mut failure = None;
        for (record, mut active, result, seconds) in prepared {
            let stage = if record.kind == "pending" {
                &mut stages.pending
            } else {
                &mut stages.ack
            };
            stage.count += 1;
            stage.wall_seconds += seconds;
            if let Err(e) = result {
                failure.get_or_insert(e);
            }
            // Every result has joined and restored its original owner before cancellation.
            active.originals.push(record.clone());
            contexts.insert(record.episode.clone(), active);
        }
        stages.parallel_batches.observe(began);
        stages.parallel_items += records.len();
        if let Some(error) = failure {
            return Err(error);
        }
        self.mailbox.ack_prepared(&records)?;
        receipts.extend(records.iter().map(|r| Self::receipt(r)));
        Ok(())
    }

    fn receive(&self, deadline: f64) -> Result<RolloutTerminal> {
        // This private consumer starts only after the entire cohort has bound
        // its context. A retired handle cannot close a successor's mailbox.
        let mut contexts = self.contexts.lock().unwrap();
        contexts.require_lease()?;
        self.receive_active(deadline, &mut contexts.active)
            .inspect_err(|failure| self.mailbox.close(failure.clone()))
    }

    fn receive_active(
        &self,
        deadline: f64,
        contexts: &mut HashMap<String, Active>,
    ) -> Result<RolloutTerminal> {
        let mut stages = self.stages.lock().unwrap();
        let workers = self.workers.lock().unwrap();
        let pool = workers.as_ref().and_then(|owner| owner.pool.as_ref());
        let mut receipts = vec![];
        loop {
            let wait = Instant::now();
            let mut record = self.mailbox.next(deadline)?;
            stages.mailbox.observe(wait);
            if record.kind != "terminal" {
                ensure(self.actor_journals.is_none(), "actor Journal mailbox requires terminal-only transport")?;
                ensure(
                    matches!(record.kind.as_str(), "pending" | "ack"),
                    "rollout record kind",
                )?;
                if let Some(pool) = pool {
                    let mut ready = Vec::with_capacity(pool.current_num_threads());
                    ready.push(record);
                    for _ in 1..pool.current_num_threads() {
                        let Some(next) = self.mailbox.next_before_terminal(deadline)? else {
                            break;
                        };
                        stages.mailbox.count += 1;
                        ready.push(next);
                    }
                    if ready.len() > 1 {
                        self.prepare_parallel(pool, ready, contexts, &mut stages, &mut receipts)?;
                        continue;
                    }
                    record = ready.pop().expect("one original");
                }
                let active = contexts
                    .get_mut(&record.episode)
                    .ok_or_else(|| error("rollout original lacks bound episode"))?;
                let began = Instant::now();
                self.prepare(active, &record)?;
                let stage = if record.kind == "pending" {
                    &mut stages.pending
                } else {
                    &mut stages.ack
                };
                stage.observe(began);
                self.mailbox.ack(&record, None)?;
                receipts.push(Self::receipt(&record));
                active.originals.push(record);
                continue;
            }

            if let Some(journals) = &self.actor_journals {
                let terminal = VerifiedActorTerminal::take(record, journals)?;
                receipts.extend(terminal.journal.active.originals.iter().map(|record| Self::receipt(record)));
                return self.complete_terminal(TerminalInput::Actor(terminal), receipts, &mut stages);
            }
            ensure(!record.actor_terminal, "stock rollout cannot consume an actor Journal terminal")?;
            let active = contexts.remove(&record.episode)
                .ok_or_else(|| error("rollout terminal lacks bound episode"))?;
            return self.complete_terminal(TerminalInput::Stock(active, record), receipts, &mut stages);
        }
    }

    fn complete_terminal(
        &self,
        input: TerminalInput,
        receipts: Vec<Receipt>,
        stages: &mut Stages,
    ) -> Result<RolloutTerminal> {
        let began = Instant::now();
        match input {
            TerminalInput::Stock(mut active, record) => {
                self.prepare(&mut active, &record)?;
                self.finish_terminal(active, record, receipts, stages, began)
            }
            TerminalInput::Actor(VerifiedActorTerminal { mut journal, record }) => {
                let raw = record.array.as_slice().expect("own contiguous original");
                self.consume_original(&mut journal.active, &record, raw)?;
                self.finish_terminal(journal.active, record, receipts, stages, began)
            }
        }
    }

    fn finish_terminal(
        &self,
        mut active: Active,
        record: Arc<Record>,
        receipts: Vec<Receipt>,
        stages: &mut Stages,
        began: Instant,
    ) -> Result<RolloutTerminal> {
        let report = active
            .writer
            .terminal()
            .ok_or_else(|| error("verified original report required"))?
            .clone();
        let (members, evidence) = if active.writer.requires_training() {
            let numeric = record
                .training
                .as_ref()
                .ok_or_else(|| error("actual terminal numeric Episode required"))?;
            let (members, evidence) =
                active
                    .writer
                    .into_completed(numeric, &self.budget, &active.control)?;
            (members, Some(evidence))
        } else {
            (active.writer.into_members()?, None)
        };
        // Both backings are live; resize their aggregate before splitting
        // the same reservation into their independently retired owners.
        let member_bytes: usize = members
            .iter()
            .map(Member::capacity_bytes)
            .sum();
        let evidence_bytes = evidence.iter().flatten().map(LearnerEvidence::retained_bytes).sum::<usize>();
        let total = member_bytes
            .checked_add(evidence_bytes)
            .ok_or_else(|| Error::resource("rollout terminal recording bytes overflow"))?;
        active.retained.resize(total)?;
        let proof = evidence.map(|items| items.into_iter().map(|evidence| {
            let lease = active.retained.split(evidence.retained_bytes())?;
            Ok(EvidenceOutput { evidence, _retained: lease })
        }).collect::<Result<Vec<_>>>()).transpose()?;
        stages.terminal.observe(began);
        Ok(RolloutTerminal {
            record,
            receipts,
            _originals: active.originals,
            report,
            output: Mutex::new(Some(Output {
                members,
                _retained: active.retained,
            })),
            proof: Mutex::new(proof),
        })
    }
}

#[pyclass(frozen)]
pub(crate) struct RolloutPack {
    encoded: crate::rollout_group_pack::EncodedPack,
}

#[pymethods]
impl RolloutPack {
    #[getter]
    fn size(&self) -> usize {
        self.encoded.bytes.len()
    }
    #[getter]
    fn raw_bytes(&self) -> usize {
        self.encoded.raw_bytes
    }
    #[getter]
    fn member_count(&self) -> usize {
        self.encoded.member_count
    }
    #[getter]
    fn index_bytes(&self) -> usize {
        self.encoded.index.len()
    }
    #[getter]
    fn sha256(&self) -> &str {
        &self.encoded.sha256
    }
    fn sqlite_parts<'py>(&self, py: Python<'py>) -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
        (PyBytes::new(py, &self.encoded.bytes), PyBytes::new(py, &self.encoded.index))
    }
}

#[pymethods]
impl RolloutWriter {
    fn add_header_template(&self, py: Python<'_>, encoded: &[u8]) -> PyResult<usize> {
        py.detach(|| -> Result<usize> {
            let contexts = self.contexts.lock().unwrap();
            contexts.require_lease()?;
            let header: Value =
                serde_json::from_slice(encoded).map_err(|e| error(e.to_string()))?;
            ensure(
                header.is_object() && header["kind"] == "header" && header["schema_version"] == 6,
                "validated Journal6 template required",
            )?;
            let mut templates = self.templates.lock().unwrap();
            let id = templates.len();
            templates.push(header);
            Ok(id)
        })
        .map_err(python_error)
    }

    fn finish_header_templates(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.finish_registration()).map_err(python_error)
    }

    fn bind_actor_cohort(&self, py: Python<'_>, encoded: &[u8]) -> PyResult<()> {
        py.detach(|| {
            let cohort = serde_json::from_slice(encoded).map_err(|e| error(e.to_string()))?;
            self.bind_actor_cohort_inner(cohort)
        }).map_err(python_error)
    }

    fn bind(&self, py: Python<'_>, encoded: &[u8]) -> PyResult<()> {
        py.detach(|| -> Result<()> {
            let mut contexts = self.contexts.lock().unwrap();
            contexts.require_lease()?;
            let ctx: Context = serde_json::from_slice(encoded).map_err(|e| error(e.to_string()))?;
            ensure(monotonic() < ctx.deadline, "rollout context expired")?;
            let headers = match (ctx.headers, ctx.template_ids, ctx.run, ctx.runtime_evidence) {
                (Some(headers), None, None, None) => headers,
                (None, Some(ids), Some(run), Some(receipt)) => {
                    ensure(
                        !run.is_empty() && !ctx.episode.is_empty(),
                        "rollout header identity required",
                    )?;
                    let templates = self.templates.lock().unwrap();
                    let instantiate = |i: usize| -> Result<Value> {
                        let mut h = templates
                            .get(ids[i])
                            .ok_or_else(|| error("unknown rollout header template"))?
                            .clone();
                        ensure(
                            receipt["action_contract"] == h["action_contract"],
                            "rollout header receipt differs",
                        )?;
                        let seed = ctx.policies[i]["seed"]
                            .as_u64()
                            .ok_or_else(|| error("planned rollout seed required"))?;
                        h["run_id"] = serde_json::json!(run);
                        h["episode_id"] = serde_json::json!(ctx.episode);
                        h["bank_episode"] = serde_json::json!(ctx.episode);
                        h["viewer"] = serde_json::json!(i + 1);
                        h["sampling_seed"] = serde_json::json!(seed);
                        h["runtime_evidence"] = receipt.clone();
                        Ok(h)
                    };
                    [instantiate(0)?, instantiate(1)?]
                }
                _ => return Err(error("ambiguous rollout header registration")),
            };
            ensure(
                headers.iter().all(|h| h["episode_id"] == ctx.episode),
                "rollout header episode differs",
            )?;
            ensure(
                !contexts.active.contains_key(&ctx.episode),
                "rollout context already bound",
            )?;
            let control = Control::new(ctx.deadline)?;
            control.check()?;
            let validation = match &contexts.validation {
                Some(validation) => validation.clone(),
                None => Arc::new(JournalValidation::new(&self.budget, &control)?),
            };
            let actor_identity = self.actor_journals.as_ref().map(|journals| -> Result<_> {
                ensure(!journals.evaluation, "evaluation requires complete actor Journal cohort binding")?;
                let run = headers[0]["run_id"].as_str()
                    .filter(|run| !run.is_empty())
                    .ok_or_else(|| error("actor Journal run identity required"))?;
                Ok(((run.to_owned(), ctx.trial.clone(), ctx.episode.clone()), headers[0]["runtime_evidence"].clone()))
            }).transpose()?;
            let seats = super::super::learning_seats(ctx.learner_viewer, ctx.learner_viewers.as_deref())?;
            ensure(seats.contains(&true), "rollout context requires a learner")?;
            let writer = EpisodeWriter::with_shared_declarations(
                validation.clone(),
                headers,
                ctx.trial,
                ctx.policies,
                ctx.numeric_costs,
                ctx.clock,
                seats,
                ctx.deadline,
                Arc::new(ctx.rules),
                Arc::new(ctx.classification),
                false,
            )?;
            let retained = self.mailbox.account.reserve(0, true)?;
            control.check()?;
            contexts.validation = Some(validation);
            let active = Active { writer, originals: vec![], retained, control };
            if let Some(journals) = &self.actor_journals {
                let (key, runtime_evidence) = actor_identity.expect("actor Journal identity");
                journals.bind(key, runtime_evidence, ctx.deadline, active)?;
            } else {
                contexts.active.insert(ctx.episode, active);
            }
            Ok(())
        })
        .map_err(python_error)
    }

    fn next_terminal(&self, py: Python<'_>, deadline: f64) -> PyResult<RolloutTerminal> {
        py.detach(|| self.receive(deadline)).map_err(python_error)
    }

    fn stage_metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py
            .detach(|| serde_json::to_vec(&*self.stages.lock().unwrap()))
            .map_err(|e| python_error(error(e.to_string())))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn finish(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.retire(false)).map_err(python_error)
    }

    fn retire_failed_drain(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.retire(true)).map_err(python_error)
    }

    fn actor_owned(&self) -> bool {
        self.actor_journals.is_some()
    }

    fn wait_failed_actor_journals(&self, py: Python<'_>, deadline: f64) -> PyResult<()> {
        py.detach(|| self.abort_actor_journals(deadline)).map_err(python_error)
    }

    #[pyo3(signature = (members, raw_limit, deadline, candidates = None))]
    fn pack<'py>(
        &self,
        py: Python<'py>,
        members: Vec<(String, String, Bound<'py, PyBytes>)>,
        raw_limit: usize,
        deadline: f64,
        candidates: Option<Vec<(String, Py<RolloutCandidateMember>)>>,
    ) -> PyResult<RolloutPack> {
        let candidates = candidates.unwrap_or_default();
        let mut inputs = Vec::with_capacity(members.len() + candidates.len());
        inputs.extend(
            members
                .iter()
                .map(|(kind, name, data)| PackInput::Bytes(kind, name, data.as_bytes())),
        );
        for (name, candidate) in &candidates {
            let candidate = candidate.get();
            ensure(
                Arc::ptr_eq(&self.mailbox.account, &candidate.retained.account),
                "Rollout Pack candidate belongs to another recording account",
            )
            .map_err(python_error)?;
            inputs.push(PackInput::Candidate(name, &candidate.candidate));
        }
        let control = Control::new(deadline).map_err(python_error)?;
        let encoded = py
            .detach(|| rollout_group_pack::encode(&inputs, raw_limit, &self.budget, &control))
            .map_err(python_error)?;
        Ok(RolloutPack { encoded })
    }
}

#[cfg(test)]
pub(in crate::player_runtime::game) fn fixed_actor_actions(
    writer: EpisodeWriter,
    fixture: &Value,
    pending: OwnedAction,
    ack: Option<OwnedAction>,
) -> (EpisodeWriter, Vec<Vec<u8>>) {
    use crate::player_runtime::{Config, rng::PythonRng, search};
    use serde_json::json;

    let mailbox = Mailbox::new(8 << 20, 1).unwrap();
    let budget = Budget::new(64 << 20);
    let OwnedAction::Pending(pending) = pending else { unreachable!() };
    let episode = pending.episode.clone();
    let game = pending.game.clone();
    let viewer = pending.actor;
    let spec: GameSpec = serde_json::from_value(json!({
        "run":pending.run,"trial":pending.trial,"episode":episode,
        "deadline":f64::MAX,"cleanup_deadline":f64::MAX,"server":{},
        "actions":fixture["actions"],"rules":fixture["rules"],"numeric_costs":fixture["numeric_costs"],
        "policies":[pending.policy,pending.policy],"max_decisions":2,"learner_viewer":viewer,
    })).unwrap();
    let control = Control::new(f64::MAX).unwrap();
    let config = Config::parse(&spec.actions, &spec.rules).unwrap();
    let costs = search::Costs::parse(&spec.numeric_costs).unwrap();
    let recipe = search::SearchRecipe::new(&config, &spec.rules, &costs).unwrap();
    let event_recipe = Arc::new(crate::structured_tokens::Recipe::corrected(16, &budget, &control).unwrap());
    let mut history = History::new_deferred(viewer, episode.clone(), writer.profile(), event_recipe.clone());
    let other_history = History::new_deferred(3 - viewer, episode.clone(), writer.profile(), event_recipe);
    let original = &fixture["decisions"][0];
    let payload = &original["frame"]["payload"];
    let events = original["delta"]["events"].as_array().unwrap().clone();
    let event_bytes = serde_json::to_vec(&events).unwrap().len();
    history.append(events, payload["history_end"].as_str().map(str::to_owned), 10000, 128).unwrap();
    let mut options = payload["action_options"].clone();
    options.as_object_mut().unwrap().remove("viewer_player_id");
    let frame = history.deferred_frame(payload["observation"].clone(), options, &payload["catalog"]).unwrap();
    let input = history.deferred_input(&frame, &config).unwrap();
    let frame_bytes = serde_json::to_vec(frame.value()).unwrap().len();
    let clock = json!(original["clock_trace"].as_array().unwrap().iter()
        .map(|tick| &tick["seconds"]).collect::<Vec<_>>());
    let mut clock = search::Clock::parse(&clock).unwrap();
    let mut rng = PythonRng::from_state(&pending.search_rng_before).unwrap();
    let generated = search::generate_deferred(&input, &config, &costs, &recipe, &mut rng, &mut clock).unwrap();
    let deferred = DeferredPending::new(frame, generated, pending.selected, pending.scores,
        pending.command["command_id"].as_str().unwrap().into(),
        capture::PolicySnapshot::Inference, capture::PolicySnapshot::Inference, frame_bytes, event_bytes,
    ).unwrap();

    let owners = Arc::new(ActorOwners::default());
    *owners.live.lock().unwrap() = 1;
    let mut actor = ActorJournal {
        active: Active {
            writer,
            originals: vec![],
            retained: mailbox.account.reserve(0, true).unwrap(),
            control: Control::new(f64::MAX).unwrap(),
        },
        key: ("run".into(), "trial".into(), episode),
        deadline: f64::MAX,
        budget,
        live: LiveTurns::default(),
        _owner: ActorLease(owners),
    };
    let cancel = Cancellation::default();
    actor.accept_action(&mailbox, &cancel, &spec, &game, viewer, deferred).unwrap();
    assert_eq!(actor.pending().command(), &pending.command);
    assert!(actor.pending().frame().get("frame_hash").is_none());
    assert!(actor.pending().frame()["boundary"].get("prefix_hash").is_none());
    assert_eq!(mailbox.next_id(), 1, "global original ID was assigned before Act");
    if let Some(OwnedAction::Ack(ack)) = ack {
        let ack_bytes = serde_json::to_vec(&ack.acknowledgement).unwrap().len();
        let ack = ActAck::checked_fixture(
            ack.acknowledgement, viewer, &ack.command, actor.active.writer.profile(), ack_bytes,
        ).unwrap();
        actor.accept_ack(&mailbox, &cancel, ack).unwrap();
        assert_eq!(mailbox.next_id(), 3, "global original ID was assigned at ACK ingress");
    }
    assert!(mailbox.measurement_quiet());
    assert!(actor.active.originals.is_empty(), "originals stay typed until terminal");
    assert!(actor.active.writer.game_id().is_none(), "Journal emission waits for terminal");
    let histories = if viewer == 1 { [&history, &other_history] } else { [&other_history, &history] };
    let actor = actor.seal_turns(&mailbox, f64::MAX, &spec, Some(histories), None).unwrap();
    let mut originals = vec![];
    for (id, record) in actor.active.originals.iter().enumerate() {
        let raw = record.array.as_slice().unwrap();
        assert_eq!(record.id, (id * 2) as u64);
        assert_eq!(record.transport_sha256, format!("{:x}", Sha256::digest(raw)));
        originals.push(raw.to_vec());
    }
    (actor.active.writer, originals)
}

#[cfg(test)]
pub(in crate::player_runtime) fn registered_prejoin_wave_fixture(
    earliest_deadline: Option<f64>,
) -> (Arc<Mailbox>, RolloutWriter, Vec<GameSpec>) {
    use crate::player_runtime::game::rollout_journal::tests::prepared_actor_fixture;

    let mailbox = Mailbox::new(8 << 20, 2).unwrap();
    let rollout = RolloutWriter::with_actor_journals(mailbox.clone(), 64 << 20, 1, true).unwrap();
    let journals = rollout.actor_journals.as_ref().unwrap();
    let deadlines = [earliest_deadline.unwrap_or_else(|| monotonic() + 30.), monotonic() + 60.];
    let games = ["prejoin-first", "prejoin-second"].into_iter().zip(deadlines).map(|(episode, deadline)| {
        let (writer, game) = prepared_actor_fixture(Some(episode), Some(deadline));
        journals.bind(
            (game.run.clone(), game.trial.clone(), game.episode.clone()),
            game.runtime_evidence.clone(), game.deadline,
            Active {
                writer,
                originals: vec![],
                retained: mailbox.account.reserve(0, true).unwrap(),
                control: Control::new(game.deadline).unwrap(),
            },
        ).unwrap();
        game
    }).collect();
    rollout.finish_registration().unwrap();
    (mailbox, rollout, games)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::BudgetVec;

    #[test]
    fn candidate_transfer_keeps_the_existing_charge_until_drop() {
        let mailbox = Mailbox::new(80, 1).unwrap();
        let workspace = Budget::new(80);
        let control = Control::new(f64::MAX).unwrap();
        let mut columns = BudgetVec::with_capacity(&workspace, 64).unwrap();
        columns.extend_from_slice(b"columns").unwrap();
        let backing = columns.as_ptr();
        let name = "e1/player-2-decision-0000000000.columns";
        let candidate = VerifiedCandidate::new(name.into(), columns, &control).unwrap();
        let mut output = Output {
            members: vec![
                Member::Bytes(
                    "player-2.jsonl".into(),
                    BudgetVec::with_capacity(&workspace, 16).unwrap(),
                ),
                Member::Candidate(candidate),
            ],
            _retained: mailbox.account.reserve(80, true).unwrap(),
        };

        let transferred = output.take_candidates().unwrap();
        assert_eq!(transferred.len(), 1);
        assert_eq!(transferred[0].0, name);
        assert_eq!(transferred[0].1.candidate.data().as_ptr(), backing);
        assert!(output.take_candidates().unwrap().is_empty());
        assert_eq!(mailbox.used(), 80);
        assert_eq!(workspace.used(), 80);
        drop(output);
        assert_eq!(mailbox.used(), 64);
        assert_eq!(workspace.used(), 64);
        drop(transferred);
        assert_eq!(mailbox.used(), 0);
        assert_eq!(workspace.used(), 0);
    }

    fn registered_actor(limit: usize) -> (Arc<Mailbox>, Arc<ActorJournals>, GameSpec) {
        let (writer, episode) = crate::player_runtime::game::rollout_journal::tests::writer_fixture();
        let episode = &episode["decisions"][0]["frame"]["episode"];
        let mailbox = Mailbox::new(limit, 1).unwrap();
        let journals = ActorJournals::new(Budget::new(64 << 20), false);
        let deadline = f64::MAX;
        let game: GameSpec = serde_json::from_value(serde_json::json!({
            "run":"run", "trial":"trial", "episode":episode, "deadline":deadline,
            "cleanup_deadline":deadline, "runtime_evidence":null,
            "server":{}, "policies":[{"kind":"random","seed":1},{"kind":"random","seed":2}],
            "rules":{}, "actions":{}, "numeric_costs":{}, "max_decisions":2
        })).unwrap();
        journals.bind(
            (game.run.clone(), game.trial.clone(), game.episode.clone()),
            game.runtime_evidence.clone(), deadline,
            Active {
                writer,
                originals: vec![],
                retained: mailbox.account.reserve(0, true).unwrap(),
                control: Control::new(deadline).unwrap(),
            },
        ).unwrap();
        (mailbox, journals, game)
    }

    #[test]
    fn actor_claim_is_exact_atomic_and_one_shot() {
        let (_mailbox, journals, game) = registered_actor(8 << 20);
        assert!(journals.claim(std::slice::from_ref(&game)).is_err());
        journals.finish_registration().unwrap();
        assert!(journals.claim(&[]).is_err());
        assert!(journals.claim(&[game.clone(), game.clone()]).is_err());
        for changed in [
            ("foreign", game.runtime_evidence.clone(), game.deadline),
            (&game.trial, serde_json::json!({"foreign":true}), game.deadline),
            (&game.trial, game.runtime_evidence.clone(), 0.),
        ] {
            let mut candidate = game.clone();
            candidate.trial = changed.0.into();
            candidate.runtime_evidence = changed.1;
            candidate.deadline = changed.2;
            assert!(journals.claim(&[candidate]).is_err());
        }
        let claims = journals.claim(std::slice::from_ref(&game)).unwrap();
        assert!(journals.claim(&[game]).is_err());
        journals.close_registration();
        assert!(matches!(journals.wait_retired(monotonic()), Err(Error::Deadline)));
        drop(claims);
        journals.wait_retired(monotonic() + 1.).unwrap();
    }

    #[test]
    fn curriculum_waves_claim_original_subset_atomically_and_keep_reader_until_last() {
        use crate::player_runtime::game::rollout_journal::tests::prepared_actor_fixture;

        let mailbox = Mailbox::new(8 << 20, 2).unwrap();
        let rollout = RolloutWriter::with_actor_journals(mailbox.clone(), 64 << 20, 1, true).unwrap();
        let journals = rollout.actor_journals.as_ref().unwrap();
        let deadline = monotonic() + 30.;
        let mut bindings = HashMap::new();
        let games = ["first", "second", "third"].map(|episode| {
            let (writer, mut game) = prepared_actor_fixture(Some(episode), Some(deadline));
            game.learner_viewer = None;
            game.learner_viewers = Some(vec![1]);
            game.native_training = Some(true);
            bindings.insert(
                (game.run.clone(), game.trial.clone(), game.episode.clone()),
                ActorBinding {
                    runtime_evidence: Arc::new(game.runtime_evidence.clone()),
                    deadline,
                    active: Active {
                        writer,
                        originals: vec![],
                        retained: mailbox.account.reserve(0, true).unwrap(),
                        control: Control::new(deadline).unwrap(),
                    },
                },
            );
            game
        });
        assert!(journals.claim_curriculum_wave(&games[..1]).is_err());
        journals.install_cohort(bindings, deadline, true).unwrap();
        assert!(journals.claim_curriculum_wave(&games[..1]).is_err());
        rollout.finish_registration().unwrap();
        assert!(journals.claim(&games[..1]).is_err());
        journals.require_prejoin_mode().unwrap();

        let [first, second, third] = &games;
        for invalid in [
            { let mut game = second.clone(); game.policies[0].epoch += 1; game },
            { let mut game = second.clone(); game.learner_viewers = Some(vec![2]); game },
            { let mut game = second.clone(); game.episode = "foreign".into(); game },
            { let mut game = second.clone(); game.learner_viewers = None; game.learner_viewer = Some(1); game },
            first.clone(),
        ] {
            assert!(journals.claim_curriculum_wave(&[first.clone(), invalid]).is_err());
            assert_eq!(journals.registration.lock().unwrap().games.len(), 3);
            assert_eq!(*journals.owners.live.lock().unwrap(), 0);
        }
        assert!(journals.claim_curriculum_wave(&[]).is_err());
        let claimed = mailbox.claim_curriculum_actor_journals(&[third.clone(), first.clone()])
            .unwrap().unwrap();
        assert_eq!(claimed.iter().map(|journal| journal.key.2.as_str()).collect::<Vec<_>>(),
            ["third", "first"]);
        assert_eq!(*journals.owners.live.lock().unwrap(), 2);
        assert!(journals.claim_curriculum_wave(std::slice::from_ref(second)).is_err());
        drop(claimed);

        assert!(rollout.retire(false).is_err());
        assert!(Arc::ptr_eq(&mailbox.open_actor_journals().unwrap(), journals));
        assert!(journals.claim(std::slice::from_ref(second)).is_err());
        assert!(journals.claim_evaluation(std::slice::from_ref(second)).is_err());
        assert!(journals.require_prejoin_mode().is_err());
        assert!(journals.claim_curriculum_wave(std::slice::from_ref(first)).is_err());
        drop(journals.claim_curriculum_wave(std::slice::from_ref(second)).unwrap());
        assert!(journals.claim_curriculum_wave(std::slice::from_ref(second)).is_err());
        assert!(journals.require_prejoin_mode().is_err());
        rollout.retire(false).unwrap();
        assert!(mailbox.open_actor_journals().is_err());
    }

    #[test]
    fn evaluation_writer_requires_an_explicit_learner_free_cohort() {
        use crate::player_runtime::game::rollout_journal::tests::cohort_fixture;
        let (templates, input) = cohort_fixture();
        let parse = |value: &Value| serde_json::from_value(value.clone()).unwrap();
        let evaluation = RolloutWriter::with_journal_only_actors(
            Mailbox::new(8 << 20, 1).unwrap(), 64 << 20, 1,
        ).unwrap();
        evaluation.templates.lock().unwrap().extend(templates.clone());
        assert!(evaluation.bind_actor_cohort_inner(parse(&input)).is_err());
        let mut learner_free = input.clone();
        learner_free["episodes"][0].as_object_mut().unwrap().remove("learner_viewer");
        evaluation.bind_actor_cohort_inner(parse(&learner_free)).unwrap();
        evaluation.finish_registration().unwrap();

        let training = RolloutWriter::with_actor_journals(
            Mailbox::new(8 << 20, 1).unwrap(), 64 << 20, 1, true,
        ).unwrap();
        training.templates.lock().unwrap().extend(templates);
        assert!(training.bind_actor_cohort_inner(parse(&learner_free)).is_err());
        training.bind_actor_cohort_inner(parse(&input)).unwrap();
    }

    #[test]
    fn actor_cohort_binds_two_training_viewers_explicitly() {
        use crate::player_runtime::game::rollout_journal::tests::cohort_fixture;

        let (templates, mut input) = cohort_fixture();
        let training = RolloutWriter::with_actor_journals(
            Mailbox::new(8 << 20, 1).unwrap(), 64 << 20, 1, true,
        ).unwrap();
        training.templates.lock().unwrap().extend(templates);
        input["episodes"][0]["learner_viewers"] = serde_json::json!([1, 2]);
        let parse = |value: &Value| serde_json::from_value(value.clone()).unwrap();
        assert!(training.bind_actor_cohort_inner(parse(&input)).is_err());
        input["episodes"][0].as_object_mut().unwrap().remove("learner_viewer");
        input["episodes"][0]["learner_viewers"] = serde_json::json!([2, 1]);
        assert!(training.bind_actor_cohort_inner(parse(&input)).is_err());
        input["episodes"][0]["learner_viewers"] = serde_json::json!([1, 2]);
        training.bind_actor_cohort_inner(parse(&input)).unwrap();
        training.finish_registration().unwrap();
    }

    #[test]
    fn actor_cohort_installs_only_after_every_episode_is_valid() {
        use crate::player_runtime::game::rollout_journal::tests::cohort_fixture;
        let (templates, mut input) = cohort_fixture();
        let mailbox = Mailbox::new(8 << 20, 1).unwrap();
        let writer = RolloutWriter::with_actor_journals(mailbox, 64 << 20, 1, true).unwrap();
        writer.templates.lock().unwrap().extend(templates);
        let journals = writer.actor_journals.as_ref().unwrap();
        let mut other = input["episodes"][0].clone();
        other["episode"] = serde_json::json!("other");
        other["template_ids"][0] = serde_json::json!(2);
        input["episodes"].as_array_mut().unwrap().push(other);

        let parse = |document: &Value| serde_json::from_value(document.clone()).unwrap();
        assert!(writer.bind_actor_cohort_inner(parse(&input)).is_err());
        assert!(journals.registration.lock().unwrap().games.is_empty());
        assert!(writer.contexts.lock().unwrap().validation.is_none());

        input["episodes"][1]["template_ids"][0] = serde_json::json!(0);
        let mut invalid = input.clone();
        invalid["episodes"][1]["deadline"] = serde_json::json!(monotonic() - 1.);
        assert!(matches!(writer.bind_actor_cohort_inner(parse(&invalid)), Err(Error::Deadline)));
        invalid = input.clone();
        invalid["runtime_evidence"]["other"] = serde_json::json!(true);
        assert!(writer.bind_actor_cohort_inner(parse(&invalid)).is_err());
        assert!(journals.registration.lock().unwrap().games.is_empty());

        writer.bind_actor_cohort_inner(parse(&input)).unwrap();
        assert!(writer.bind_actor_cohort_inner(parse(&input)).is_err());
        writer.finish_registration().unwrap();
        let registered = journals.registration.lock().unwrap();
        let mut bindings = registered.games.values();
        let first = bindings.next().unwrap();
        let second = bindings.next().unwrap();
        assert!(Arc::ptr_eq(&first.runtime_evidence, &second.runtime_evidence));
        assert!(bindings.next().is_none());
    }

    #[test]
    fn cohort_install_and_ready_reject_a_closed_mailbox() {
        use crate::player_runtime::game::rollout_journal::tests::cohort_fixture;

        for cancelled_before_install in [true, false] {
            let (templates, input) = cohort_fixture();
            let mailbox = Mailbox::new(8 << 20, 1).unwrap();
            let writer = RolloutWriter::with_actor_journals(mailbox.clone(), 64 << 20, 1, true).unwrap();
            writer.templates.lock().unwrap().extend(templates);
            let journals = writer.actor_journals.as_ref().unwrap();
            let cohort = serde_json::from_value(input).unwrap();
            if cancelled_before_install {
                mailbox.close(Error::Cancelled);
                assert!(matches!(writer.bind_actor_cohort_inner(cohort), Err(Error::Cancelled)));
                assert!(journals.registration.lock().unwrap().games.is_empty());
                assert!(writer.contexts.lock().unwrap().validation.is_none());
            } else {
                writer.bind_actor_cohort_inner(cohort).unwrap();
                mailbox.close(Error::Cancelled);
                assert!(matches!(writer.finish_registration(), Err(Error::Cancelled)));
                let registration = journals.registration.lock().unwrap();
                assert!(matches!(registration.phase, Registration::Open));
                assert_eq!(registration.games.len(), 1);
            }
            writer.abort_actor_journals(monotonic() + 1.).unwrap();
            journals.verify_retired().unwrap();
        }
    }

    #[test]
    fn cohort_headers_match_scalar_binding_on_both_seats() {
        use crate::player_runtime::game::rollout_journal::tests::{actor_header_bytes, cohort_fixture};
        let (templates, input) = cohort_fixture();
        let make_writer = || {
            let mailbox = Mailbox::new(8 << 20, 1).unwrap();
            let writer = RolloutWriter::with_actor_journals(mailbox, 64 << 20, 1, true).unwrap();
            writer.templates.lock().unwrap().extend(templates.clone());
            writer
        };
        let mut scalar_input = input["episodes"][0].clone();
        for field in ["run", "trial", "rules", "classification", "runtime_evidence"] {
            scalar_input[field] = input[field].clone();
        }
        let scalar = make_writer();
        Python::initialize();
        Python::attach(|py| scalar.bind(py, &serde_json::to_vec(&scalar_input).unwrap())).unwrap();
        let batch = make_writer();
        batch.bind_actor_cohort_inner(serde_json::from_value(input).unwrap()).unwrap();

        let header_bytes = |writer: RolloutWriter| {
            let journals = writer.actor_journals.as_ref().unwrap();
            let mut registration = journals.registration.lock().unwrap();
            let binding = registration.games.values_mut().next().unwrap();
            actor_header_bytes(&mut binding.active.writer)
        };
        assert_eq!(header_bytes(scalar), header_bytes(batch));
    }

    #[test]
    fn actor_terminal_journal_has_one_consumer_and_failure_retires_it() {
        let (mailbox, journals, game) = registered_actor(8 << 20);
        let lease = mailbox.claim_rollout(Some(&journals)).unwrap();
        journals.finish_registration().unwrap();
        let journal = journals.claim(std::slice::from_ref(&game)).unwrap().pop().unwrap();
        let deadline = monotonic() + 2.;
        let journal = journal.seal_turns(&mailbox, deadline, &game, None, None).unwrap();
        let producer = mailbox.clone();
        let sender = std::thread::spawn(move || {
            tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(
                producer.publish_terminal(&game.episode, "", &Value::Null, None, deadline, None, None, Some(journal))
            )
        });
        assert!(matches!(mailbox.next_generic(deadline), Err(Error::Contract(_))));
        {
            let mut state = mailbox.state.lock().unwrap();
            while state.queue.is_empty() {
                let (next, waited) = mailbox.wake.wait_timeout(state, wait_duration(deadline).unwrap()).unwrap();
                assert!(!waited.timed_out(), "terminal did not enter mailbox");
                state = next;
            }
        }
        drop(lease);
        assert!(matches!(mailbox.next_generic(deadline), Err(Error::Contract(_))));
        let record = mailbox.next(deadline).unwrap();
        assert!(record.actor_terminal);
        let terminal = VerifiedActorTerminal::take(record.clone(), &journals).unwrap();
        assert!(VerifiedActorTerminal::take(record.clone(), &journals).is_err());
        mailbox.ack(&record, Some("injected writer failure".into())).unwrap();
        assert!(sender.join().unwrap().is_err());
        journals.close_registration();
        assert!(matches!(journals.wait_retired(monotonic()), Err(Error::Deadline)));
        drop(terminal);
        journals.wait_retired(monotonic() + 1.).unwrap();
        drop(record);
        assert_eq!(mailbox.used(), 0);
    }

    #[test]
    fn actor_action_byte_exhaustion_cancels_and_refunds() {
        let (mailbox, journals, game) = registered_actor(64);
        journals.finish_registration().unwrap();
        let mut journal = journals.claim(std::slice::from_ref(&game)).unwrap().pop().unwrap();
        let command = serde_json::json!({"command_id":"9d5cd67b-5999-4b0d-9b30-c7274346dd63",
            "expected_revision":1,"action":{"type":"pray"}});
        let ack = serde_json::json!({"public_event_schema_version":"2","rule_set_version":"gf-card-instance-v2",
            "card_ref_scheme":"aes256-card-ref-v1","command_id":command["command_id"],
            "previous_revision":1,"state_revision":2,"status":"active","events":[],
            "result":null,"next_observation":null,"action_options":null});
        let profile = journal.active.writer.profile();
        let mut ack = ack;
        ack["rule_set_version"] = serde_json::json!(profile.rule_set());
        let capture = ActAck::checked_fixture(ack, 1, &command, profile, 65).unwrap();
        let cancel = Cancellation::default();
        assert!(matches!(journal.accept_ack(&mailbox, &cancel, capture), Err(Error::ResourceLimit(_))));
        assert!(cancel.is_cancelled());
        assert!(mailbox.next(monotonic() + 1.).is_err());
        assert!(journal.active.originals.is_empty());
        drop(journal);
        journals.wait_retired(monotonic() + 1.).unwrap();
        assert_eq!(mailbox.used(), 0);
    }

    #[test]
    fn inference_only_cancel_leaves_terminal_mailbox_open() {
        let (mailbox, journals, game) = registered_actor(8 << 20);
        journals.finish_registration().unwrap();
        let journal = journals.claim(std::slice::from_ref(&game)).unwrap().pop().unwrap();
        let cancel = Cancellation::default();
        cancel.cancel();
        assert!(matches!(journal.check_action(&mailbox, &cancel), Err(Error::Cancelled)));
        assert!(mailbox.require_open().is_ok());
        assert!(journal.active.originals.is_empty());
        assert_eq!(mailbox.used(), 0);
    }

    #[test]
    fn stale_actor_retirement_cannot_close_successor_mailbox() {
        let mailbox = Mailbox::new(1024, 1).unwrap();
        let writer = RolloutWriter::with_actor_journals(mailbox.clone(), 64 << 20, 1, true).unwrap();
        writer.retire(false).unwrap();
        let _successor = RolloutWriter::new(mailbox.clone(), 64 << 20, 1).unwrap();

        writer.abort_actor_journals(monotonic() + 1.).unwrap();
        mailbox.require_open().unwrap();
    }

    #[test]
    fn native_rollout_lease_is_exclusive_and_stale_reader_cannot_close_successor() {
        let mailbox = Mailbox::new(1024, 1).unwrap();
        let writer = RolloutWriter::new(mailbox.clone(), 64 << 20, 1).unwrap();
        assert!(mailbox.native_rollout_active());
        assert!(RolloutWriter::new(mailbox.clone(), 64 << 20, 1).is_err());
        writer.retire(false).unwrap();
        assert!(!mailbox.native_rollout_active());

        let successor = RolloutWriter::new(mailbox.clone(), 64 << 20, 1).unwrap();
        assert!(matches!(writer.receive(f64::NAN), Err(Error::Closed)));
        assert!(mailbox.state.lock().unwrap().closed.is_none());
        assert!(matches!(
            writer.contexts.lock().unwrap().require_lease(),
            Err(Error::Closed)
        ));
        writer.retire(true).unwrap();
        drop(writer);
        assert!(mailbox.native_rollout_active());
        assert!(successor.receive(f64::NAN).is_err());
        assert!(mailbox.state.lock().unwrap().closed.is_some());
        drop(successor);
        assert!(!mailbox.native_rollout_active());
    }

    #[test]
    fn failed_worker_join_keeps_lease_until_writer_drops() {
        let mailbox = Mailbox::new(1024, 1).unwrap();
        let writer = RolloutWriter::new(mailbox.clone(), 64 << 20, 1).unwrap();
        *writer.workers.lock().unwrap() = Some(WriterThreads {
            pool: None,
            handles: vec![std::thread::spawn(|| panic!("test writer panic"))],
            _stacks: writer.budget.reserve(0).unwrap(),
        });
        assert!(writer.retire(false).is_err());
        assert!(mailbox.native_rollout_active());
        assert!(RolloutWriter::new(mailbox.clone(), 64 << 20, 1).is_err());
        drop(writer);
        assert!(!mailbox.native_rollout_active());
        assert!(RolloutWriter::new(mailbox.clone(), 64 << 20, 1).is_ok());
    }

    #[test]
    fn retirement_refunds_shared_validation_even_without_a_reader() {
        for failed in [false, true] {
            let writer = RolloutWriter::new(Mailbox::new(1024, 1).unwrap(), 64 << 20, 1).unwrap();
            let control = Control::new(f64::MAX).unwrap();
            let validation = Arc::new(JournalValidation::new(&writer.budget, &control).unwrap());
            let borrowed = Arc::downgrade(&validation);
            writer.contexts.lock().unwrap().validation = Some(validation);
            assert!(writer.budget.used() > 0);
            writer.retire(failed).unwrap();
            assert!(borrowed.upgrade().is_none());
            assert_eq!(writer.budget.used(), 0);
        }
    }
}
