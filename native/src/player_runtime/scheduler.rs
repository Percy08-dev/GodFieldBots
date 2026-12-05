//! A common actor on either Tokio W threads or deterministic fixed W runtimes.
use super::{
    Config, PreparedActorInputs,
    batch::{Dispatcher, PlayerInferenceDispatcher},
    ensure, error,
    game::{
        self, GameReport, GameSpec,
        storage::{Mailbox, RecordingAccount, StorageBundle, rollout::{ActorJournal, ActorJournals}},
    },
    http, is_grouped_generator,
    numeric::ServingRecipe,
    requests::wait_duration,
    rng::search_seed,
    search::{Costs, SearchRecipe},
};
use crate::{
    budget::{Budget, Control, monotonic},
    error::{Error, Result},
    structured_tokens::Recipe,
};
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::JoinHandle,
};
use tokio::sync::{Semaphore, mpsc, oneshot, watch};

#[derive(Default)]
pub struct Cancellation {
    flag: AtomicBool,
    wake: tokio::sync::Notify,
}
impl Cancellation {
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
        self.wake.notify_waiters();
    }
    pub(super) fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    pub async fn wait(&self) {
        loop {
            let wake = self.wake.notified();
            tokio::pin!(wake);
            wake.as_mut().enable();
            if self.flag.load(Ordering::Acquire) {
                return;
            }
            wake.await;
        }
    }
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeConfig {
    pub scheduler: String,
    pub player_worker_threads: usize,
    pub game_concurrency: usize,
    pub max_batch_size: usize,
    pub formation_wait_ms: f64,
    pub storage_bytes: usize,
    pub storage_queue: usize,
    #[serde(default)]
    pub training_numeric_bytes: Option<usize>,
    pub runtime_identity: String,
    #[serde(default)]
    pub sequence_inference: bool,
    #[serde(default)]
    pub parallel_window_inference: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub checkpoint_queues: bool,
}
struct Completion {
    reports: Vec<GameReport>,
    report_keys: HashMap<(String, String, String), usize>,
    completed: usize,
    evaluation_unstarted: Option<usize>,
    errors: Vec<String>,
}
struct Shared {
    done: Mutex<Completion>,
    wake: Condvar,
    worker_done: AtomicUsize,
    worker_target: AtomicUsize,
    worker_wake: tokio::sync::Notify,
    submitted: AtomicUsize,
}
impl Shared {
    fn finish(&self, key: (String, String, String), report: GameReport) {
        let mut s = self.done.lock().unwrap();
        let ordinal = s.reports.len();
        assert!(s.report_keys.insert(key, ordinal).is_none());
        s.reports.push(report);
        s.completed += 1;
        self.wake.notify_all();
    }
    fn failed(&self, message: String) {
        let mut s = self.done.lock().unwrap();
        s.errors.push(message);
        self.wake.notify_all();
    }
    fn evaluation_stopped(&self, unstarted: usize) {
        let mut s = self.done.lock().unwrap();
        *s.evaluation_unstarted.get_or_insert(0) += unstarted;
        self.wake.notify_all();
    }

    async fn global_worker_end(&self) {
        loop {
            let wake = self.worker_wake.notified();
            tokio::pin!(wake);
            wake.as_mut().enable();
            if self.worker_done.load(Ordering::Acquire)
                == self.worker_target.load(Ordering::Acquire)
            {
                return;
            }
            wake.await;
        }
    }
}
// Count the original workers that actually started, including failed workers.
// A startup error/panic must wake surviving runtimes instead of stranding their
// global connection-driver lifetime gate at the requested worker count.
struct WorkerRetirement {
    shared: Arc<Shared>,
    cancel: Arc<Cancellation>,
    storage: Arc<Mailbox>,
    dispatcher: Arc<Dispatcher>,
    arrived: bool,
}
impl WorkerRetirement {
    fn arrive(&mut self) {
        self.arrived = true;
        self.shared.worker_done.fetch_add(1, Ordering::AcqRel);
        self.shared.worker_wake.notify_waiters();
    }
}
impl Drop for WorkerRetirement {
    fn drop(&mut self) {
        if !self.arrived {
            self.shared
                .failed("original player worker stopped before owned shutdown".into());
            self.cancel.cancel();
            self.storage.close(error("original worker failed"));
            self.dispatcher.close(error("original worker failed"));
            self.arrive();
        }
    }
}
struct ScheduledGame {
    spec: GameSpec,
    journal: Option<ActorJournal>,
    prejoin: Option<game::PrejoinAdmission>,
}

enum ScheduledWork {
    Game(ScheduledGame),
    EvaluationPair(Box<[ScheduledGame; 2]>),
}

#[derive(Clone, Copy)]
enum Submission {
    Games,
    Prejoin,
    EvaluationPairs,
    CurriculumWave,
}

async fn run_evaluation_pair<T, F>(
    slots: Arc<Semaphore>,
    cancel: &Cancellation,
    pair: [T; 2],
    mut play: impl FnMut(T) -> F,
) -> Result<()>
where
    F: std::future::Future<Output = bool>,
{
    let _permit = tokio::select! {
        biased;
        _ = cancel.wait() => return Err(Error::Cancelled),
        permit = slots.acquire_owned() => permit.map_err(|_| Error::Closed)?,
    };
    for seat in pair {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if !play(seat).await {
            // Close admissions before releasing the pair slot. The caller
            // will wake the Journal drain and preserve the original failure.
            cancel.cancel();
            return Err(error("evaluation seat did not finish and retire normally"));
        }
    }
    Ok(())
}

struct PrejoinWave {
    owner: Arc<ActorJournals>,
    games: Vec<GameSpec>,
    assignments: Vec<oneshot::Sender<ActorJournal>>,
    join_release: watch::Sender<bool>,
    deadline: f64,
}

impl PrejoinWave {
    fn activate(self, storage: &Mailbox, cancel: &Cancellation) -> Result<()> {
        if monotonic() >= self.deadline {
            return Err(Error::Deadline);
        }
        let journals = storage.with_open_actor_journals(&self.owner, || self.owner.claim(&self.games))?;
        ensure(
            journals.len() == self.assignments.len(),
            "prejoin Journal assignment count differs",
        )?;
        // The retained validated specs are the same wave sent to the actors.
        // Validate every context before assigning any Journal.
        for (journal, game) in journals.iter().zip(&self.games) {
            journal.check_context(game)?;
        }
        for (assign, journal) in self.assignments.into_iter().zip(journals) {
            assign.send(journal).map_err(|_| error("prejoin actor ended before Journal assignment"))?;
        }
        // Join can begin only after every assignment succeeds. This short
        // transition serializes with closing or replacing the mailbox owner.
        storage.with_open_actor_journals(&self.owner, || {
            if monotonic() >= self.deadline {
                return Err(Error::Deadline);
            }
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            self.join_release.send(true).map_err(|_| Error::Cancelled)
        })
    }
}

struct Lifecycle {
    senders: Vec<mpsc::UnboundedSender<ScheduledWork>>,
    threads: Vec<JoinHandle<()>>,
    started: bool,
    accepting: bool,
    joined: bool,
    next: usize,
    episodes: HashSet<(String, String, String)>,
    prejoin: Option<PrejoinWave>,
}
#[pyclass]
pub struct PlayerRuntime {
    config: RuntimeConfig,
    dispatcher: Arc<Dispatcher>,
    storage: Arc<Mailbox>,
    cancel: Arc<Cancellation>,
    shared: Arc<Shared>,
    life: Mutex<Lifecycle>,
}
fn attach_pair_catalogs(games: &mut [GameSpec]) {
    let mut ordered = games.iter_mut().peekable();
    while let Some(first) = ordered.next() {
        if ordered.peek().is_some_and(|second| {
            first.run == second.run && first.trial == second.trial
                && first.server == second.server && first.runtime_evidence == second.runtime_evidence
        }) {
            let catalog = game::SharedCatalog::default();
            first.shared_catalog = Some(catalog.clone());
            ordered.next().expect("matching adjacent game").shared_catalog = Some(catalog);
        }
    }
}

fn attach_shared_catalog(games: &mut [GameSpec]) -> bool {
    let Some(first) = games.first() else {
        return false;
    };
    if first.server.get("shared").is_none() || games.iter().skip(1).any(|game| {
        game.run != first.run
            || game.trial != first.trial
            || game.server.get("shared").is_none()
            || game.server["base_url"] != first.server["base_url"]
            || game.server["startup_info"] != first.server["startup_info"]
            || game.server["shared"]["token_path"] != first.server["shared"]["token_path"]
            || game.runtime_evidence != first.runtime_evidence
            || game.actions["action_contract"] != first.actions["action_contract"]
    }) {
        return false;
    }
    // This cache contains only the public hash-verified catalog. Each actor
    // still verifies the management instance and its own Create receipt.
    let catalog = game::SharedCatalog::default();
    for game in games {
        game.shared_catalog = Some(catalog.clone());
    }
    true
}

fn prepare_actor_inputs(games: &mut [GameSpec]) -> Result<()> {
    let budget = Budget::new(12usize << 30);
    let control = Control::new(f64::MAX)?;
    let event_recipe = Arc::new(Recipe::corrected(16, &budget, &control)?);
    let mut configs = Vec::new();
    let mut searches = Vec::new();
    let mut serving_recipes = HashMap::<usize, Arc<ServingRecipe>>::new();
    let mut seeds = HashMap::new();
    for game in games {
        let config_id = if let Some(index) = configs
            .iter()
            .position(|(actions, rules, _)| *actions == game.actions && *rules == game.rules)
        {
            index
        } else {
            let config = Arc::new(Config::parse(&game.actions, &game.rules)?);
            configs.push((game.actions.clone(), game.rules.clone(), config));
            configs.len() - 1
        };
        let config = configs[config_id].2.clone();
        let mut prepare_seat = |seat: usize| -> Result<_> {
            let policy = &game.policies[seat];
            let raw_costs = policy.numeric_costs.as_ref().unwrap_or(&game.numeric_costs);
            let (costs, recipe) = if let Some((_, _, costs, recipe)) = searches
                .iter()
                .find(|(owner, raw, _, _)| *owner == config_id && *raw == *raw_costs)
            {
                (Arc::clone(costs), Arc::clone(recipe))
            } else {
                let costs = Arc::new(Costs::parse(raw_costs)?);
                let recipe = SearchRecipe::new(&config, &game.rules, &costs)?;
                searches.push((config_id, raw_costs.clone(), costs.clone(), recipe.clone()));
                (costs, recipe)
            };
            let seed = match seeds.entry(policy.seed) {
                std::collections::hash_map::Entry::Occupied(value) => *value.get(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    *entry.insert(search_seed(policy.seed)?)
                }
            };
            let serving = policy
                .limits
                .as_ref()
                .filter(|_| matches!(policy.kind.as_str(), "mlp" | "gru" | "transformer"))
                .map(|limits| -> Result<_> {
                    match serving_recipes.entry(limits.aggregate_window) {
                        std::collections::hash_map::Entry::Occupied(value) => {
                            Ok(Arc::clone(value.get()))
                        }
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            let recipe = Arc::new(ServingRecipe::new(
                                limits.aggregate_window,
                                &budget,
                                &control,
                            )?);
                            Ok(Arc::clone(entry.insert(recipe)))
                        }
                    }
                })
                .transpose()?;
            Ok((costs, recipe, seed, serving))
        };
        let (cost_a, search_a, seed_a, serving_a) = prepare_seat(0)?;
        let (cost_b, search_b, seed_b, serving_b) = prepare_seat(1)?;
        game.prepared = Some(Arc::new(PreparedActorInputs {
            config,
            costs: [cost_a, cost_b],
            search: [search_a, search_b],
            search_seeds: [seed_a, seed_b],
            event_recipe: event_recipe.clone(),
            serving: [serving_a, serving_b],
        }));
    }
    Ok(())
}

fn check_evaluation_pairs(games: &[GameSpec]) -> Result<()> {
    ensure(
        !games.is_empty() && games.len().is_multiple_of(2),
        "complete ordered evaluation pairs required",
    )?;
    let mut frozen = None;
    for pair in games.chunks_exact(2) {
        let [first, second] = pair else { unreachable!("exact pairs") };
        ensure(
            [first, second].iter().all(|game| {
                !game.has_learning_seats()
                    && game.actions["generator"] == super::GROUPED_GENERATOR_V7
            }) && first.policies[0] == second.policies[1]
                && first.policies[1] == second.policies[0]
                && first.server["expected_fingerprint"] == second.server["expected_fingerprint"],
            "evaluation pair differs from its seat swap",
        )?;
        let neural = first.policies.iter()
            .find(|policy| policy.kind == "mlp" && policy.model_version.as_deref() == Some("5"))
            .ok_or_else(|| error("evaluation pair requires a Model5 policy"))?;
        ensure(
            first.policies.iter().any(|policy| matches!(policy.kind.as_str(), "heuristic" | "refresh")),
            "evaluation pair requires a heuristic opponent",
        )?;
        let identity = (&neural.checkpoint, neural.epoch);
        ensure(frozen.is_none_or(|original| original == identity), "evaluation checkpoint differs")?;
        frozen = Some(identity);
    }
    Ok(())
}

impl PlayerRuntime {
    fn submit_inner(&self, mut games: Vec<GameSpec>, submission: Submission) -> Result<()> {
        let prejoin = matches!(submission, Submission::Prejoin);
        let evaluation = matches!(submission, Submission::EvaluationPairs);
        let curriculum = matches!(submission, Submission::CurriculumWave);
        if curriculum {
            ensure(
                self.config.checkpoint_queues && !games.is_empty()
                    && games.iter().all(|game| game.learner_viewers.is_some()),
                "curriculum wave requires checkpoint queues and explicit learner viewers",
            )?;
        }
        // Validate the entire accepted wave before any native game admission.
        let mut incoming = HashSet::new();
        let mut credentials = http::SharedCredentials::new();
        for game in &mut games {
            game.validate(&mut credentials)?;
            if self.config.parallel_window_inference {
                ensure(
                    !game.has_sequence()
                        && (1..=2).all(|viewer| {
                            !game.records_learner(viewer)
                                || game.policies[usize::from(viewer - 1)].model_version.as_deref() == Some("5")
                        }),
                    "parallel window dispatcher requires Model5 on the native learner seat",
                )?;
            } else {
                ensure(
                    !game.has_sequence() || self.config.sequence_inference,
                    "sequence policies require sequence dispatcher and canonical Python Source",
                )?;
                ensure(
                    !self.config.sequence_inference || !game.has_native_learner(),
                    "historical sequence dispatcher requires canonical Python Source",
                )?;
            }
            ensure(
                incoming.insert((game.run.clone(), game.trial.clone(), game.episode.clone())),
                "duplicate planned episode",
            )?;
        }
        let mut life = self.life.lock().unwrap();
        ensure(
            life.accepting && !life.joined && life.prejoin.is_none() && !self.cancel.flag.load(Ordering::Acquire),
            "runtime admission closed",
        )?;
        ensure(
            incoming.iter().all(|k| !life.episodes.contains(k)),
            "planned episode already submitted",
        )?;
        if curriculum {
            let done = self.shared.done.lock().unwrap();
            ensure(
                done.completed == self.shared.submitted.load(Ordering::Acquire)
                    && done.errors.is_empty() && done.evaluation_unstarted.is_none(),
                "preceding native wave has not settled",
            )?;
        }
        let prejoin_owner = prejoin.then(|| -> Result<_> {
            let owner = self.storage.open_actor_journals()?;
            self.storage.with_open_actor_journals(&owner, || owner.require_prejoin_mode())?;
            Ok(owner)
        }).transpose()?;
        let actor_journal = prejoin_owner.is_some() || self.storage.actor_rollout_active();
        let shared_catalog = !credentials.is_empty() && attach_shared_catalog(&mut games);
        if evaluation {
            ensure(
                actor_journal
                    && shared_catalog
                    && self.config.scheduler == "tokio"
                    && self.config.parallel_window_inference
                    && self.config.training_numeric_bytes.is_none()
                    && !life.started,
                "evaluation requires one shared Model5 Journal-only panel",
            )?;
            check_evaluation_pairs(&games)?;
        } else if let Some(generator) = games.iter().find_map(|game| {
            game.actions["generator"].as_str().filter(|g| is_grouped_generator(g))
        }) {
            ensure(
                actor_journal
                    && shared_catalog
                    && self.config.scheduler == "tokio"
                    && self.config.parallel_window_inference
                    && games.len() <= self.config.game_concurrency
                    && games.iter().all(|game| {
                        game.actions["generator"] == generator
                            && game.has_native_learner()
                    }),
                "grouped search requires a shared Model5 actor Journal training wave",
            )?;
        }
        if actor_journal {
            ensure(
                shared_catalog,
                "actor Journal cohort requires one verified shared catalog",
            )?;
            prepare_actor_inputs(&mut games)?;
        }
        let mut journals = if prejoin {
            ensure(
                actor_journal && shared_catalog && self.config.scheduler == "tokio"
                    && self.config.parallel_window_inference && !games.is_empty()
                    && games.len() <= self.config.game_concurrency
                    && games.iter().all(|game| {
                        game.actions["generator"] == super::GROUPED_GENERATOR_V7
                            && game.has_native_learner()
                    }),
                "prejoin requires a shared grouped v7 actor Journal wave",
            )?;
            None
        } else if evaluation {
            let owner = self.storage.open_actor_journals()?;
            Some(self.storage.with_open_actor_journals(&owner, || {
                owner.claim_evaluation(&games)
            })?.into_iter())
        } else {
            let journals = if curriculum {
                self.storage.claim_curriculum_actor_journals(&games)
            } else {
                self.storage.claim_actor_journals(&games)
            }?.map(Vec::into_iter);
            ensure(
                journals.is_some() == actor_journal,
                "actor Journal ownership changed during submission",
            )?;
            journals
        };
        if !life.started {
            if let Err(e) = self.launch(&mut life) {
                self.cancel.cancel();
                self.storage.close(e.clone());
                self.dispatcher.close(e.clone());
                return Err(e);
            }
            life.started = true;
        }
        if !shared_catalog && self.storage.native_rollout_active() {
            attach_pair_catalogs(&mut games);
        }
        let mut prejoin_wave = prejoin_owner.map(|owner| PrejoinWave {
            owner,
            games: games.clone(),
            assignments: Vec::with_capacity(games.len()),
            join_release: watch::channel(false).0,
            deadline: games.iter().fold(f64::MAX, |deadline, game| deadline.min(game.deadline)),
        });
        let mut games = games.into_iter();
        while let Some(game) = games.next() {
            let worker = if self.config.scheduler == "fixed" {
                life.next % self.config.player_worker_threads
            } else {
                0
            };
            life.next += 1;
            let mut schedule = |game: GameSpec| {
                life.episodes.insert((game.run.clone(), game.trial.clone(), game.episode.clone()));
                self.shared.submitted.fetch_add(1, Ordering::AcqRel);
                ScheduledGame {
                    spec: game,
                    journal: journals.as_mut().map(|items| items.next().expect("exact actor Journal cohort")),
                    prejoin: prejoin_wave.as_mut().map(|wave| {
                        let (assign, receive) = oneshot::channel();
                        wave.assignments.push(assign);
                        game::PrejoinAdmission::new(receive, wave.join_release.subscribe())
                    }),
                }
            };
            let first = schedule(game);
            let work = if evaluation {
                let second = schedule(games.next().expect("validated evaluation pair"));
                ScheduledWork::EvaluationPair(Box::new([first, second]))
            } else {
                ScheduledWork::Game(first)
            };
            life.senders[worker].send(work).map_err(|_| error("native scheduler receiver closed"))?;
        }
        life.prejoin = prejoin_wave;
        Ok(())
    }

    fn activate_prejoin(&self) -> Result<()> {
        let mut life = self.life.lock().unwrap();
        ensure(life.accepting && !life.joined && !self.cancel.is_cancelled(), "prejoin admission closed")?;
        let wave = life.prejoin.take().ok_or_else(|| error("prejoin wave is absent"))?;
        wave.activate(&self.storage, &self.cancel)
    }

    fn abort_unopened_prejoin(&self, life: &mut Lifecycle) {
        if let Some(wave) = life.prejoin.take() {
            self.cancel.cancel();
            self.storage.close(Error::Cancelled);
            drop(wave);
        }
    }

    fn launch(&self, life: &mut Lifecycle) -> Result<()> {
        let client = http::client()?;
        let slots = Arc::new(Semaphore::new(self.config.game_concurrency));
        let count = if self.config.scheduler == "fixed" {
            self.config.player_worker_threads
        } else {
            1
        };
        for worker in 0..count {
            let (tx, mut rx) = mpsc::unbounded_channel();
            life.senders.push(tx);
            let client = client.clone();
            let dispatcher = self.dispatcher.clone();
            let storage = self.storage.clone();
            let cancel = self.cancel.clone();
            let shared = self.shared.clone();
            let slots = slots.clone();
            let config = self.config.clone();
            let thread=std::thread::Builder::new().name(format!("gf-player-{}-{worker}",config.scheduler)).spawn(move||{
                let mut retirement=WorkerRetirement{shared:shared.clone(),cancel:cancel.clone(),storage:storage.clone(),dispatcher:dispatcher.clone(),arrived:false};
                let mut builder=if config.scheduler=="fixed"{tokio::runtime::Builder::new_current_thread()}else{let mut b=tokio::runtime::Builder::new_multi_thread();b.worker_threads(config.player_worker_threads);b.thread_name("gf-player-tokio");b};
                let runtime=match builder.enable_all().build(){Ok(v)=>v,Err(e)=>{shared.failed(format!("Tokio startup: {e}"));cancel.cancel();storage.close(Error::Io(e.to_string()));dispatcher.close(Error::Io(e.to_string()));return;}};
                let local=tokio::task::LocalSet::new();
                let runtime_handle=runtime.handle().clone();
                // Fixed tasks are never Send-spawned; one worker owns each game
                // forever. Both paths call exactly game::run, including all waits.
                local.block_on(&runtime,async move {
                    let mut tasks=tokio::task::JoinSet::new();
                    loop {
                        tokio::select! {
                            item=rx.recv()=>match item {
                                Some(work) => {
                                    let client = client.clone();
                                    let dispatcher = dispatcher.clone();
                                    let storage = storage.clone();
                                    let cancel = cancel.clone();
                                    let shared = shared.clone();
                                    let slots = slots.clone();
                                    let job = async move {
                                        match work {
                                            ScheduledWork::Game(ScheduledGame { spec, journal, prejoin }) => {
                                                let _permit = tokio::select! {
                                                    biased;
                                                    _ = cancel.wait() => None,
                                                    permit = slots.acquire_owned() => permit.ok(),
                                                };
                                                // Preserve the original cancellation report behavior
                                                // for the ordinary single-game queue.
                                                let key = (spec.run.clone(), spec.trial.clone(), spec.episode.clone());
                                                if _permit.is_some() {
                                                    dispatcher.metrics.game_lifecycle(&spec.episode, "admitted_ns");
                                                }
                                                let report = game::run(spec, client, dispatcher, storage, cancel, journal, prejoin).await;
                                                shared.finish(key, report);
                                            }
                                            ScheduledWork::EvaluationPair(pair) => {
                                                let mut unstarted = 2;
                                                let play = |ScheduledGame { spec, journal, prejoin }| {
                                                    unstarted -= 1;
                                                    let client = client.clone();
                                                    let dispatcher = dispatcher.clone();
                                                    let storage = storage.clone();
                                                    let cancel = cancel.clone();
                                                    let shared = shared.clone();
                                                    async move {
                                                        let key = (spec.run.clone(), spec.trial.clone(), spec.episode.clone());
                                                        let report = game::run(spec, client, dispatcher, storage, cancel, journal, prejoin).await;
                                                        let accepted = report.evaluation_seat_accepted();
                                                        if !accepted {
                                                            shared.evaluation_stopped(0);
                                                        }
                                                        shared.finish(key, report);
                                                        accepted
                                                    }
                                                };
                                                if let Err(failure) = run_evaluation_pair(slots, &cancel, *pair, play).await {
                                                    // Skipped games have no terminal record. Closing the
                                                    // original mailbox wakes the drain immediately.
                                                    storage.close(failure.clone());
                                                    shared.evaluation_stopped(unstarted);
                                                }
                                            }
                                        }
                                    };
                                    if config.scheduler=="fixed"{tasks.spawn_local(job);}else{tasks.spawn_on(job,&runtime_handle);}
                                },None=>break,
                            },
                            done=tasks.join_next(),if !tasks.is_empty()=>{if let Some(Err(e))=done{shared.failed(format!("game task failed: {e}"));cancel.cancel();storage.close(error("game task failed"));dispatcher.close(error("game task failed"));}},
                        }
                    }
                    while let Some(result)=tasks.join_next().await{if let Err(e)=result{shared.failed(format!("game task failed: {e}"));cancel.cancel();storage.close(error("game task failed"));dispatcher.close(error("game task failed"));}}
                    // An idle B worker keeps driving shared reqwest connections and
                    // timers until all original worker receivers/tasks have ended.
                    retirement.arrive();
                    shared.global_worker_end().await;
                });
            }).map_err(Error::from)?;
            life.threads.push(thread);
            self.shared.worker_target.fetch_add(1, Ordering::AcqRel);
        }
        Ok(())
    }
    fn join_inner(&self) -> Result<Vec<u8>> {
        let threads = {
            let mut life = self.life.lock().unwrap();
            life.accepting = false;
            self.abort_unopened_prejoin(&mut life);
            life.senders.clear();
            std::mem::take(&mut life.threads)
        };
        for thread in threads {
            if thread.join().is_err() {
                self.shared.failed("original player thread panicked".into());
            }
        }
        let mut life = self.life.lock().unwrap();
        life.joined = true;
        self.storage.close(Error::Closed);
        self.dispatcher.close(Error::Closed);
        let done = self.shared.done.lock().unwrap();
        ensure(
            done.errors.is_empty(),
            &format!("native runtime failure: {:?}", done.errors),
        )?;
        ensure(
            done.completed + done.evaluation_unstarted.unwrap_or(0)
                == self.shared.submitted.load(Ordering::Acquire),
            "native runtime missing original game completion",
        )?;
        let mut report = serde_json::json!({
            "joined":true,"games":done.reports,
            "player_threads":if life.started{self.config.player_worker_threads}else{0},
            "control_threads":if life.started&&self.config.scheduler=="tokio"{1}else{0},
            "io_threads":0,"native_batcher_threads":0,"python_service_threads":"host-reported",
            "torch_threads":"host-reported","retained_capture_bytes":self.storage.used()
        });
        if let Some(unstarted) = done.evaluation_unstarted {
            report["evaluation_unstarted_games"] = unstarted.into();
        }
        let result = serde_json::to_vec(&report).map_err(|e| error(e.to_string()))?;
        self.storage.close(Error::Closed);
        self.dispatcher.close(Error::Closed);
        Ok(result)
    }
}
#[pymethods]
impl PlayerRuntime {
    #[new]
    fn new(encoded: &[u8]) -> PyResult<Self> {
        let config: RuntimeConfig = serde_json::from_slice(encoded)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        ensure(
            ["tokio", "fixed"].contains(&config.scheduler.as_str())
                && config.player_worker_threads > 0
                && config.game_concurrency > 0
                && config.training_numeric_bytes != Some(0),
            "invalid native scheduler geometry",
        )
        .map_err(crate::python_error)?;
        ensure(
            !config.parallel_window_inference || config.sequence_inference,
            "parallel window requires the sequence dispatcher",
        )
        .map_err(crate::python_error)?;
        let dispatcher = Dispatcher::configured(
            config.game_concurrency,
            config.max_batch_size,
            config.formation_wait_ms,
            config.runtime_identity.clone(),
            config.sequence_inference,
            config.checkpoint_queues,
        )
        .map_err(crate::python_error)?;
        let storage = Mailbox::new_with_training_limit(config.storage_bytes, config.storage_queue,
            config.training_numeric_bytes.unwrap_or(config.storage_bytes), dispatcher.metrics.clone())
            .map_err(crate::python_error)?;
        Ok(Self {
            config,
            dispatcher,
            storage,
            cancel: Arc::new(Cancellation::default()),
            shared: Arc::new(Shared {
                done: Mutex::new(Completion {
                    reports: vec![],
                    report_keys: HashMap::new(),
                    completed: 0,
                    evaluation_unstarted: None,
                    errors: vec![],
                }),
                wake: Condvar::new(),
                worker_done: AtomicUsize::new(0),
                worker_target: AtomicUsize::new(0),
                worker_wake: tokio::sync::Notify::new(),
                submitted: AtomicUsize::new(0),
            }),
            life: Mutex::new(Lifecycle {
                senders: vec![],
                threads: vec![],
                started: false,
                accepting: true,
                joined: false,
                next: 0,
                episodes: HashSet::new(),
                prejoin: None,
            }),
        })
    }
    #[getter]
    fn dispatcher(&self) -> PlayerInferenceDispatcher {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        PlayerInferenceDispatcher::from_core(self.dispatcher.clone())
    }
    fn start(&self, py: Python<'_>, encoded: &[u8]) -> PyResult<()> {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        let games: Vec<GameSpec> = serde_json::from_slice(encoded)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        py.detach(|| self.submit_inner(games, Submission::Games))
            .map_err(crate::python_error)
    }

    fn _start_evaluation_pairs(&self, py: Python<'_>, encoded: &[u8]) -> PyResult<()> {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        let pairs: Vec<[GameSpec; 2]> = serde_json::from_slice(encoded)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        py.detach(|| self.submit_inner(pairs.into_iter().flatten().collect(), Submission::EvaluationPairs))
            .map_err(crate::python_error)
    }

    fn _start_curriculum_wave(&self, py: Python<'_>, encoded: &[u8]) -> PyResult<()> {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        let games: Vec<GameSpec> = serde_json::from_slice(encoded)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        py.detach(|| self.submit_inner(games, Submission::CurriculumWave))
            .map_err(crate::python_error)
    }

    fn _start_prejoin(&self, py: Python<'_>, encoded: &[u8]) -> PyResult<()> {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        let games: Vec<GameSpec> = serde_json::from_slice(encoded)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        py.detach(|| self.submit_inner(games, Submission::Prejoin)).map_err(crate::python_error)
    }

    fn _activate_prejoin(&self, py: Python<'_>) -> PyResult<()> {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        py.detach(|| self.activate_prejoin().inspect_err(|failure| {
            self.cancel.cancel();
            self.storage.close(failure.clone());
        })).map_err(crate::python_error)
    }

    fn next_storage(&self, py: Python<'_>, deadline: f64) -> PyResult<StorageBundle> {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        let record = py
            .detach(|| {
                let record = self.storage.next_generic(deadline)?;
                record.discard_action_capture();
                Ok(record)
            })
            .map_err(crate::python_error)?;
        Ok(StorageBundle { record })
    }
    #[pyo3(signature=(bundle, failure=None))]
    fn storage_ack(&self, bundle: &StorageBundle, failure: Option<String>) -> PyResult<()> {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        self.storage
            .ack(&bundle.record, failure)
            .map_err(crate::python_error)
    }
    #[pyo3(signature = (workspace_bytes, *, actor_owned = false, evaluation = false))]
    fn _rollout_writer(
        &self,
        workspace_bytes: usize,
        actor_owned: bool,
        evaluation: bool,
    ) -> PyResult<super::game::storage::rollout::RolloutWriter> {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        use super::game::storage::rollout::RolloutWriter;
        if evaluation {
            ensure(actor_owned, "evaluation requires the actor-owned Journal writer")
                .map_err(crate::python_error)?;
            return RolloutWriter::with_journal_only_actors(
                self.storage.clone(), workspace_bytes, self.config.player_worker_threads,
            ).map_err(crate::python_error);
        }
        RolloutWriter::with_actor_journals(
            self.storage.clone(),
            workspace_bytes,
            self.config.player_worker_threads,
            actor_owned,
        )
        .map_err(crate::python_error)
    }
    fn recording_account(&self) -> RecordingAccount {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        self.storage.account()
    }
    fn storage_bytes(&self) -> usize {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        self.storage.used()
    }
    fn wait(&self, py: Python<'_>, deadline: f64) -> PyResult<()> {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        py.detach(|| -> Result<()> {
            wait_duration(deadline)?;
            let mut done = self.shared.done.lock().unwrap();
            while done.completed < self.shared.submitted.load(Ordering::Acquire) {
                if !done.errors.is_empty() {
                    return Err(error(format!("native game task failed: {:?}", done.errors)));
                }
                ensure(done.evaluation_unstarted.is_none(), "native evaluation panel interrupted")?;
                if monotonic() >= deadline {
                    return Err(Error::Deadline);
                }
                done = self
                    .shared
                    .wake
                    .wait_timeout(done, wait_duration(deadline)?)
                    .unwrap()
                    .0;
            }
            ensure(done.evaluation_unstarted.is_none(), "native evaluation panel interrupted")

        })
        .map_err(crate::python_error)
    }
    fn completed_reports<'py>(&self, py: Python<'py>, keys: Vec<(String, String, String)>)
        -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        let encoded = py.detach(|| -> Result<Vec<u8>> {
            let unique: HashSet<_> = keys.iter().collect();
            ensure(unique.len() == keys.len(), "duplicate completed-report key")?;
            let life = self.life.lock().unwrap();
            ensure(keys.iter().all(|key| life.episodes.contains(key)),
                "unissued completed-report key")?;
            let done = self.shared.done.lock().unwrap();
            let mut rows = Vec::with_capacity(keys.len());
            for key in &keys {
                let ordinal = done.report_keys.get(key)
                    .ok_or_else(|| error("incomplete completed-report key"))?;
                rows.push(serde_json::json!({"run":key.0,"trial":key.1,
                    "episode":key.2,"report":done.reports[*ordinal]}));
            }
            serde_json::to_vec(&rows).map_err(|e| error(e.to_string()))
        }).map_err(crate::python_error)?;
        Ok(pyo3::types::PyBytes::new(py, &encoded))
    }
    fn quiesce(&self) {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        let mut life = self.life.lock().unwrap();
        life.accepting = false;
        self.abort_unopened_prejoin(&mut life);
        life.senders.clear();
    }
    fn cancel(&self, reason: String) {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        self.cancel.cancel();
        self.storage.close(error(reason)); /* Retire actual games; keep exported service leases until original submit/close. */
        drop(self.life.lock().unwrap().prejoin.take());
    }
    fn cancel_inference(&self, reason: String) -> PyResult<()> {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        ensure(self.config.sequence_inference, "sequence inference cancellation required")
            .map_err(crate::python_error)?;
        self.cancel.cancel();
        self.abort_unopened_prejoin(&mut self.life.lock().unwrap());
        self.dispatcher.close(error(reason));
        // A failed sequence release still owns the original terminal handoff.
        // Scheduler cancellation prevents a waiting or future replacement game.
        Ok(())
    }
    fn join<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        let report = py
            .detach(|| self.join_inner())
            .map_err(crate::python_error)?;
        Ok(pyo3::types::PyBytes::new(py, &report))
    }
    fn measurement_begin(&self, encoded: &[u8]) -> PyResult<()> {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        let scope: serde_json::Value = serde_json::from_slice(encoded)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let _life = self.life.lock().unwrap();
        let done = self.shared.done.lock().unwrap();
        ensure(done.completed == self.shared.submitted.load(Ordering::Acquire)
            && done.errors.is_empty() && self.dispatcher.measurement_quiet()
            && self.storage.measurement_quiet(), "measurement requires positively quiescent wave/request/producer/storage boundary")
            .map_err(crate::python_error)?;
        self.dispatcher.metrics.begin(scope, super::metrics::monotonic_ns()).map_err(crate::python_error)?;
        self.dispatcher.metrics.increment("pyo3_other", 1);
        Ok(())
    }
    #[pyo3(signature=(encoded, complete=true))]
    fn measurement_end<'py>(&self, py: Python<'py>, encoded: &[u8], complete: bool) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        self.dispatcher.metrics.increment("pyo3_other", 1);
        let scope: serde_json::Value = serde_json::from_slice(encoded)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let _life = self.life.lock().unwrap();
        let done = self.shared.done.lock().unwrap();
        let quiet = (done.completed == self.shared.submitted.load(Ordering::Acquire) || (!complete && _life.joined))
            && (!complete || done.errors.is_empty() && done.evaluation_unstarted.is_none())
            && self.dispatcher.measurement_quiet()
            && self.storage.measurement_quiet() && (complete || _life.joined);
        ensure(quiet, "measurement requires positively quiescent wave/request/producer/storage boundary").map_err(crate::python_error)?;
        let data = self.dispatcher.metrics.end_scope(&scope, super::metrics::monotonic_ns(), complete).map_err(crate::python_error)?;
        Ok(pyo3::types::PyBytes::new(py, &serde_json::to_vec(&data).unwrap()))
    }

}
impl Drop for PlayerRuntime {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.storage.close(Error::Closed);
        self.dispatcher.close(Error::Closed);
        self.life.lock().unwrap().senders.clear(); /* Explicit join alone proves original thread completion. */
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prejoin_wave(earliest_deadline: Option<f64>) -> (
        Arc<Mailbox>, game::storage::rollout::RolloutWriter, PrejoinWave,
        [oneshot::Receiver<ActorJournal>; 2], watch::Receiver<bool>,
    ) {
        let (mailbox, rollout, games) =
            game::storage::rollout::registered_prejoin_wave_fixture(earliest_deadline);
        let (join_release, gate) = watch::channel(false);
        let (first, first_journal) = oneshot::channel();
        let (second, second_journal) = oneshot::channel();
        let deadline = games[0].deadline.min(games[1].deadline);
        let wave = PrejoinWave {
            owner: mailbox.open_actor_journals().unwrap(),
            games,
            assignments: vec![first, second],
            join_release,
            deadline,
        };
        (mailbox, rollout, wave, [first_journal, second_journal], gate)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn evaluation_pairs_keep_one_slot_until_both_seats_finish() {
        let slots = Arc::new(Semaphore::new(1));
        let cancel = Cancellation::default();
        let events = Mutex::new(Vec::new());
        let play = |seat| {
            events.lock().unwrap().push(seat);
            async { tokio::task::yield_now().await; true }
        };
        let (first, second) = tokio::join!(
            run_evaluation_pair(slots.clone(), &cancel, [1, 2], play),
            run_evaluation_pair(slots, &cancel, [3, 4], play),
        );
        first.unwrap();
        second.unwrap();
        assert_eq!(events.into_inner().unwrap(), [1, 2, 3, 4]);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn evaluation_pair_failure_skips_the_swap_and_queued_replacements() {
        let slots = Arc::new(Semaphore::new(1));
        let cancel = Cancellation::default();
        let events = Mutex::new(Vec::new());
        let play = |seat| {
            events.lock().unwrap().push(seat);
            async { tokio::task::yield_now().await; false }
        };
        let (first, second) = tokio::join!(
            run_evaluation_pair(slots.clone(), &cancel, [1, 2], play),
            run_evaluation_pair(slots, &cancel, [3, 4], play),
        );
        assert!(first.is_err() && second.is_err());
        assert!(cancel.is_cancelled());
        assert_eq!(events.into_inner().unwrap(), [1]);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn evaluation_cancellation_after_an_accepted_first_seat_skips_its_swap() {
        let cancel = Cancellation::default();
        let events = Mutex::new(Vec::new());
        let play = |seat| {
            events.lock().unwrap().push(seat);
            cancel.cancel();
            std::future::ready(true)
        };
        assert!(matches!(
            run_evaluation_pair(Arc::new(Semaphore::new(1)), &cancel, [1, 2], play).await,
            Err(Error::Cancelled)
        ));
        assert_eq!(events.into_inner().unwrap(), [1]);
    }

    #[test]
    fn interrupted_eval_can_prove_retirement_without_inventing_results() {
        let config = serde_json::json!({
            "scheduler":"tokio", "player_worker_threads":1, "game_concurrency":1,
            "max_batch_size":1, "formation_wait_ms":0, "storage_bytes":1024,
            "storage_queue":1, "runtime_identity":"test",
            "sequence_inference":true, "parallel_window_inference":true,
        });
        let with_two_submissions = || {
            let runtime = PlayerRuntime::new(&serde_json::to_vec(&config).unwrap()).unwrap();
            runtime.shared.submitted.store(2, Ordering::Release);
            runtime
        };
        assert!(with_two_submissions().join_inner().is_err(), "absence of reports alone proves nothing");
        let runtime = with_two_submissions();
        runtime.shared.evaluation_stopped(2);
        let joined: serde_json::Value = serde_json::from_slice(&runtime.join_inner().unwrap()).unwrap();
        assert_eq!(joined["joined"], true);
        assert_eq!(joined["evaluation_unstarted_games"], 2);
        assert_eq!(joined["games"], serde_json::json!([]));
    }

    #[test]
    fn a_later_mismatched_journal_prevents_all_assignments_and_join() {
        let (mailbox, _rollout, mut wave, [mut first, mut second], gate) = prejoin_wave(None);
        wave.games[1].rules["unexpected"] = true.into();
        assert!(wave.activate(&mailbox, &Cancellation::default()).unwrap_err()
            .to_string().contains("registered context differs"));
        assert!(matches!(first.try_recv(), Err(oneshot::error::TryRecvError::Closed)));
        assert!(matches!(second.try_recv(), Err(oneshot::error::TryRecvError::Closed)));
        assert!(!*gate.borrow());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_failed_assignment_keeps_even_the_assigned_actor_out_of_join() {
        let (mailbox, _rollout, wave, [first, second], gate) = prejoin_wave(None);
        let deadline = wave.deadline;
        drop(second);
        assert!(wave.activate(&mailbox, &Cancellation::default()).unwrap_err()
            .to_string().contains("ended before Journal assignment"));
        assert!(!*gate.borrow());
        let admission = game::PrejoinAdmission::new(first, gate);
        assert!(matches!(admission.wait(deadline).await, Err(Error::Cancelled)));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn all_assigned_actors_can_use_the_gate_after_its_sender_is_gone() {
        let (mailbox, _rollout, wave, journals, gate) = prejoin_wave(None);
        let deadline = wave.deadline;
        wave.activate(&mailbox, &Cancellation::default()).unwrap();
        assert!(*gate.borrow());
        for journal in journals {
            assert!(game::PrejoinAdmission::new(journal, gate.clone()).wait(deadline).await.is_ok());
        }
    }

    #[test]
    fn cancelled_expired_and_closed_prejoin_waves_cannot_open_join() {
        let (mailbox, _rollout, wave, _journals, gate) = prejoin_wave(None);
        let cancel = Cancellation::default();
        cancel.cancel();
        assert!(matches!(wave.activate(&mailbox, &cancel), Err(Error::Cancelled)));
        assert!(!*gate.borrow());

        let (mailbox, _rollout, wave, _journals, gate) = prejoin_wave(Some(monotonic() - 1.));
        assert!(wave.games[1].deadline > monotonic());
        assert!(matches!(wave.activate(&mailbox, &Cancellation::default()), Err(Error::Deadline)));
        assert!(!*gate.borrow());

        let (mailbox, _rollout, wave, _journals, gate) = prejoin_wave(None);
        mailbox.close(Error::Cancelled);
        assert!(matches!(wave.activate(&mailbox, &Cancellation::default()), Err(Error::Cancelled)));
        assert!(!*gate.borrow());
    }

    fn catalog_test_game() -> GameSpec {
        serde_json::from_value(serde_json::json!({
            "episode": "episode", "run": "run", "trial": "trial",
            "server": {"base_url": "http://127.0.0.1:9999", "startup_info": {"server_instance_id": "owned"}},
            "runtime_evidence": {"executed": {"pid": 42, "start_time": 123}},
            "actions": {}, "rules": {}, "numeric_costs": {},
            "policies": [{"kind": "random", "seed": 1}, {"kind": "random", "seed": 2}],
            "max_decisions": 4, "deadline": 1., "cleanup_deadline": 2.,
        })).unwrap()
    }

    #[test]
    fn curriculum_scheduler_requires_opt_in_and_settled_waves_on_the_same_stock_writer() {
        let (_fixture_mailbox, _fixture_writer, mut games) =
            game::storage::rollout::registered_prejoin_wave_fixture(None);
        for game in &mut games {
            game.learner_viewer = None;
            game.learner_viewers = Some(vec![1]);
            game.native_training = Some(false);
            let config = Config::parse(&game.actions, &game.rules).unwrap();
            let binary = config.simulator_binary_sha256();
            game.runtime_evidence = serde_json::json!({
                "schema_version":2,
                "action_contract":config.action_contract,
                "source":{"dirty":false,"revision":config.action_contract["simulator_revision"]},
                "build":{"spec_inventory_sha256":config.action_contract["spec_inventory_sha256"]},
                "binary":{"sha256":binary},"executed":{"pid":1,"sha256":binary},
            });
            game.server = serde_json::json!({
                "base_url":"http://127.0.0.1:9999","expected_fingerprint":"frozen",
                "expected_effective":{},"startup_info":{},"request_seconds":1.,
            });
        }
        let make_runtime = |checkpoint_queues| {
            let config = serde_json::json!({
                "scheduler":"tokio","player_worker_threads":1,"game_concurrency":1,
                "max_batch_size":1,"formation_wait_ms":0,"storage_bytes":8 << 20,
                "storage_queue":1,"runtime_identity":"test","checkpoint_queues":checkpoint_queues,
            });
            PlayerRuntime::new(&serde_json::to_vec(&config).unwrap()).unwrap()
        };
        let [first, second] = &games[..] else { panic!("two fixture games") };
        let mode = Submission::CurriculumWave;
        assert!(make_runtime(false).submit_inner(vec![first.clone()], mode).is_err());
        let runtime = make_runtime(true);
        assert!(runtime.submit_inner(vec![], mode).is_err());
        let mut legacy = first.clone();
        legacy.learner_viewers = None;
        legacy.learner_viewer = Some(1);
        legacy.native_training = None;
        assert!(runtime.submit_inner(vec![legacy], mode).is_err());

        let writer = game::storage::rollout::RolloutWriter::with_actor_journals(
            runtime.storage.clone(), 64 << 20, 1, false,
        ).unwrap();
        let (send, mut receive) = mpsc::unbounded_channel();
        {
            let mut life = runtime.life.lock().unwrap();
            life.started = true;
            life.senders.push(send);
        }
        let next_game = |receive: &mut mpsc::UnboundedReceiver<_>| {
            let ScheduledWork::Game(work) = receive.try_recv().unwrap() else { panic!("training game") };
            assert!(work.journal.is_none() && work.prejoin.is_none());
            work.spec.episode
        };
        runtime.submit_inner(vec![first.clone()], mode).unwrap();
        assert_eq!(next_game(&mut receive), first.episode);
        let failure = runtime.submit_inner(vec![second.clone()], mode).unwrap_err();
        assert!(failure.to_string().contains("preceding native wave has not settled"));
        assert!(receive.try_recv().is_err());
        assert_eq!(runtime.shared.submitted.load(Ordering::Acquire), 1);
        runtime.shared.done.lock().unwrap().completed = 1;
        assert!(runtime.submit_inner(vec![first.clone()], mode).is_err());
        runtime.submit_inner(vec![second.clone()], mode).unwrap();
        assert_eq!(next_game(&mut receive), second.episode);
        assert_eq!(runtime.shared.submitted.load(Ordering::Acquire), 2);
        assert!(runtime.storage.native_rollout_active());
        drop(writer);
    }

    #[test]
    fn evaluation_admission_binds_swapped_roles_and_one_frozen_checkpoint() {
        let mut first = catalog_test_game();
        first.actions["generator"] = super::super::GROUPED_GENERATOR_V7.into();
        first.server["expected_fingerprint"] = "same-pair-seed".into();
        first.policies = serde_json::from_value(serde_json::json!([
            {"kind":"mlp","model_version":"5","checkpoint":"first-model","seed":17},
            {"kind":"refresh","seed":59}
        ])).unwrap();
        let mut second = first.clone();
        second.episode = "second".into();
        second.policies.swap(0, 1);
        assert!(check_evaluation_pairs(&[first.clone(), second.clone()]).is_ok());
        second.policies[0].seed = 60;
        assert!(check_evaluation_pairs(&[first.clone(), second.clone()]).is_err());
        second.policies[0].seed = 59;
        second.learner_viewer = Some(2);
        assert!(check_evaluation_pairs(&[first.clone(), second.clone()]).is_err());
        second.learner_viewer = None;
        let mut other = [first.clone(), second.clone()];
        other[0].policies[0].epoch = 1;
        other[1].policies[1].epoch = 1;
        let mut panel = vec![first, second];
        panel.extend(other);
        assert!(check_evaluation_pairs(&panel).is_err());
    }

    #[test]
    fn catalog_sharing_requires_the_same_planned_server_and_execution() {
        let first = catalog_test_game();
        let mut different = first.clone();
        different.runtime_evidence["executed"]["start_time"] = 456.into();
        let mut games = [first.clone(), different.clone(), different.clone(), first.clone()];
        attach_pair_catalogs(&mut games);
        assert!(games[0].shared_catalog.is_none());
        assert!(games[3].shared_catalog.is_none());
        assert!(Arc::ptr_eq(games[1].shared_catalog.as_ref().unwrap(), games[2].shared_catalog.as_ref().unwrap()));
        let mut other_batch = [different.clone(), different];
        attach_pair_catalogs(&mut other_batch);
        assert!(!Arc::ptr_eq(games[1].shared_catalog.as_ref().unwrap(), other_batch[0].shared_catalog.as_ref().unwrap()));
        let mut other_trial = first.clone();
        other_trial.trial = "different-trial".into();
        let mut other_server = first.clone();
        other_server.server["startup_info"]["server_instance_id"] = "other".into();
        for different in [other_trial, other_server] {
            let mut games = [first.clone(), different];
            attach_pair_catalogs(&mut games);
            assert!(games.iter().all(|game| game.shared_catalog.is_none()));
        }
    }

    #[test]
    fn shared_catalog_is_bound_to_one_attested_server_across_distinct_slots() {
        let mut first = catalog_test_game();
        first.server["shared"] = serde_json::json!({"slot_id":"first","token_path":"/private/token"});
        let mut second = first.clone();
        second.server["shared"]["slot_id"] = "second".into();
        let mut games = [first.clone(), second.clone()];
        assert!(attach_shared_catalog(&mut games));
        assert!(Arc::ptr_eq(games[0].shared_catalog.as_ref().unwrap(),
                           games[1].shared_catalog.as_ref().unwrap()));

        second.server["startup_info"]["server_instance_id"] = "other".into();
        let mut games = [first, second];
        assert!(!attach_shared_catalog(&mut games));
        assert!(games.iter().all(|game| game.shared_catalog.is_none()));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn failed_original_worker_wakes_surviving_shutdown_gate() {
        let shared = Arc::new(Shared {
            done: Mutex::new(Completion {
                reports: vec![],
                report_keys: HashMap::new(),
                completed: 0,
                evaluation_unstarted: None,
                errors: vec![],
            }),
            wake: Condvar::new(),
            worker_done: AtomicUsize::new(0),
            worker_target: AtomicUsize::new(2),
            worker_wake: tokio::sync::Notify::new(),
            submitted: AtomicUsize::new(0),
        });
        let cancel = Arc::new(Cancellation::default());
        let storage = Mailbox::new(1024, 1).unwrap();
        let dispatcher = Dispatcher::new(1, 1, 0., "test".into()).unwrap();
        let mut normal = WorkerRetirement {
            shared: shared.clone(),
            cancel: cancel.clone(),
            storage: storage.clone(),
            dispatcher: dispatcher.clone(),
            arrived: false,
        };
        let failed = WorkerRetirement {
            shared: shared.clone(),
            cancel: cancel.clone(),
            storage: storage.clone(),
            dispatcher: dispatcher.clone(),
            arrived: false,
        };
        normal.arrive();
        let own = shared.clone();
        let waiter = tokio::spawn(async move {
            own.global_worker_end().await;
        });
        tokio::task::yield_now().await;
        assert!(!waiter.is_finished());
        drop(failed);
        tokio::time::timeout(std::time::Duration::from_secs(1), waiter)
            .await
            .unwrap()
            .unwrap();
        assert!(cancel.flag.load(Ordering::Acquire));
        assert_eq!(shared.done.lock().unwrap().errors.len(), 1);
        assert!(dispatcher.next_batch(monotonic() + 1.).is_err());
        assert!(storage.next(monotonic() + 1.).is_err());
    }
}
