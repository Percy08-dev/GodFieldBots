//! One bounded formation owner shared by the later game actors and Python service.
use super::{
    ensure, error,
    numeric::ServingRow,
    requests::{
        Answer, Identity, Participant, Promise, RequestHandle, Response, checked_duration,
        wait_duration,
    },
};
use crate::{
    budget::monotonic,
    error::{Error, Result},
};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Condvar, Mutex},
};

type ParticipantKey = (String, String, String, u8);
type GameKey = (String, String, String);
pub enum Work {
    Batch(Batch),
    Retirement(u64, GameKey),
}
#[derive(PartialEq)]
enum TicketState {
    Queued,
    Exported,
    Acknowledged,
}
#[derive(Default)]
struct Retirements {
    next: u64,
    queue: VecDeque<(u64, GameKey)>,
    tickets: HashMap<u64, (f64, TicketState)>,
}
pub struct DispatchRow {
    pub identity: Identity,
    pub inputs: ServingRow,
    pub sampling_seed: u64,
    pub rng_state: Option<Vec<u8>>,
}
pub struct Batch {
    pub id: u64,
    pub rows: Vec<DispatchRow>,
    pub runtime: String,
}
struct Pending {
    identity: Identity,
    inputs: Option<ServingRow>,
    candidates: usize,
    received: f64,
    retired: Option<Error>,
    batch: Option<u64>,
    handle: RequestHandle,
}
#[derive(Default)]
struct FormationQueue {
    tokens: VecDeque<u64>,
    deadline: Option<f64>,
}

struct RequestQueues {
    partitioned: bool,
    lanes: Vec<FormationQueue>,
}
impl RequestQueues {
    fn new(partitioned: bool) -> Self {
        Self { partitioned, lanes: vec![FormationQueue::default()] }
    }

    fn push(&mut self, token: u64, pending: &HashMap<u64, Pending>, wait: f64) -> usize {
        let request = &pending[&token];
        let index = if self.partitioned {
            let id = &request.identity;
            let matching = self.lanes.iter().position(|lane| lane.tokens.front().is_some_and(|k| {
                let head = &pending[k].identity;
                head.epoch == id.epoch && head.checkpoint == id.checkpoint
                    && head.run == id.run && head.trial == id.trial
            }));
            matching.or_else(|| self.lanes.iter().position(|lane| lane.tokens.is_empty()))
                .unwrap_or(self.lanes.len())
        } else {
            0
        };
        if index == self.lanes.len() {
            self.lanes.push(FormationQueue::default());
        }
        let lane = &mut self.lanes[index];
        if lane.tokens.is_empty() {
            lane.deadline = Some(request.received + wait);
        }
        lane.tokens.push_back(token);
        lane.tokens.len()
    }

    fn retain_pending(&mut self, pending: &HashMap<u64, Pending>, wait: f64) {
        for lane in &mut self.lanes {
            lane.tokens.retain(|k| pending.contains_key(k));
            if self.partitioned || lane.tokens.is_empty() {
                lane.deadline = lane.tokens.front().map(|k| pending[k].received + wait);
            }
        }
    }

    // The oldest ready head wins. Requests in a sparse version get their own
    // formation deadline even while another version supplies full batches.
    fn ready(&self, max_batch: usize, demand: bool, now: f64) -> Option<usize> {
        // A prefetch exporter normally waits for a full batch while scoring.
        // Once another version is already full, an overdue oldest tail gets
        // the next export even if the scorer never needs to signal demand.
        let serve_tail = demand || (self.partitioned && self.full(max_batch));
        self.lanes.iter().enumerate()
            .filter(|(_, lane)| lane.tokens.len() >= max_batch
                || (serve_tail && lane.deadline.is_some_and(|at| now >= at)))
            .filter_map(|(index, lane)| lane.tokens.front().map(|token| (*token, index)))
            .min().map(|(_, index)| index)
    }

    fn next_deadline(&self, demand: bool, fallback: f64) -> f64 {
        if demand {
            self.lanes.iter().filter_map(|lane| lane.deadline).fold(fallback, f64::min)
        } else {
            fallback
        }
    }

    fn full(&self, width: usize) -> bool {
        self.lanes.iter().any(|lane| lane.tokens.len() >= width)
    }
}

struct State {
    closed: Option<Error>,
    queue: RequestQueues,
    pending: HashMap<u64, Pending>,
    participants: HashMap<ParticipantKey, Participant>,
    producers: HashMap<ParticipantKey, usize>,
    next: u64,
    next_batch: u64,
    forming: bool,
    prefetch_demand: bool,
    retirements: Option<Retirements>,
}
pub struct Dispatcher {
    capacity: usize,
    max_batch: usize,
    wait: f64,
    pub runtime: String,
    pub metrics: Arc<super::metrics::Metrics>,
    sequence: bool,
    state: Mutex<State>,
    wake: Condvar,
    async_wake: tokio::sync::Notify,
}
// Counts real started admission calls, including capacity waits. Dropping an
// async admission future releases its registration without a cleanup callback.
struct Admission<'a> {
    dispatcher: &'a Dispatcher,
    key: ParticipantKey,
}
impl Drop for Admission<'_> {
    fn drop(&mut self) {
        let mut s = self.dispatcher.state.lock().unwrap();
        let count = s
            .producers
            .get_mut(&self.key)
            .expect("registered admission");
        *count -= 1;
        if *count == 0 {
            s.producers.remove(&self.key);
        }
        self.dispatcher.notify();
    }
}
impl Dispatcher {
    pub(super) fn requires_retirement_ack(&self) -> bool {
        self.sequence
    }

    pub fn new(
        capacity: usize,
        max_batch: usize,
        formation_wait_ms: f64,
        runtime: String,
    ) -> Result<Arc<Self>> {
        Self::configured(capacity, max_batch, formation_wait_ms, runtime, false, false)
    }
    pub fn new_sequence(
        capacity: usize,
        max_batch: usize,
        formation_wait_ms: f64,
        runtime: String,
    ) -> Result<Arc<Self>> {
        Self::configured(capacity, max_batch, formation_wait_ms, runtime, true, false)
    }
    pub(super) fn configured(
        capacity: usize,
        max_batch: usize,
        formation_wait_ms: f64,
        runtime: String,
        sequence: bool,
        partitioned: bool,
    ) -> Result<Arc<Self>> {
        ensure(
            capacity > 0
                && max_batch > 0
                && formation_wait_ms.is_finite()
                && formation_wait_ms >= 0.
                && !runtime.is_empty(),
            "invalid inference dispatcher configuration",
        )?;
        checked_duration(formation_wait_ms / 1000.)?;
        Ok(Arc::new(Self {
            metrics: Arc::new(super::metrics::Metrics::default()),
            capacity,
            max_batch,
            wait: formation_wait_ms / 1000.,
            runtime,
            sequence,
            state: Mutex::new(State {
                closed: None,
                queue: RequestQueues::new(partitioned),
                pending: HashMap::new(),
                participants: HashMap::new(),
                producers: HashMap::new(),
                next: 0,
                next_batch: 0,
                forming: false,
                prefetch_demand: false,
                retirements: sequence.then(Retirements::default),
            }),
            wake: Condvar::new(),
            async_wake: tokio::sync::Notify::new(),
        }))
    }
    pub fn measurement_quiet(&self) -> bool {
        let s = self.state.lock().unwrap();
        s.pending.is_empty()
            && s.producers.is_empty()
            && s.retirements.as_ref().is_none_or(|r| r.tickets.is_empty())
    }
    fn notify(&self) {
        self.wake.notify_all();
        self.async_wake.notify_waiters();
    }
    fn register(&self, identity: &Identity) -> Result<Admission<'_>> {
        let mut s = self.state.lock().unwrap();
        if let Some(e) = &s.closed {
            return Err(e.clone());
        }
        let key = identity.participant();
        *s.producers.entry(key.clone()).or_insert(0) += 1;
        Ok(Admission {
            dispatcher: self,
            key,
        })
    }
    fn admit(
        &self,
        s: &mut State,
        identity: &Identity,
        inputs: &mut Option<ServingRow>,
        seed: u64,
    ) -> Result<Option<(u64, RequestHandle)>> {
        if let Some(e) = &s.closed {
            return Err(e.clone());
        }
        let now = monotonic();
        if now >= identity.deadline {
            return Err(Error::Deadline);
        }
        let row = inputs.as_ref().unwrap();
        ensure(
            row.actor == identity.player && row.revision == identity.revision,
            "request own frame identity mismatch",
        )?;
        self.expire(s, now);
        ensure(
            !s.pending
                .values()
                .any(|p| p.identity.game_key() == identity.game_key()),
            "game already has outstanding inference",
        )?;
        let partitioned = s.queue.partitioned;
        let p = s
            .participants
            .entry(identity.participant())
            .or_insert_with(|| Participant {
                checkpoint: partitioned.then(|| identity.checkpoint.clone()),
                epoch: identity.epoch,
                last_request: None,
                seed,
                state: None,
                retired: false,
            });
        if identity.epoch > p.epoch {
            p.checkpoint = partitioned.then(|| identity.checkpoint.clone());
            p.epoch = identity.epoch;
            p.seed = seed;
            p.last_request = None;
            p.state = None;
            p.retired = false;
        }
        ensure(
            p.epoch == identity.epoch && !p.retired && p.seed == seed
                && p.checkpoint.as_ref().is_none_or(|bound| bound == &identity.checkpoint),
            "participant epoch or sampling seed mismatch",
        )?;
        ensure(
            p.last_request.is_none_or(|n| identity.request > n),
            "reused or stale inference request",
        )?;
        if s.pending.len() >= self.capacity {
            return Ok(None);
        }
        s.participants
            .get_mut(&identity.participant())
            .unwrap()
            .last_request = Some(identity.request);
        let token = s.next;
        s.next += 1;
        let handle = Arc::new(Promise::default());
        let row = inputs.take().unwrap();
        s.pending.insert(
            token,
            Pending {
                identity: identity.clone(),
                candidates: row.candidates,
                inputs: Some(row),
                received: now,
                retired: None,
                batch: None,
                handle: handle.clone(),
            },
        );
        let depth = s.queue.push(token, &s.pending, self.wait);
        self.metrics.inference_queue_depth(&identity.checkpoint, partitioned, depth);
        self.notify();
        Ok(Some((token, handle)))
    }
    /// Fixed workers/component callers use the same bounded admission as async actors.
    pub fn enqueue(
        &self,
        identity: Identity,
        inputs: ServingRow,
        seed: u64,
    ) -> Result<(u64, RequestHandle)> {
        identity.validate()?;
        let mut inputs = Some(inputs);
        let _admission = self.register(&identity)?;
        let mut s = self.state.lock().unwrap();
        loop {
            if let Some(answer) = self.admit(&mut s, &identity, &mut inputs, seed)? {
                return Ok(answer);
            }
            let expiry = s
                .pending
                .values()
                .map(|p| p.identity.deadline)
                .filter(|d| *d > monotonic())
                .fold(identity.deadline, f64::min);
            s = self.wake.wait_timeout(s, wait_duration(expiry)?).unwrap().0;
        }
    }
    /// No thread pool, callbacks, Python event loop or second formation window.
    pub async fn enqueue_async(
        &self,
        identity: Identity,
        inputs: ServingRow,
        seed: u64,
    ) -> Result<(u64, RequestHandle)> {
        identity.validate()?;
        let mut inputs = Some(inputs);
        let _admission = self.register(&identity)?;
        loop {
            let notified = self.async_wake.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let expiry = {
                let mut s = self.state.lock().unwrap();
                if let Some(answer) = self.admit(&mut s, &identity, &mut inputs, seed)? {
                    return Ok(answer);
                }
                s.pending
                    .values()
                    .map(|p| p.identity.deadline)
                    .filter(|d| *d > monotonic())
                    .fold(identity.deadline, f64::min)
            };
            let _ = tokio::time::timeout(wait_duration(expiry)?, notified).await;
        }
    }
    fn expire(&self, s: &mut State, now: f64) {
        // Exported work retains its original lease slot/identity until the service
        // settles it. Only queued (unexported) allocation custody can end here.
        s.pending.retain(|_, p| {
            if p.identity.deadline > now {
                return true;
            }
            p.handle.complete(Err(Error::Deadline));
            p.retired.get_or_insert(Error::Deadline);
            p.batch.is_some()
        });
        let State { pending, queue, .. } = &mut *s;
        queue.retain_pending(pending, self.wait);
    }
    pub fn next_batch(&self, deadline: f64) -> Result<Batch> {
        ensure(!self.sequence, "sequence dispatcher requires next_work")?;
        match self.take_work(deadline, false)? {
            Work::Batch(batch) => Ok(batch),
            Work::Retirement(..) => unreachable!("legacy dispatcher has no retirement queue"),
        }
    }
    pub fn next_work(&self, deadline: f64) -> Result<Work> {
        ensure(self.sequence, "next_work requires sequence dispatcher")?;
        self.take_work(deadline, false)
    }
    pub fn prefetch_supported(&self) -> bool {
        self.sequence && self.capacity > self.max_batch
    }
    pub fn set_prefetch_demand(&self, demand: bool) -> Result<()> {
        ensure(self.prefetch_supported(), "prefetch requires spare sequence capacity")?;
        let mut s = self.state.lock().unwrap();
        if s.prefetch_demand != demand {
            s.prefetch_demand = demand;
            self.wake.notify_all();
        }
        Ok(())
    }
    pub fn next_prefetch_work(&self, deadline: f64) -> Result<Work> {
        ensure(self.prefetch_supported(), "prefetch requires spare sequence capacity")?;
        self.take_work(deadline, true)
    }
    fn take_work(&self, deadline: f64, prefetch: bool) -> Result<Work> {
        wait_duration(deadline)?;
        let mut s = self.state.lock().unwrap();
        ensure(!s.forming, "one batch formation owner required")?;
        s.forming = true;
        let result = loop {
            if let Some(e) = &s.closed {
                break Err(e.clone());
            }
            let now = monotonic();
            let demand = !prefetch || s.prefetch_demand;
            // A busy scorer cannot use a partial. No need to scan pending on
            // each admission wake when neither a full batch nor a retirement
            // could be exported. The idle scorer will signal demand.
            if !demand && !s.queue.full(self.max_batch)
                && s.retirements.as_ref().is_none_or(|pending| pending.queue.is_empty())
            {
                if now >= deadline {
                    break Err(Error::Deadline);
                }
                let duration = match wait_duration(deadline) {
                    Ok(duration) => duration,
                    Err(error) => break Err(error),
                };
                s = self.wake.wait_timeout(s, duration).unwrap().0;
                continue;
            }
            self.expire(&mut s, now);
            self.notify();
            if now >= deadline {
                break Err(Error::Deadline);
            }
            if let Some(retirements) = s.retirements.as_mut()
                && let Some((ticket, key)) = retirements.queue.pop_front()
            {
                retirements.tickets.get_mut(&ticket).unwrap().1 = TicketState::Exported;
                break Ok(Work::Retirement(ticket, key));
            }
            if let Some(index) = s.queue.ready(self.max_batch, demand, now) {
                let id = s.next_batch;
                s.next_batch += 1;
                let State { pending, queue, participants, .. } = &mut *s;
                let lane = &mut queue.lanes[index];
                let count = lane.tokens.len().min(self.max_batch);
                self.metrics.inference_batch(count, now, lane.tokens.iter().take(count).map(|token| {
                    let request = &pending[token];
                    (request.identity.checkpoint.as_str(), request.received)
                }));
                let mut rows = Vec::with_capacity(count);
                for k in lane.tokens.drain(..count) {
                    let p = pending.get_mut(&k).unwrap();
                    p.batch = Some(id);
                    let identity = p.identity.clone();
                    let inputs = p.inputs.take().unwrap();
                    let participant = &participants[&identity.participant()];
                    rows.push(DispatchRow {
                        identity,
                        inputs,
                        sampling_seed: participant.seed,
                        rng_state: participant.state.clone(),
                    });
                }
                lane.deadline = lane.tokens.front().map(|k| pending[k].received + self.wait);
                break Ok(Work::Batch(Batch {
                    id,
                    rows,
                    runtime: self.runtime.clone(),
                }));
            }
            let expiry = s
                .pending
                .values()
                .map(|p| p.identity.deadline)
                .filter(|d| *d > now)
                .fold(deadline, f64::min);
            let until = s.queue.next_deadline(demand, expiry);
            let duration = match wait_duration(until) {
                Ok(d) => d,
                Err(e) => break Err(e),
            };
            s = self.wake.wait_timeout(s, duration).unwrap().0;
        };
        s.forming = false;
        self.notify();
        result
    }
    /// A whole batch is identity/shape validated before any participant commit.
    pub fn submit_results(&self, batch: u64, responses: Vec<Response>) -> Result<usize> {
        ensure(!self.sequence, "sequence dispatcher requires submit_rows")?;
        self.commit_results(batch, responses, |_| {})
    }
    pub fn submit_rows(&self, batch: u64, responses: Vec<Response>) -> Result<Vec<bool>> {
        ensure(self.sequence, "submit_rows requires sequence dispatcher")?;
        let mut results = Vec::with_capacity(responses.len());
        self.commit_results(batch, responses, |accepted| results.push(accepted))?;
        Ok(results)
    }
    fn commit_results(
        &self,
        batch: u64,
        responses: Vec<Response>,
        mut report: impl FnMut(bool),
    ) -> Result<usize> {
        let mut s = self.state.lock().unwrap();
        if let Some(e) = &s.closed {
            return Err(e.clone());
        }
        let mut originals: Vec<_> = s
            .pending
            .iter()
            .filter(|(_, p)| p.batch == Some(batch))
            .map(|(k, _)| *k)
            .collect();
        originals.sort();
        ensure(!originals.is_empty(), "unknown or retired inference batch")?;
        let valid = originals.len() == responses.len()
            && originals.iter().zip(&responses).all(|(k, r)| {
                let p = &s.pending[k];
                p.identity == r.identity
                    && r.runtime == self.runtime
                    && r.logs.len() == p.candidates
                    && r.sample < p.candidates
                    && !r.next_state.is_empty()
                    && r.logs.iter().all(|n| n.is_finite())
                    && r.value.is_finite()
            });
        if !valid {
            for k in originals {
                s.pending
                    .remove(&k)
                    .unwrap()
                    .handle
                    .complete(Err(error("inference reply binding or shape mismatch")));
            }
            self.notify();
            return Err(error("inference reply binding or shape mismatch"));
        }
        let mut accepted = 0;
        for (k, r) in originals.into_iter().zip(responses) {
            let p = s.pending.remove(&k).unwrap();
            let participant = s.participants.get_mut(&r.identity.participant()).unwrap();
            let rejection = if let Some(e) = p.retired {
                Some(e)
            } else if monotonic() >= r.identity.deadline {
                Some(Error::Deadline)
            } else if participant.epoch != r.identity.epoch {
                Some(error("stale inference epoch"))
            } else {
                None
            };
            report(rejection.is_none());
            if let Some(error) = rejection {
                p.handle.complete(Err(error));
            } else {
                participant.state = Some(r.next_state);
                p.handle.complete(Ok(Answer {
                    identity: r.identity,
                    logs: r.logs,
                    value: r.value,
                    sample: r.sample,
                }));
                accepted += 1;
            }
        }
        self.notify();
        Ok(accepted)
    }
    /// Epoch retirement is actor-owned; stale result never restores the prior stream.
    pub fn retire(&self, identity: &Identity) -> Result<()> {
        let mut s = self.state.lock().unwrap();
        if let Some(p) = s.participants.get(&identity.participant())
            && p.epoch == identity.epoch
        {
            ensure(p.checkpoint.as_ref().is_none_or(|bound| bound == &identity.checkpoint),
                "retirement checkpoint differs from participant epoch")?;
        }
        let keys: Vec<_> = s
            .pending
            .iter()
            .filter(|(_, p)| {
                p.identity.participant() == identity.participant()
                    && p.identity.epoch == identity.epoch
            })
            .map(|(k, _)| *k)
            .collect();
        for k in keys {
            let p = s.pending.get_mut(&k).unwrap();
            p.handle.complete(Err(Error::Cancelled));
            p.retired = Some(Error::Cancelled);
            if p.batch.is_none() {
                s.pending.remove(&k);
            }
        }
        let State { pending, queue, .. } = &mut *s;
        queue.retain_pending(pending, self.wait);
        let partitioned = s.queue.partitioned;
        let p = s
            .participants
            .entry(identity.participant())
            .or_insert_with(|| Participant {
                checkpoint: partitioned.then(|| identity.checkpoint.clone()),
                epoch: identity.epoch,
                last_request: None,
                seed: 0,
                state: None,
                retired: true,
            });
        if identity.epoch >= p.epoch {
            p.epoch = identity.epoch;
            p.last_request = None;
            p.state = None;
            p.retired = true;
        }
        self.notify();
        Ok(())
    }
    pub fn release_game(&self, run: &str, trial: &str, game: &str) -> Result<()> {
        ensure(!self.sequence, "sequence dispatcher requires retirement acknowledgement")?;
        let mut s = self.state.lock().unwrap();
        ensure(
            !s.pending.values().any(|p| {
                p.identity.run == run && p.identity.trial == trial && p.identity.game == game
            }),
            "cannot release game with outstanding inference",
        )?;
        ensure(
            !s.producers
                .keys()
                .any(|(r, t, g, _)| r == run && t == trial && g == game),
            "cannot release game with active inference admission",
        )?;
        s.participants
            .retain(|(r, t, g, _), _| r != run || t != trial || g != game);
        Ok(())
    }
    /// Ended game authority waits original producer/exported leases on the SAME queue.
    pub async fn release_game_async(
        &self,
        run: &str,
        trial: &str,
        game: &str,
        deadline: f64,
    ) -> Result<()> {
        self.release_settled(run, trial, game, deadline, false).await
    }
    pub async fn release_game_sequence(
        &self,
        run: &str,
        trial: &str,
        game: &str,
        deadline: f64,
    ) -> Result<()> {
        ensure(self.sequence, "sequence retirement requires sequence dispatcher")?;
        self.release_settled(run, trial, game, deadline, true).await
    }
    async fn release_settled(
        &self,
        run: &str,
        trial: &str,
        game: &str,
        deadline: f64,
        retire_cache: bool,
    ) -> Result<()> {
        wait_duration(deadline)?;
        let mut ticket = None;
        loop {
            let wake = self.async_wake.notified();
            tokio::pin!(wake);
            wake.as_mut().enable();
            {
                let mut state = self.state.lock().unwrap();
                if let Some(error) = &state.closed {
                    return Err(error.clone());
                }
                let settled = match ticket {
                    Some(id) => {
                        let retirements = state.retirements.as_mut().unwrap();
                        if retirements.tickets[&id].1 == TicketState::Acknowledged {
                            retirements.tickets.remove(&id);
                            true
                        } else {
                            false
                        }
                    }
                    None => {
                        let pending = state.pending.values().any(|p| {
                            p.identity.run == run && p.identity.trial == trial && p.identity.game == game
                        });
                        let producing = state.producers.keys()
                            .any(|(r, t, g, _)| r == run && t == trial && g == game);
                        if !pending && !producing && retire_cache && monotonic() < deadline {
                            let key = (run.to_owned(), trial.to_owned(), game.to_owned());
                            ensure([1, 2].iter().all(|&seat| state.participants
                                .get(&(key.0.clone(), key.1.clone(), key.2.clone(), seat))
                                .is_some_and(|p| p.retired)), "sequence game seats must retire first")?;
                            let retirements = state.retirements.as_mut().unwrap();
                            let id = retirements.next;
                            retirements.next += 1;
                            retirements.tickets.insert(id, (deadline, TicketState::Queued));
                            retirements.queue.push_back((id, key));
                            ticket = Some(id);
                            self.notify();
                        }
                        !pending && !producing && !retire_cache
                    }
                };
                if settled {
                    state.participants
                        .retain(|(r, t, g, _), _| r != run || t != trial || g != game);
                    return Ok(());
                }
            }
            if monotonic() >= deadline {
                return Err(Error::Deadline);
            }
            let _ = tokio::time::timeout(wait_duration(deadline)?, wake).await;
        }
    }
    pub fn ack_retirement(&self, ticket: u64) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if let Some(error) = &state.closed {
            return Err(error.clone());
        }
        let (deadline, status) = state.retirements.as_mut()
            .and_then(|retirements| retirements.tickets.get_mut(&ticket))
            .ok_or_else(|| error("unknown sequence retirement ticket"))?;
        ensure(*status == TicketState::Exported, "sequence retirement is not awaiting acknowledgement")?;
        if monotonic() >= *deadline {
            return Err(Error::Deadline);
        }
        *status = TicketState::Acknowledged;
        self.notify();
        Ok(())
    }
    pub fn checkpoint_references(&self) -> HashMap<String, usize> {
        let s = self.state.lock().unwrap();
        let mut out = HashMap::new();
        for p in s.pending.values() {
            *out.entry(p.identity.checkpoint.clone()).or_insert(0) += 1;
        }
        out
    }
    pub fn close(&self, reason: Error) {
        let mut s = self.state.lock().unwrap();
        if s.closed.is_none() {
            s.closed = Some(reason.clone());
        }
        for (_, p) in s.pending.drain() {
            p.handle.complete(Err(reason.clone()));
        }
        s.queue.lanes.clear();
        s.participants.clear();
        if let Some(retirements) = s.retirements.as_mut() {
            retirements.queue.clear();
            retirements.tickets.clear();
        }
        self.notify();
    }
}
impl Drop for Dispatcher {
    fn drop(&mut self) {
        self.close(Error::Closed);
    }
}

// Compact control/owned-array Python boundary. The later actors call Dispatcher directly.
use numpy::{PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict, PyList},
};
#[pyclass]
pub struct PlayerInferenceDispatcher {
    core: Arc<Dispatcher>,
    handles: Mutex<HashMap<u64, RequestHandle>>,
    numeric_replay: bool,
}
impl PlayerInferenceDispatcher {
    /// Host runtime shares the original actor dispatcher, never constructs a second queue.
    pub fn from_core(core: Arc<Dispatcher>) -> Self {
        Self {
            core,
            handles: Mutex::new(HashMap::new()),
            numeric_replay: false,
        }
    }
    fn export_work(&self, py: Python<'_>, work: Work) -> PyResult<Py<PyDict>> {
        match work {
            Work::Batch(batch) => self.export_batch(py, batch),
            Work::Retirement(ticket, key) => {
                let out = PyDict::new(py);
                out.set_item("retirement", (ticket, key))?;
                Ok(out.unbind())
            }
        }
    }
    fn export_batch(&self, py: Python<'_>, batch: Batch) -> PyResult<Py<PyDict>> {
        // Move each allocation exactly once into NumPy's owning capsule. No Rust reuse.
        let result = (|| {
            let out = PyDict::new(py);
            out.set_item("batch_id", batch.id)?;
            out.set_item("runtime", &batch.runtime)?;
            let rows = PyList::empty(py);
            for r in batch.rows {
                let row = PyDict::new(py);
                row.set_item(
                    "identity",
                    PyBytes::new(py, &serde_json::to_vec(&r.identity).unwrap()),
                )?;
                row.set_item("sampling_seed", r.sampling_seed)?;
                if let Some(state) = r.rng_state {
                    row.set_item("rng_state", PyBytes::new(py, &state))?;
                } else {
                    row.set_item("rng_state", py.None())?;
                }
                row.set_item("candidate_count", r.inputs.candidates)?;
                row.set_item("event_length", r.inputs.events)?;
                if self.core.sequence {
                    row.set_item("event_start", r.inputs.event_start)?;
                    row.set_item("event_end", r.inputs.event_end)?;
                }
                row.set_item("assembly_seconds", r.inputs.assembly_seconds)?;
                row.set_item("buffer_bytes", r.inputs.bytes())?;
                let (inputs, offsets) = r.inputs.export(py)?;
                row.set_item("inputs", inputs)?;
                row.set_item("candidate_offsets", offsets)?;
                rows.append(row)?;
            }
            out.set_item("rows", rows)?;
            Ok(out.unbind())
        })();
        if result.is_err() {
            self.core
                .close(error("inference buffer publication failed"));
        }
        result
    }
    fn parse_responses(&self, rows: &Bound<'_, PyList>) -> PyResult<Vec<Response>> {
        let parsed = (|| -> PyResult<Vec<Response>> {
            let mut responses = vec![];
            for item in rows.iter() {
                let row = item.cast::<PyDict>()?;
                let get = |name: &str| -> PyResult<Bound<'_, PyAny>> {
                    row.get_item(name)?.ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(format!("missing {name}"))
                    })
                };
                let identity: Vec<u8> = get("identity")?.extract()?;
                let logs = get("logs")?;
                let logs = logs
                    .extract::<PyReadonlyArray1<'_, f32>>()?
                    .as_slice()?
                    .to_vec();
                responses.push(Response {
                    identity: serde_json::from_slice(&identity)
                        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?,
                    logs,
                    value: get("value")?.extract()?,
                    sample: get("sample")?.extract()?,
                    next_state: get("next_state")?.extract()?,
                    runtime: get("runtime")?.extract()?,
                });
            }
            Ok(responses)
        })();
        if parsed.is_err() {
            self.core.close(error("inference reply decode failed"));
        }
        parsed
    }
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ControlInput {
    identity: Identity,
    frame: crate::json::Value,
    events: Vec<crate::json::Value>,
    actions: crate::json::Value,
    rules: crate::json::Value,
    table: super::search::Table,
    window: usize,
    max_positions: usize,
    sampling_seed: u64,
}
#[pymethods]
impl PlayerInferenceDispatcher {
    #[new]
    fn new(
        capacity: usize,
        max_batch_size: usize,
        formation_wait_ms: f64,
        runtime_identity: String,
    ) -> PyResult<Self> {
        Ok(Self {
            core: Dispatcher::new(
                capacity,
                max_batch_size,
                formation_wait_ms,
                runtime_identity,
            )
            .map_err(crate::python_error)?,
            handles: Mutex::new(HashMap::new()),
            numeric_replay: false,
        })
    }
    #[staticmethod]
    fn _new_numeric_replay(
        capacity: usize,
        max_batch_size: usize,
        formation_wait_ms: f64,
        runtime_identity: String,
        checkpoint_queues: bool,
    ) -> PyResult<Self> {
        let core = Dispatcher::configured(
            capacity, max_batch_size, formation_wait_ms, runtime_identity, true, checkpoint_queues,
        )
        .map_err(crate::python_error)?;
        Ok(Self { numeric_replay: true, ..Self::from_core(core) })
    }
    /// Offline diagnostic only. Neither a live Actor nor its PyO3 wrapper
    /// accepts constructed numeric rows; their input is the actor-owned row.
    fn _enqueue_numeric_replay(
        &self,
        py: Python<'_>,
        encoded_identity: &[u8],
        fields: &Bound<'_, PyDict>,
        event_start: usize,
        event_end: usize,
        candidate_offsets: Vec<i64>,
        sampling_seed: u64,
    ) -> PyResult<u64> {
        use super::numeric::Buffer;
        use pyo3::exceptions::PyValueError;
        ensure(self.numeric_replay, "constructed numeric rows require an isolated replay dispatcher")
            .map_err(crate::python_error)?;
        let identity: Identity = serde_json::from_slice(encoded_identity)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut operands = std::collections::BTreeMap::new();
        for (name, value) in fields.iter() {
            let name: String = name.extract()?;
            let buffer = if let Ok(value) = value.extract::<PyReadonlyArrayDyn<'_, f32>>() {
                Buffer::Float(value.as_slice()?.to_vec(), value.shape().to_vec())
            } else if let Ok(value) = value.extract::<PyReadonlyArrayDyn<'_, i64>>() {
                Buffer::Long(value.as_slice()?.to_vec(), value.shape().to_vec())
            } else if let Ok(value) = value.extract::<PyReadonlyArrayDyn<'_, bool>>() {
                Buffer::Bool(value.as_slice()?.to_vec(), value.shape().to_vec())
            } else {
                return Err(PyValueError::new_err("unsupported replay operand dtype"));
            };
            operands.insert(name, buffer);
        }
        let rows = |name: &str| -> PyResult<usize> {
            operands.get(name).and_then(|field| field.shape().first().copied())
                .ok_or_else(|| PyValueError::new_err(format!("missing replay row dimension: {name}")))
        };
        let candidates = rows("kinds")?;
        let events = rows("interval_numerics")?;
        ensure(
            candidates > 0 && event_start <= event_end && candidate_offsets.len() == candidates + 1
                && candidate_offsets.first() == Some(&0)
                && candidate_offsets.windows(2).all(|pair| pair[0] <= pair[1]),
            "invalid replay row geometry",
        ).map_err(crate::python_error)?;
        let row = ServingRow {
            actor: identity.player, revision: identity.revision, fields: operands,
            candidates, events, event_start, event_end, candidate_offsets, assembly_seconds: 0.,
        };
        let (token, handle) = py.detach(|| self.core.enqueue(identity, row, sampling_seed))
            .map_err(crate::python_error)?;
        self.handles.lock().unwrap().insert(token, handle);
        Ok(token)
    }
    fn measurement_begin(&self, encoded: &[u8]) -> PyResult<()> {
        self.core.metrics.increment("pyo3_other", 1);
        let scope:serde_json::Value=serde_json::from_slice(encoded).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        ensure(self.core.measurement_quiet() && self.handles.lock().unwrap().is_empty(), "measurement requires actual dispatcher/producer/handle quiescence").map_err(crate::python_error)?;
        self.core.metrics.begin(scope,super::metrics::monotonic_ns()).map_err(crate::python_error)?;
        self.core.metrics.increment("pyo3_other", 1);
        Ok(())
    }
    fn measurement_end<'py>(&self, py:Python<'py>,encoded:&[u8])->PyResult<Bound<'py,PyBytes>> {
        self.core.metrics.increment("pyo3_other", 1);
        let scope:serde_json::Value=serde_json::from_slice(encoded).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        ensure(self.core.measurement_quiet() && self.handles.lock().unwrap().is_empty(), "measurement requires actual dispatcher/producer/handle quiescence").map_err(crate::python_error)?;
        let data=self.core.metrics.end_scope(&scope,super::metrics::monotonic_ns(),true).map_err(crate::python_error)?;
        Ok(PyBytes::new(py,&serde_json::to_vec(&data).unwrap()))
    }

    fn enqueue(&self, py: Python<'_>, encoded: &[u8]) -> PyResult<u64> {
        self.core.metrics.increment("pyo3_other", 1);
        let (token, handle) = py
            .detach(|| -> Result<_> {
                let c: ControlInput =
                    serde_json::from_slice(encoded).map_err(|e| error(e.to_string()))?;
                let config = super::Config::parse(&c.actions, &c.rules)?;
                let budget = crate::budget::Budget::new(12usize << 30);
                let ctl = crate::budget::Control::new(c.identity.deadline)?;
                let input = super::Input::parse(
                    &c.frame,
                    &serde_json::json!(c.events),
                    &config,
                    &budget,
                    &ctl,
                )?;
                c.table.validate(&input, &config)?;
                let row = ServingRow::build(
                    &c.frame,
                    &c.events,
                    &input,
                    &config,
                    &c.table,
                    c.window,
                    c.max_positions,
                    &budget,
                    &ctl,
                )?;
                self.core.enqueue(c.identity, row, c.sampling_seed)
            })
            .map_err(crate::python_error)?;
        self.handles.lock().unwrap().insert(token, handle);
        Ok(token)
    }
    fn next_batch(&self, py: Python<'_>, deadline: f64) -> PyResult<Py<PyDict>> {
        self.core.metrics.increment("pyo3_next_batch", 1);
        let batch = py
            .detach(|| self.core.next_batch(deadline))
            .map_err(crate::python_error)?;
        self.export_batch(py, batch)
    }
    fn next_work(&self, py: Python<'_>, deadline: f64) -> PyResult<Py<PyDict>> {
        self.core.metrics.increment("pyo3_next_batch", 1);
        let work = py.detach(|| self.core.next_work(deadline)).map_err(crate::python_error)?;
        self.export_work(py, work)
    }
    fn prefetch_supported(&self) -> bool {
        self.core.metrics.increment("pyo3_other", 1);
        self.core.prefetch_supported()
    }
    fn set_prefetch_demand(&self, demand: bool) -> PyResult<()> {
        self.core.metrics.increment("pyo3_other", 1);
        self.core.set_prefetch_demand(demand).map_err(crate::python_error)
    }
    fn next_prefetch_work(&self, py: Python<'_>, deadline: f64) -> PyResult<Py<PyDict>> {
        self.core.metrics.increment("pyo3_next_batch", 1);
        let work = py.detach(|| self.core.next_prefetch_work(deadline)).map_err(crate::python_error)?;
        self.export_work(py, work)
    }
    fn submit_results(
        &self,
        py: Python<'_>,
        batch_id: u64,
        rows: &Bound<'_, PyList>,
    ) -> PyResult<usize> {
        self.core.metrics.increment("pyo3_submit_results", 1);
        let responses = self.parse_responses(rows)?;
        py.detach(|| self.core.submit_results(batch_id, responses)).map_err(crate::python_error)
    }
    fn submit_rows(
        &self,
        py: Python<'_>,
        batch_id: u64,
        rows: &Bound<'_, PyList>,
    ) -> PyResult<Vec<bool>> {
        self.core.metrics.increment("pyo3_submit_results", 1);
        let responses = self.parse_responses(rows)?;
        py.detach(|| self.core.submit_rows(batch_id, responses)).map_err(crate::python_error)
    }
    fn ack_retirement(&self, ticket: u64) -> PyResult<()> {
        self.core.metrics.increment("pyo3_other", 1);
        self.core.ack_retirement(ticket).map_err(crate::python_error)
    }
    fn wait_result(&self, py: Python<'_>, token: u64, deadline: f64) -> PyResult<Py<PyDict>> {
        self.core.metrics.increment("pyo3_other", 1);
        wait_duration(deadline).map_err(crate::python_error)?;
        let handle = self
            .handles
            .lock()
            .unwrap()
            .get(&token)
            .cloned()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("unknown inference handle"))?;
        let result = py.detach(|| handle.wait(deadline));
        self.handles.lock().unwrap().remove(&token);
        let answer = result.map_err(crate::python_error)?;
        let out = PyDict::new(py);
        out.set_item(
            "identity",
            PyBytes::new(py, &serde_json::to_vec(&answer.identity).unwrap()),
        )?;
        use numpy::IntoPyArray;
        out.set_item("logs", answer.logs.into_pyarray(py))?;
        out.set_item("value", answer.value)?;
        out.set_item("sample", answer.sample)?;
        Ok(out.unbind())
    }
    fn retire(&self, encoded: &[u8]) -> PyResult<()> {
        self.core.metrics.increment("pyo3_other", 1);
        let identity: Identity = serde_json::from_slice(encoded)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        self.core.retire(&identity).map_err(crate::python_error)
    }
    fn release_game(&self, run: &str, trial: &str, game: &str) -> PyResult<()> {
        self.core.metrics.increment("pyo3_other", 1);
        self.core
            .release_game(run, trial, game)
            .map_err(crate::python_error)
    }
    fn checkpoint_references(&self) -> HashMap<String, usize> {
        self.core.metrics.increment("pyo3_other", 1);
        self.core.checkpoint_references()
    }
    fn cancel(&self, reason: String) {
        self.core.metrics.increment("pyo3_other", 1);
        self.core.close(error(reason));
    }
    fn close(&self) {
        self.core.metrics.increment("pyo3_other", 1);
        self.core.close(Error::Closed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        budget::{Budget, Control},
        json::Value,
    };
    use std::time::Duration;
    fn row(game: &str, deadline: f64) -> (Identity, ServingRow) {
        let saved: Value = serde_json::from_slice(include_bytes!(
            "../../../tests/fixtures/rust_player_v5/originals.json"
        ))
        .unwrap();
        let e = &saved["episodes"][3];
        let d = &e["decisions"][0];
        let config = super::super::Config::parse(&e["actions"], &e["rules"]).unwrap();
        let budget = Budget::new(256 << 20);
        let control = Control::new(f64::MAX).unwrap();
        let input = super::super::Input::parse(
            &d["frame"],
            &serde_json::json!([]),
            &config,
            &budget,
            &control,
        )
        .unwrap();
        let table = serde_json::from_value(d["generated"]["table"].clone()).unwrap();
        let inputs = ServingRow::build(
            &d["frame"],
            &[],
            &input,
            &config,
            &table,
            128,
            18,
            &budget,
            &control,
        )
        .unwrap();
        (
            Identity {
                run: "r".into(),
                trial: "t".into(),
                game: game.into(),
                player: 1,
                epoch: 0,
                request: 1,
                revision: 0,
                checkpoint: "a".repeat(64),
                deadline,
            },
            inputs,
        )
    }
    fn response(identity: Identity) -> Response {
        Response {
            identity,
            logs: vec![0.],
            value: 0.,
            sample: 0,
            next_state: vec![1, 2, 3],
            runtime: "test".into(),
        }
    }

    #[test]
    fn versioned_seat_rejects_checkpoint_substitution_before_rng_reuse() {
        let d = Dispatcher::configured(2, 2, 0., "test".into(), false, true).unwrap();
        let deadline = monotonic() + 2.;
        let (id, inputs) = row("own", deadline);
        let (_, handle) = d.enqueue(id.clone(), inputs, 17).unwrap();
        let first = d.next_batch(deadline).unwrap();
        d.submit_results(first.id, vec![response(id)]).unwrap();
        handle.wait(deadline).unwrap();
        let (mut replacement, inputs) = row("own", deadline);
        replacement.request += 1;
        replacement.checkpoint = "b".repeat(64);
        assert!(d.enqueue(replacement.clone(), inputs, 17).is_err());
        assert!(d.retire(&replacement).is_err());
        let (_, inputs) = row("own", deadline);
        replacement.epoch += 1;
        d.enqueue(replacement, inputs, 17).unwrap();
        assert!(d.next_batch(deadline).unwrap().rows[0].rng_state.is_none());
    }

    #[test]
    fn checkpoint_queues_combine_self_rows_and_serve_an_older_one_row_tail() {
        let d = Dispatcher::configured(8, 2, 0., "test".into(), false, true).unwrap();
        let deadline = monotonic() + 2.;
        let mut handles = Vec::new();
        for (game, checkpoint) in [("old", "b"), ("self-a", "a"), ("self-b", "a")] {
            let (mut id, inputs) = row(game, deadline);
            id.checkpoint = checkpoint.repeat(64);
            handles.push(d.enqueue(id, inputs, 17).unwrap().1);
        }
        let old = d.next_batch(deadline).unwrap();
        assert_eq!(old.rows.len(), 1);
        assert_eq!(old.rows[0].identity.game, "old");
        let current = d.next_batch(deadline).unwrap();
        assert_eq!(current.rows.len(), 2);
        assert!(current.rows.iter().all(|row| row.identity.checkpoint == "a".repeat(64)));
        for batch in [current, old] {
            let responses = batch.rows.into_iter().map(|row| response(row.identity)).collect();
            d.submit_results(batch.id, responses).unwrap();
        }
        for handle in handles {
            assert!(handle.wait(deadline).is_ok());
        }
        assert!(d.checkpoint_references().is_empty());
    }

    #[test]
    fn prefetch_serves_expired_version_tail_ahead_of_newer_full_queue() {
        let d = Dispatcher::configured(4, 2, 0., "test".into(), true, true).unwrap();
        let deadline = monotonic() + 2.;
        for (game, checkpoint) in [("sparse", "b"), ("new-1", "a"), ("new-2", "a")] {
            let (mut id, inputs) = row(game, deadline);
            id.checkpoint = checkpoint.repeat(64);
            d.enqueue(id, inputs, 17).unwrap();
        }
        let Work::Batch(tail) = d.next_prefetch_work(deadline).unwrap() else { panic!("expected a batch") };
        assert_eq!(tail.rows.len(), 1);
        assert_eq!(tail.rows[0].identity.game, "sparse");
        let Work::Batch(full) = d.next_prefetch_work(deadline).unwrap() else { panic!("expected a batch") };
        assert_eq!(full.rows.len(), 2);
    }

    #[test]
    fn prefetch_exports_one_full_batch_alongside_unsubmitted_rows_within_capacity() {
        let d = Dispatcher::new_sequence(4, 2, 0., "test".into()).unwrap();
        let deadline = monotonic() + 2.;
        for game in ["first", "second", "third", "fourth"] {
            let (id, inputs) = row(game, deadline);
            d.enqueue(id, inputs, 17).unwrap();
        }
        assert!(d.prefetch_supported());
        let Work::Batch(first) = d.next_prefetch_work(deadline).unwrap() else {
            panic!("expected the first full batch");
        };
        let Work::Batch(ahead) = d.next_prefetch_work(deadline).unwrap() else {
            panic!("expected the next full batch before submission");
        };
        assert_eq!(ahead.id, first.id + 1);
        assert_eq!(first.rows[0].identity.game, "first");
        assert_eq!(ahead.rows[0].identity.game, "third");
        assert_eq!(ahead.rows[1].identity.game, "fourth");
        let mut state = d.state.lock().unwrap();
        assert_eq!(state.pending.len(), 4);
        let (id, inputs) = row("fifth", deadline);
        assert!(d.admit(&mut state, &id, &mut Some(inputs), 17).unwrap().is_none());
    }

    #[test]
    fn prefetch_waits_for_demand_before_returning_a_past_formation_partial() {
        let d = Dispatcher::new_sequence(4, 2, 0., "test".into()).unwrap();
        let expiry = monotonic() + 2.;
        let (id, inputs) = row("only", expiry);
        d.enqueue(id, inputs, 17).unwrap();
        assert!(matches!(
            d.next_prefetch_work(monotonic() + 0.01),
            Err(Error::Deadline)
        ));
        let work = std::thread::scope(|scope| {
            let waiter = scope.spawn(|| d.next_prefetch_work(expiry));
            while !d.state.lock().unwrap().forming {
                assert!(monotonic() < expiry);
                std::thread::yield_now();
            }
            d.set_prefetch_demand(true).unwrap();
            waiter.join().unwrap().unwrap()
        });
        let Work::Batch(partial) = work else {
            panic!("expected the original partial batch");
        };
        assert_eq!(partial.rows.len(), 1);
        assert_eq!(partial.rows[0].identity.game, "only");
    }

    #[test]
    fn prefetch_rechecks_a_full_queue_after_expiry_and_clean_close_wakes_waiter() {
        let d = Dispatcher::new_sequence(4, 2, 0., "test".into()).unwrap();
        let expiry = monotonic() + 2.;
        let (id, inputs) = row("expiring", expiry);
        let (token, handle) = d.enqueue(id, inputs, 17).unwrap();
        let (id, inputs) = row("remaining", expiry);
        let (_, survivor) = d.enqueue(id, inputs, 17).unwrap();
        d.state
            .lock()
            .unwrap()
            .pending
            .get_mut(&token)
            .unwrap()
            .identity
            .deadline = 0.;
        assert!(matches!(
            d.next_prefetch_work(monotonic() + 0.01),
            Err(Error::Deadline)
        ));
        assert!(matches!(handle.wait(expiry), Err(Error::Deadline)));

        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| d.next_prefetch_work(expiry));
            while !d.state.lock().unwrap().forming {
                assert!(monotonic() < expiry);
                std::thread::yield_now();
            }
            d.close(Error::Closed);
            assert!(matches!(waiter.join().unwrap(), Err(Error::Closed)));
        });
        assert!(matches!(survivor.wait(expiry), Err(Error::Closed)));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn prefetch_prioritizes_retirement_even_when_busy_with_a_full_queue() {
        let d = Dispatcher::new_sequence(4, 2, 0., "test".into()).unwrap();
        let deadline = monotonic() + 2.;
        for game in ["first", "second"] {
            let (id, inputs) = row(game, deadline);
            d.enqueue(id, inputs, 17).unwrap();
        }
        let (mut retiring, _) = row("retiring", deadline);
        d.retire(&retiring).unwrap();
        retiring.player = 2;
        d.retire(&retiring).unwrap();
        let core = d.clone();
        let retire = tokio::spawn(async move {
            core.release_game_sequence("r", "t", "retiring", deadline).await
        });
        while d.state.lock().unwrap().retirements.as_ref().unwrap().queue.is_empty() {
            assert!(monotonic() < deadline);
            tokio::task::yield_now().await;
        }
        let Work::Retirement(ticket, key) = d.next_prefetch_work(deadline).unwrap() else {
            panic!("expected retirement before the full batch");
        };
        assert_eq!(key.2, "retiring");
        assert!(!retire.is_finished());
        d.ack_retirement(ticket).unwrap();
        retire.await.unwrap().unwrap();
        assert!(matches!(d.next_prefetch_work(deadline), Ok(Work::Batch(_))));
    }

    #[test]
    fn prefetch_requires_sequence_with_room_beyond_one_batch() {
        let legacy = Dispatcher::new(4, 2, 0., "test".into()).unwrap();
        let small = Dispatcher::new_sequence(2, 2, 0., "test".into()).unwrap();
        for d in [legacy, small] {
            assert!(!d.prefetch_supported());
            assert!(d.set_prefetch_demand(true).is_err());
            assert!(d.next_prefetch_work(monotonic() + 1.).is_err());
        }
    }

    #[test]
    fn sequence_acceptance_settles_rows_in_original_order() {
        let d = Dispatcher::new_sequence(2, 2, 0., "test".into()).unwrap();
        let (first, first_inputs) = row("g1", monotonic() + 5.);
        let (second, second_inputs) = row("g2", monotonic() + 5.);
        let (_, a) = d.enqueue(first.clone(), first_inputs, 17).unwrap();
        let (_, b) = d.enqueue(second.clone(), second_inputs, 18).unwrap();
        let Work::Batch(batch) = d.next_work(monotonic() + 1.).unwrap() else {
            panic!("expected a batch");
        };
        d.retire(&first).unwrap();
        assert_eq!(d.submit_rows(batch.id, vec![response(first), response(second.clone())]).unwrap(),
            vec![false, true]);
        assert_eq!(a.wait(monotonic() + 1.).unwrap_err(), Error::Cancelled);
        assert_eq!(b.wait(monotonic() + 1.).unwrap().sample, 0);
        let mut next = second;
        next.request += 1;
        let (_, inputs) = row("g2", next.deadline);
        d.enqueue(next, inputs, 18).unwrap();
        let Work::Batch(batch) = d.next_work(monotonic() + 1.).unwrap() else {
            panic!("expected a batch");
        };
        assert_eq!(batch.rows[0].rng_state, Some(vec![1, 2, 3]));
    }

    #[test]
    fn sequence_rejects_legacy_synchronous_release() {
        let d = Dispatcher::new_sequence(1, 1, 0., "test".into()).unwrap();
        assert!(d.release_game("r", "t", "g1").is_err());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn idle_sequence_service_retires_only_after_acknowledgement() {
        let d = Dispatcher::new_sequence(1, 1, 0., "test".into()).unwrap();
        let (mut id, _) = row("g1", monotonic() + 5.);
        d.retire(&id).unwrap();
        id.player = 2;
        d.retire(&id).unwrap();
        let core = d.clone();
        let release = tokio::spawn(async move {
            core.release_game_sequence("r", "t", "g1", monotonic() + 1.).await
        });
        let service = d.clone();
        let work = tokio::task::spawn_blocking(move || service.next_work(monotonic() + 1.))
            .await.unwrap().unwrap();
        let Work::Retirement(ticket, key) = work else { panic!("expected retirement"); };
        assert_eq!(key, ("r".into(), "t".into(), "g1".into()));
        assert!(!release.is_finished());
        assert!(d.ack_retirement(ticket + 1).is_err());
        d.ack_retirement(ticket).unwrap();
        assert!(d.ack_retirement(ticket).is_err());
        release.await.unwrap().unwrap();
        assert!(d.measurement_quiet());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn async_full_admission_and_result_wait_leave_single_worker_responsive() {
        let d = Dispatcher::new(1, 1, 0., "test".into()).unwrap();
        let (first, inputs) = row("g1", monotonic() + 5.);
        let (_, first_handle) = d.enqueue_async(first.clone(), inputs, 17).await.unwrap();
        let (second, inputs) = row("g2", monotonic() + 5.);
        let other = d.clone();
        let waiting = tokio::spawn(async move { other.enqueue_async(second, inputs, 17).await });
        tokio::time::sleep(Duration::from_millis(2)).await;
        assert!(!waiting.is_finished()); // Timer executed on the same one-worker runtime.
        d.retire(&first).unwrap();
        let (_, handle) = tokio::time::timeout(Duration::from_secs(1), waiting)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(
            first_handle.wait_async(monotonic() + 1.).await.unwrap_err(),
            Error::Cancelled
        );
        let waiter = tokio::spawn(async move { handle.wait_async(monotonic() + 2.).await });
        tokio::time::sleep(Duration::from_millis(2)).await;
        assert!(!waiter.is_finished());
        d.close(Error::Closed);
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), waiter)
                .await
                .unwrap()
                .unwrap()
                .unwrap_err(),
            Error::Closed
        );
    }
    #[tokio::test(flavor = "current_thread")]
    async fn async_result_wake_before_or_after_subscription_never_lost() {
        for index in 0..64 {
            let promise = Arc::new(Promise::default());
            let target = promise.clone();
            let task = tokio::spawn(async move { target.wait_async(monotonic() + 1.).await });
            if index % 2 == 0 {
                tokio::task::yield_now().await;
            }
            promise.complete(Err(Error::Cancelled));
            assert_eq!(task.await.unwrap().unwrap_err(), Error::Cancelled);
        }
    }
    #[test]
    fn expired_exported_row_keeps_original_binding_while_other_row_commits() {
        let d = Dispatcher::new(2, 2, 0., "test".into()).unwrap();
        let (mut first, first_inputs) = row("g1", monotonic() + 5.);
        let (second, inputs) = row("g2", monotonic() + 5.);
        first.deadline = monotonic() + 0.04;
        let (_, a) = d.enqueue(first.clone(), first_inputs, 17).unwrap();
        let (_, b) = d.enqueue(second.clone(), inputs, 18).unwrap();
        let batch = d.next_batch(monotonic() + 1.).unwrap();
        std::thread::sleep(Duration::from_millis(50));
        assert!(matches!(
            d.next_batch(monotonic() + 0.002),
            Err(Error::Deadline)
        ));
        assert_eq!(
            d.submit_results(
                batch.id,
                vec![response(first.clone()), response(second.clone())]
            )
            .unwrap(),
            1
        );
        assert_eq!(a.wait(monotonic() + 1.).unwrap_err(), Error::Deadline);
        assert_eq!(b.wait(monotonic() + 1.).unwrap().sample, 0);
        let s = d.state.lock().unwrap();
        assert!(s.participants[&first.participant()].state.is_none());
        assert_eq!(
            s.participants[&second.participant()].state,
            Some(vec![1, 2, 3])
        );
    }
    #[test]
    fn direct_actor_admission_binds_row_player_and_revision() {
        for field in ["player", "revision"] {
            let d = Dispatcher::new(1, 1, 0., "test".into()).unwrap();
            let (mut identity, inputs) = row("g1", monotonic() + 5.);
            if field == "player" {
                identity.player = 2;
            } else {
                identity.revision += 1;
            }
            assert!(d.enqueue(identity, inputs, 17).is_err());
        }
    }
    #[test]
    fn retire_clears_private_state_and_release_game_clears_routing_tombstone() {
        let d = Dispatcher::new(1, 1, 0., "test".into()).unwrap();
        let (identity, inputs) = row("g1", monotonic() + 5.);
        d.enqueue(identity.clone(), inputs, 17).unwrap();
        let batch = d.next_batch(monotonic() + 1.).unwrap();
        assert!(d.release_game("r", "t", "g1").is_err());
        d.retire(&identity).unwrap();
        assert!(d.release_game("r", "t", "g1").is_err()); // exported lease still physically active
        assert_eq!(
            d.submit_results(batch.id, vec![response(identity.clone())])
                .unwrap(),
            0
        );
        {
            let s = d.state.lock().unwrap();
            let p = &s.participants[&identity.participant()];
            assert!(p.state.is_none() && p.retired);
        }
        d.release_game("r", "t", "g1").unwrap();
        assert!(d.state.lock().unwrap().participants.is_empty());
    }
    #[tokio::test(flavor = "current_thread")]
    async fn fix1_retire_blocked_async_epoch_and_release_waiting_producer() {
        let d = Dispatcher::new(1, 1, 0., "test".into()).unwrap();
        let (first, inputs) = row("g1", monotonic() + 5.);
        d.enqueue(first.clone(), inputs, 17).unwrap();
        let (second, inputs) = row("g2", monotonic() + 5.);
        let other = d.clone();
        let id = second.clone();
        let (started, ready) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(async move {
            started.send(()).unwrap();
            other.enqueue_async(id, inputs, 17).await
        });
        ready.await.unwrap();
        assert!(d.release_game("r", "t", "g2").is_err());
        d.retire(&second).unwrap();
        assert!(d.release_game("r", "t", "g2").is_err());
        d.retire(&first).unwrap();
        assert!(
            tokio::time::timeout(Duration::from_secs(1), task)
                .await
                .unwrap()
                .unwrap()
                .is_err()
        );
        {
            let s = d.state.lock().unwrap();
            let p = &s.participants[&second.participant()];
            assert!(p.retired && p.state.is_none());
            assert!(!s.producers.contains_key(&second.participant()));
        }
        let (mut later, inputs) = row("g2", monotonic() + 5.);
        later.epoch = 1;
        let (_, handle) = d.enqueue_async(later.clone(), inputs, 99).await.unwrap();
        let batch = d.next_batch(monotonic() + 1.).unwrap();
        assert!(batch.rows[0].rng_state.is_none());
        assert_eq!(
            d.submit_results(batch.id, vec![response(later)]).unwrap(),
            1
        );
        handle.wait_async(monotonic() + 1.).await.unwrap();
        d.release_game("r", "t", "g2").unwrap();
    }
    #[tokio::test(flavor = "current_thread")]
    async fn fix1_dropped_async_admission_releases_its_producer_registration() {
        let d = Dispatcher::new(1, 1, 0., "test".into()).unwrap();
        let (first, inputs) = row("g1", monotonic() + 5.);
        d.enqueue(first, inputs, 17).unwrap();
        let (second, inputs) = row("g2", monotonic() + 5.);
        let other = d.clone();
        let (started, ready) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(async move {
            started.send(()).unwrap();
            other.enqueue_async(second, inputs, 17).await
        });
        ready.await.unwrap();
        assert!(d.release_game("r", "t", "g2").is_err());
        task.abort();
        assert!(matches!(task.await,Err(e) if e.is_cancelled()));
        d.release_game("r", "t", "g2").unwrap();
    }
    #[tokio::test(flavor = "current_thread")]
    async fn fix1_unsupported_timers_leave_sync_and_async_admission_usable() {
        for deadline in [f64::MAX, 1e19] {
            let d = Dispatcher::new(1, 1, 0., "test".into()).unwrap();
            let (mut identity, inputs) = row("g1", monotonic() + 5.);
            identity.deadline = deadline;
            assert!(d.enqueue(identity, inputs, 17).is_err());
            let (mut identity, inputs) = row("g2", monotonic() + 5.);
            identity.deadline = deadline;
            assert!(d.enqueue_async(identity, inputs, 17).await.is_err());
            assert!(d.state.lock().unwrap().producers.is_empty());
            assert!(d.next_batch(deadline).is_err());
            assert!(!d.state.lock().unwrap().forming);
            let (identity, inputs) = row("valid", monotonic() + 5.);
            let (_, handle) = d.enqueue_async(identity.clone(), inputs, 17).await.unwrap();
            let batch = d.next_batch(monotonic() + 1.).unwrap();
            assert_eq!(
                d.submit_results(batch.id, vec![response(identity)])
                    .unwrap(),
                1
            );
            handle.wait_async(monotonic() + 1.).await.unwrap();
            d.close(Error::Closed);
        }
        assert!(Dispatcher::new(1, 1, f64::MAX, "test".into()).is_err());
    }
    #[tokio::test(flavor = "current_thread")]
    async fn ended_game_async_release_waits_original_exports_and_never_blocks_w1() {
        for subscription_first in [true, false] {
            let dispatcher = Dispatcher::new(1, 1, 0., "test".into()).unwrap();
            let (identity, row) = row("ended", monotonic() + 10.);
            dispatcher
                .enqueue_async(identity.clone(), row, 17)
                .await
                .unwrap();
            let original = dispatcher.next_batch(monotonic() + 1.).unwrap();
            dispatcher.retire(&identity).unwrap();
            let own = dispatcher.clone();
            let release = tokio::spawn(async move {
                own.release_game_async("r", "t", "ended", monotonic() + 2.)
                    .await
            });
            if subscription_first {
                tokio::task::yield_now().await;
                assert!(!release.is_finished());
            }
            dispatcher
                .submit_results(original.id, vec![response(identity)])
                .unwrap();
            tokio::time::timeout(Duration::from_secs(1), release)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert!(dispatcher.state.lock().unwrap().participants.is_empty());
        }
    }
    #[tokio::test(flavor = "current_thread")]
    async fn ended_game_release_deadline_drop_and_close_preserve_custody() {
        let dispatcher = Dispatcher::new(1, 1, 0., "test".into()).unwrap();
        let (identity, row) = row("ended", monotonic() + 10.);
        dispatcher
            .enqueue_async(identity.clone(), row, 17)
            .await
            .unwrap();
        let original = dispatcher.next_batch(monotonic() + 1.).unwrap();
        dispatcher.retire(&identity).unwrap();
        let expiry = monotonic() + 0.01;
        assert_eq!(
            dispatcher
                .release_game_async("r", "t", "ended", expiry)
                .await
                .unwrap_err(),
            Error::Deadline
        );
        assert!(monotonic() >= expiry);
        assert!(!dispatcher.state.lock().unwrap().participants.is_empty());
        let own = dispatcher.clone();
        let abandoned = tokio::spawn(async move {
            own.release_game_async("r", "t", "ended", monotonic() + 5.)
                .await
        });
        tokio::task::yield_now().await;
        abandoned.abort();
        assert!(abandoned.await.unwrap_err().is_cancelled());
        assert!(!dispatcher.state.lock().unwrap().participants.is_empty());
        let own = dispatcher.clone();
        let closing = tokio::spawn(async move {
            own.release_game_async("r", "t", "ended", monotonic() + 5.)
                .await
        });
        tokio::task::yield_now().await;
        dispatcher.close(Error::Closed);
        assert_eq!(closing.await.unwrap().unwrap_err(), Error::Closed);
        drop(original);
    }
}
