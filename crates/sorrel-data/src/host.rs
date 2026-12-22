//! `SessionHost`: the one owner of a curation session. The GUI, the MCP
//! server and the remote host all hold an `Arc<SessionHost>` and edit
//! through [`SessionHost::apply`] / [`SessionHost::checkout`], so every edit
//! is journaled with its [`Actor`], tagged the same way, and announced to
//! every subscriber as a [`HostEvent`]. The host also holds the agents'
//! [`AgentPolicy`] and the queue of proposals waiting for a human.

use crate::command::{describe_command, Actor, CurationCommand};
use crate::proposals::{spike_basis, Action, Outcome, Proposal};
use crate::rehome::RehomeBasis;
use crate::session::{ApplyPhyLabel, Session};
use anyhow::Result;
use sorrel_io::{ClusterId, DataProvider, RefitPatch, RefitWindowRequest};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// One applied edit or head move, as subscribers see it.
#[derive(Clone, Debug, PartialEq)]
pub struct HostEvent {
    /// The head after the change.
    pub node: Option<u64>,
    pub actor: Actor,
    /// [`describe_command`] text; `undid: …` / `redid: …` / `checkout …` for
    /// head moves.
    pub desc: String,
    /// Clusters the change touched (for a head move, those of the nodes it
    /// crossed), including the ids a split allocated.
    pub clusters: Vec<ClusterId>,
    /// `Session::version()` after the change.
    pub version: u64,
    /// Publication order, unique per host (versions repeat across undo/redo);
    /// 0 when nothing was published. Lets a connection recognise its own
    /// events without relying on the (non-unique) actor name.
    pub seq: u64,
}

type Waker = Box<dyn Fn() + Send + Sync>;

/// What an agent's edit tools do: apply directly (each edit visible and
/// undoable), or only queue a proposal for a human to accept.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum AgentPolicy {
    #[default]
    Direct,
    ProposeOnly,
}

/// Owner of a session behind a lock, plus the event subscribers.
pub struct SessionHost<P: DataProvider> {
    session: Arc<RwLock<Session<P>>>,
    subscribers: Mutex<Vec<(Sender<HostEvent>, Waker)>>,
    policy: Mutex<AgentPolicy>,
    proposals: Mutex<Vec<Proposal>>,
    issued_rehomes: Mutex<VecDeque<(RehomeBasis, Vec<u32>)>>,
    agents: Arc<Mutex<Vec<(u64, String)>>>,
    seq: AtomicU64,
}

/// A connected agent, listed by [`SessionHost::agents`] until dropped.
pub struct AgentSeat {
    agents: Arc<Mutex<Vec<(u64, String)>>>,
    id: u64,
}

impl Drop for AgentSeat {
    fn drop(&mut self) {
        lock(&self.agents).retain(|a| a.0 != self.id);
    }
}

impl<P: DataProvider + ApplyPhyLabel> SessionHost<P> {
    pub fn new(session: Session<P>) -> Self {
        Self {
            session: Arc::new(RwLock::new(session)),
            subscribers: Mutex::default(),
            policy: Mutex::default(),
            proposals: Mutex::default(),
            issued_rehomes: Mutex::default(),
            agents: Arc::default(),
            seq: AtomicU64::new(1),
        }
    }

    pub(crate) fn record_issued_rehome(&self, basis: RehomeBasis, selected_global_rows: Vec<u32>) {
        const MAX_ISSUED_REHOMES: usize = 64;
        let mut issued = lock(&self.issued_rehomes);
        issued.retain(|(b, rows)| b != &basis || rows != &selected_global_rows);
        issued.push_back((basis, selected_global_rows));
        if issued.len() > MAX_ISSUED_REHOMES {
            issued.pop_front();
        }
    }

    pub(crate) fn is_issued_rehome(
        &self,
        basis: &RehomeBasis,
        selected_global_rows: &[u32],
    ) -> bool {
        lock(&self.issued_rehomes)
            .iter()
            .any(|(b, rows)| b == basis && rows.as_slice() == selected_global_rows)
    }

    /// The shared session, for readers (view caches, background jobs) and
    /// for the non-edit writes (loading, saving). Edits go through
    /// [`Self::apply`].
    pub fn session(&self) -> &Arc<RwLock<Session<P>>> {
        &self.session
    }

    /// Last published event, or zero before the first. Sample under the
    /// session read lock to pair it with the version of a request.
    pub fn publication_seq(&self) -> u64 {
        self.seq.load(Ordering::Relaxed) - 1
    }

    /// Read lock that survives a poisoned lock.
    pub fn read(&self) -> RwLockReadGuard<'_, Session<P>> {
        self.session.read().unwrap_or_else(|p| p.into_inner())
    }

    /// Write lock that survives a poisoned lock.
    pub fn write(&self) -> RwLockWriteGuard<'_, Session<P>> {
        self.session.write().unwrap_or_else(|p| p.into_inner())
    }

    /// Journal and apply `cmd` as `actor`, then announce it. The touched
    /// clusters' provenance tags come from the actor here, and only here:
    /// a human edit drops `review:*` and adds `src:human`, an agent edit
    /// adds `src:agent`. `Undo`/`Redo` move the head.
    pub fn apply(&self, actor: Actor, cmd: CurationCommand) -> Result<HostEvent> {
        self.apply_if(actor, cmd, |_| Ok(()))
    }

    /// [`Self::apply`], but `check` sees the session first, under the same
    /// write lock as the apply: no other edit can land between the check
    /// and the edit. An `Err` from `check` applies nothing.
    pub fn apply_if(
        &self,
        actor: Actor,
        cmd: CurationCommand,
        check: impl FnOnce(&Session<P>) -> Result<()>,
    ) -> Result<HostEvent> {
        self.apply_if_then(actor, cmd, check, |_| ())
            .map(|(ev, ())| ev)
    }

    /// [`Self::apply_if`], and `then` reads the session after the edit while
    /// the write lock is still held (e.g. the remote cursor the edit produced).
    pub fn apply_if_then<R>(
        &self,
        actor: Actor,
        cmd: CurationCommand,
        check: impl FnOnce(&Session<P>) -> Result<()>,
        then: impl FnOnce(&Session<P>) -> R,
    ) -> Result<(HostEvent, R)> {
        self.apply_locked(
            actor,
            |s| {
                check(s)?;
                Ok(Some(cmd))
            },
            then,
        )?
        .ok_or_else(|| anyhow::anyhow!("no command to apply"))
    }

    /// [`Self::apply`], but `build` makes the command from the session under
    /// the same write lock as the apply, so an edit that changes the state
    /// the command was derived from (e.g. a tag list it replaces) cannot
    /// land in between. `Ok(None)` applies nothing; an `Err` applies nothing.
    pub fn apply_built(
        &self,
        actor: Actor,
        build: impl FnOnce(&Session<P>) -> Result<Option<CurationCommand>>,
    ) -> Result<Option<HostEvent>> {
        Ok(self.apply_locked(actor, build, |_| ())?.map(|(ev, ())| ev))
    }

    /// Apply a live reply after its request has already been journaled (or
    /// for a window without a physical request). Publish only the new patch.
    /// Undo can restore the version and rows but not unallocate event IDs.
    pub fn apply_refit(
        &self,
        expected_version: u64,
        expected_seq: u64,
        req: &RefitWindowRequest,
        patch: RefitPatch,
    ) -> Result<HostEvent> {
        let mut s = self.write();
        anyhow::ensure!(
            s.version() == expected_version && self.publication_seq() == expected_seq,
            "Session changed; ignored stale refit."
        );
        s.apply_refit(req, patch, None)?;
        let node = s.head().unwrap();
        let (_, actor, _, cmd) = s.node(node).unwrap();
        Ok(self.publish_edit(
            &s,
            expected_version,
            actor.clone(),
            describe_command(cmd),
            s.bundle_node_clusters(node).unwrap().to_vec(),
        ))
    }

    fn apply_locked<R>(
        &self,
        actor: Actor,
        build: impl FnOnce(&Session<P>) -> Result<Option<CurationCommand>>,
        then: impl FnOnce(&Session<P>) -> R,
    ) -> Result<Option<(HostEvent, R)>> {
        let mut s = self.write();
        let Some(cmd) = build(&s)? else {
            return Ok(None);
        };
        if matches!(actor, Actor::Agent { .. }) && self.policy() == AgentPolicy::ProposeOnly {
            anyhow::bail!("the human switched to propose-only; nothing applied");
        }
        let undone = if matches!(cmd, CurationCommand::Undo) {
            s.head()
        } else {
            None
        };
        let (desc, mut clusters) = match &cmd {
            CurationCommand::Undo => crossed(["undid", "undo"], s.history_commands().last()),
            CurationCommand::Redo => crossed(["redid", "redo"], s.redo_commands().last()),
            c => (describe_command(c), c.clusters()),
        };
        let cmd = match &actor {
            Actor::Human => s.with_human_review(cmd),
            Actor::Agent { .. } => s.with_agent_source(cmd),
            Actor::Algo { .. } | Actor::Remote { .. } => cmd,
        };
        let (n_before, before) = (s.n_clusters(), s.version());
        s.dispatch_as(actor.clone(), cmd)?;
        // Unit indices on the wire may be sparse; host events always name
        // the dense clusters that existed on the crossed branch.
        if let Some(ids) = undone
            .or(s.head())
            .and_then(|id| s.bundle_node_clusters(id))
        {
            clusters.clear();
            if s.version() != before {
                clusters.extend_from_slice(ids);
            }
        } else {
            let (lo, hi) = (n_before.min(s.n_clusters()), n_before.max(s.n_clusters()));
            clusters.extend((lo..hi).map(ClusterId));
        }
        let ev = self.publish_edit(&s, before, actor, desc, clusters);
        let r = then(&s);
        Ok(Some((ev, r)))
    }

    fn publish_edit(
        &self,
        s: &Session<P>,
        before: u64,
        actor: Actor,
        desc: String,
        clusters: Vec<ClusterId>,
    ) -> HostEvent {
        let mut ev = HostEvent {
            node: s.head(),
            actor,
            desc,
            clusters,
            version: s.version(),
            seq: 0,
        };
        // Published under the write lock, so events leave in version order.
        // An undo at the root (or redo at a leaf) changed nothing: no event.
        if ev.version != before {
            ev.seq = self.seq.fetch_add(1, Ordering::Relaxed);
            self.publish(&ev);
        }
        ev
    }

    /// Check out `node` (`None` = the root) as `actor`, then announce it.
    /// The event lists the clusters of the edits the head move crossed.
    pub fn checkout(&self, actor: Actor, node: Option<u64>) -> Result<HostEvent> {
        let mut s = self.write();
        if matches!(actor, Actor::Agent { .. }) && self.policy() == AgentPolicy::ProposeOnly {
            anyhow::bail!("the human switched to propose-only; nothing applied");
        }
        let (n_before, old) = (s.n_clusters(), s.head());
        // Ids the old branch's splits allocated, before it is unwound.
        let left = s
            .provider
            .generative()
            .is_none()
            .then(|| s.applied_commands());
        s.checkout(node)?;
        // Nodes on the way up from the old head and on the way down to the
        // new one, below their common ancestor.
        let ancestry = |mut at: Option<u64>| {
            let mut up = Vec::new();
            while let Some(n) = at {
                up.push(n);
                at = s.node(n).and_then(|(parent, ..)| parent);
            }
            up
        };
        let (from, to) = (ancestry(old), ancestry(node));
        let common = from
            .iter()
            .rev()
            .zip(to.iter().rev())
            .take_while(|(a, b)| a == b)
            .count();
        let mut clusters = Vec::new();
        for &id in from[..from.len() - common]
            .iter()
            .chain(&to[..to.len() - common])
        {
            if let Some(ids) = s.bundle_node_clusters(id) {
                clusters.extend_from_slice(ids);
            } else if let Some((.., cmd)) = s.node(id) {
                clusters.extend(cmd.clusters());
            }
        }
        // Splits allocate ids at the tail (and an undone one frees them).
        let (lo, hi) = (n_before.min(s.n_clusters()), n_before.max(s.n_clusters()));
        clusters.extend((lo..hi).map(ClusterId));
        // Sibling branches can allocate the same id for different spikes,
        // leaving the count (so the range above) unchanged: name the child
        // of every crossed split.
        if let Some(left) = left {
            let entered = s.applied_commands();
            clusters.extend(
                entered[entered.len() - (to.len() - common)..]
                    .iter()
                    .chain(&left[left.len() - (from.len() - common)..])
                    .flat_map(split_children),
            );
        }
        clusters.sort_unstable();
        clusters.dedup();
        let ev = HostEvent {
            node,
            actor,
            desc: match node.and_then(|n| s.node(n)) {
                Some((.., cmd)) => format!("back to: {}", describe_command(cmd)),
                None => "back to the sort as loaded".into(),
            },
            clusters,
            version: s.version(),
            seq: self.seq.fetch_add(1, Ordering::Relaxed),
        };
        self.publish(&ev);
        Ok(ev)
    }

    /// Receive every event from now on; `waker` runs after each one is
    /// queued (a GUI repaint, a notification flush). Dropping the receiver
    /// unsubscribes at the next event.
    ///
    /// Events are published while the session's write lock is held, so a
    /// waker must be cheap and must never touch the host or its session
    /// (that would deadlock): request a repaint, set a flag, wake a thread.
    pub fn subscribe(&self, waker: impl Fn() + Send + Sync + 'static) -> Receiver<HostEvent> {
        let (tx, rx) = channel();
        lock(&self.subscribers).push((tx, Box::new(waker)));
        rx
    }

    /// List `name` among the connected agents while the seat lives.
    /// ponytail: a leaving agent wakes nobody; the list is current at the
    /// next repaint.
    pub fn agent_joined(&self, name: String) -> AgentSeat {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        lock(&self.agents).push((id, name));
        self.wake();
        AgentSeat {
            agents: Arc::clone(&self.agents),
            id,
        }
    }

    /// Names of the connected agents, sorted and deduplicated.
    pub fn agents(&self) -> Vec<String> {
        let mut names: Vec<String> = lock(&self.agents).iter().map(|a| a.1.clone()).collect();
        names.sort();
        names.dedup();
        names
    }

    fn wake(&self) {
        lock(&self.subscribers).iter().for_each(|(_, wake)| wake());
    }

    pub fn policy(&self) -> AgentPolicy {
        *lock(&self.policy)
    }

    pub fn set_policy(&self, policy: AgentPolicy) {
        *lock(&self.policy) = policy;
    }

    /// Queue `p` for a human and wake the subscribers (no event: nothing
    /// changed yet). The caller writes the audit log. A split records the
    /// cluster's spikes now, so a later membership change refuses it.
    pub fn propose(&self, mut p: Proposal) {
        if let (Action::Split { cluster, .. }, None) = (&p.action, &p.basis) {
            p.basis = Some(spike_basis(&self.read(), *cluster));
        }
        lock(&self.proposals).push(p);
        self.wake();
    }

    /// Requeue the proposals `save_dir`'s audit log still has as `Pending`
    /// (a previous run exited before a human decided), keeping a split's
    /// recorded basis so a changed membership still refuses it. Ids already
    /// queued are skipped, so calling this twice is harmless.
    pub fn restore_proposals(&self, save_dir: &std::path::Path) {
        let mut q = lock(&self.proposals);
        for p in crate::proposals::read_log(save_dir) {
            if p.outcome == Outcome::Pending && !q.iter().any(|k| k.id == p.id) {
                q.push(p);
            }
        }
        drop(q);
        self.wake();
    }

    /// The proposals waiting for a decision, oldest first.
    pub fn proposals(&self) -> Vec<Proposal> {
        lock(&self.proposals).clone()
    }

    /// Remove proposal `id` from the queue (to accept or reject it).
    pub fn take_proposal(&self, id: u64) -> Option<Proposal> {
        let mut q = lock(&self.proposals);
        let i = q.iter().position(|p| p.id == id)?;
        Some(q.remove(i))
    }

    fn publish(&self, ev: &HostEvent) {
        lock(&self.subscribers).retain(|(tx, wake)| {
            let alive = tx.send(ev.clone()).is_ok();
            if alive {
                wake();
            }
            alive
        });
    }
}

/// Mutex lock that survives poisoning (a panicking frontend thread must not
/// take the host down).
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// The ids a resolved command's splits allocated (see
/// [`Session::applied_commands`]).
fn split_children(cmd: &CurationCommand) -> Vec<ClusterId> {
    match cmd {
        CurationCommand::Split { new_cluster, .. } => vec![*new_cluster],
        CurationCommand::Batch { children } => children.iter().flat_map(split_children).collect(),
        _ => Vec::new(),
    }
}

/// Description and clusters of a head move over `cmd` (`None` at the end of
/// the walk); `[done, todo]` name the move.
fn crossed([done, todo]: [&str; 2], cmd: Option<&CurationCommand>) -> (String, Vec<ClusterId>) {
    match cmd {
        Some(c) => (format!("{done}: {}", describe_command(c)), c.clusters()),
        None => (format!("nothing to {todo}"), Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::PhyLabelOp;
    use crate::journal::Journal;
    use sorrel_io::{SampleIndex, TraceSamples, TraceSlice};

    struct Stub(Vec<Vec<SampleIndex>>);

    impl DataProvider for Stub {
        type Label = u8;
        fn sample_rate(&self) -> f32 {
            1000.0
        }
        fn n_channels(&self) -> u32 {
            1
        }
        fn n_samples(&self) -> SampleIndex {
            SampleIndex(0)
        }
        fn n_clusters(&self) -> u32 {
            self.0.len() as u32
        }
        fn spike_times(&self, c: ClusterId) -> &[SampleIndex] {
            self.0.get(c.idx()).map(Vec::as_slice).unwrap_or(&[])
        }
        fn trace(&self, start: SampleIndex, _: u32) -> TraceSlice<'_> {
            TraceSlice {
                start,
                n_channels: 1,
                samples: TraceSamples::I16(&[]),
            }
        }
        fn initial_labels(&self) -> Vec<u8> {
            vec![0; self.0.len()]
        }
    }

    impl ApplyPhyLabel for Stub {
        fn label_from_op(op: PhyLabelOp) -> u8 {
            op as u8
        }
    }

    fn host(dir: &std::path::Path) -> Arc<SessionHost<Stub>> {
        let spikes = vec![vec![SampleIndex(1), SampleIndex(2)], vec![SampleIndex(3)]];
        let journal = Journal::open(&dir.join("j.journal")).unwrap();
        Arc::new(SessionHost::new(Session::new(Stub(spikes), journal)))
    }

    #[test]
    fn live_refit_publishes_only_the_committed_patch_after_its_request() -> Result<()> {
        let (_dir, mut session) = crate::raw_waveform::janus_session();
        session.dispatch(CurationCommand::SplitUnit {
            source_unit_idx: 0,
            event_ids: vec![102],
            new_unit_idx: 70,
        })?;
        let host = SessionHost::new(session);
        let rx = host.subscribe(|| {});
        let delete = CurationCommand::RequestDeleteEvent { event_id: 102 };
        let before = host.read().version();
        let request = host.apply(Actor::Human, delete.clone())?;
        let window = host.read().physical_refit(&delete)?;
        let patch = |id| RefitPatch {
            refit_id: "fit-A".into(),
            replaced_event_ids: vec![id],
            new_events: vec![],
            alternatives: vec![],
            residual_l2_before: 5.25,
            residual_l2_after: 3.75,
            patch_sha256: "ab".repeat(32),
        };
        assert_eq!(rx.try_recv()?, request);
        assert!(host
            .apply_refit(before, request.seq, &window, patch(102))
            .is_err());
        assert!(host
            .apply_refit(request.version, request.seq, &window, patch(101))
            .is_err());
        assert_eq!(host.read().version(), request.version);
        assert!(rx.try_recv().is_err());

        let event = host.apply_refit(request.version, request.seq, &window, patch(102))?;
        let s = host.read();
        assert_eq!(rx.try_recv()?, event);
        assert!(rx.try_recv().is_err());
        assert_eq!(event.seq, request.seq + 1);
        assert_eq!(event.node, s.head());
        assert_eq!(s.node(event.node.unwrap()).unwrap().0, request.node);
        assert_eq!(event.version, s.version());
        assert_eq!(event.desc, "apply refit fit-A");
        assert_eq!(event.clusters, [ClusterId(2)]);
        assert_eq!(
            event.actor,
            Actor::Remote {
                peer: "janus-refit/v1".into()
            }
        );
        Ok(())
    }

    #[test]
    fn live_refit_rejects_reused_id_after_unobserved_patch_and_undo() -> Result<()> {
        let (_dir, session) = crate::raw_waveform::janus_session();
        let host = SessionHost::new(session);
        let mut window = RefitWindowRequest {
            t_start: 1016,
            t_stop: 1033,
            component_id: Some(0),
            ..Default::default()
        };
        let (version, seq) = {
            let s = host.read();
            s.prepare_refit(&mut window)?;
            (s.version(), host.publication_seq())
        };
        let patch = RefitPatch {
            refit_id: "fit-A".into(),
            replaced_event_ids: vec![102],
            new_events: vec![sorrel_io::GenerativeEvent {
                event_id: window.min_next_event_id.unwrap(),
                sample_index: 1024,
                amplitude_rel: 1.0,
                ..Default::default()
            }],
            alternatives: vec![],
            residual_l2_before: 5.25,
            residual_l2_after: 3.75,
            patch_sha256: "ab".repeat(32),
        };

        // Two replies allocate the same ID. No subscriber polls between commits.
        host.apply_refit(version, seq, &window, patch.clone())?;
        let undo = host.apply(Actor::Human, CurationCommand::Undo)?;
        assert_eq!(undo.version, version);
        let err = host.apply_refit(version, seq, &window, patch).unwrap_err();
        assert!(err.to_string().contains("ignored stale refit"));
        assert_eq!(host.publication_seq(), undo.seq);
        assert_eq!(host.read().head(), undo.node);
        Ok(())
    }

    /// An agent edit lands while another thread holds a read lock (it waits
    /// for it), is journaled with its actor and tagged `src:agent`, and every
    /// subscriber hears about it, including a split's new id.
    #[test]
    fn agent_edit_waits_for_readers_and_reaches_subscribers() {
        let dir = tempfile::tempdir().unwrap();
        let h = host(dir.path());
        let woken = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let w = Arc::clone(&woken);
        let rx = h.subscribe(move || {
            w.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });

        let reader = h.read();
        let agent = Actor::Agent {
            client: "codex".into(),
        };
        let edit = {
            let (h, agent) = (Arc::clone(&h), agent.clone());
            std::thread::spawn(move || {
                h.apply(
                    agent,
                    CurationCommand::Split {
                        cluster: ClusterId(0),
                        spike_idx: vec![1],
                        new_cluster: ClusterId(u32::MAX),
                        by: crate::command::Method::Llm("codex".into()),
                    },
                )
            })
        };
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(reader.n_clusters(), 2, "the reader sees a stable session");
        drop(reader);
        let ev = edit.join().unwrap().unwrap();

        assert_eq!(rx.recv().unwrap(), ev);
        assert_eq!(woken.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(ev.actor, agent);
        assert_eq!(ev.clusters, [ClusterId(0), ClusterId(2)]);
        assert!(ev.desc.starts_with("split cluster 0"), "{}", ev.desc);
        let s = h.read();
        assert_eq!(s.node(ev.node.unwrap()).unwrap().1, &agent);
        assert!(s.tags(ClusterId(0)).iter().any(|t| t == "src:agent"));
        assert_eq!(ev.version, s.version());
    }

    #[test]
    fn undo_and_checkout_are_announced_and_dead_subscribers_drop() {
        let dir = tempfile::tempdir().unwrap();
        let h = host(dir.path());
        let rx = h.subscribe(|| {});
        drop(h.subscribe(|| {}));
        let relabel = CurationCommand::Relabel {
            cluster: ClusterId(1),
            op: PhyLabelOp::SetGood,
        };
        let first = h.apply(Actor::Human, relabel).unwrap();
        let undo = h.apply(Actor::Human, CurationCommand::Undo).unwrap();
        assert_eq!(undo.desc, "undid: relabel cluster 1 as Good");
        assert_eq!(
            (undo.node, undo.clusters.as_slice()),
            (None, &[ClusterId(1)][..])
        );
        let back = h.checkout(Actor::Human, first.node).unwrap();
        assert_eq!(back.version, first.version);
        assert_eq!(rx.try_iter().count(), 3);
        assert_eq!(h.subscribers.lock().unwrap().len(), 1);
        let seat = h.agent_joined("codex".into());
        let other = h.agent_joined("codex".into());
        assert_eq!(h.agents(), ["codex"]);
        drop((seat, other));
        assert!(h.agents().is_empty());
        let end = h.apply(Actor::Human, CurationCommand::Redo).unwrap();
        assert_eq!(end.desc, "nothing to redo");
        assert_eq!(rx.try_iter().count(), 0, "a no-op is not announced");
    }

    fn relabel(c: u32, op: PhyLabelOp) -> CurationCommand {
        CurationCommand::Relabel {
            cluster: ClusterId(c),
            op,
        }
    }

    /// Four threads editing at once: subscribers see the heads in
    /// journal order (`version` is a hash, not a counter), because events are published under the write lock.
    #[test]
    fn concurrent_applies_publish_events_in_journal_order() {
        let dir = tempfile::tempdir().unwrap();
        let h = host(dir.path());
        let rx = h.subscribe(|| {});
        let threads: Vec<_> = (0..4)
            .map(|t| {
                let h = Arc::clone(&h);
                std::thread::spawn(move || {
                    for i in 0..100 {
                        let op = [PhyLabelOp::SetGood, PhyLabelOp::SetNoise][i % 2];
                        h.apply(Actor::Human, relabel(t % 2, op)).unwrap();
                    }
                })
            })
            .collect();
        threads.into_iter().for_each(|t| t.join().unwrap());
        // Edits extend one branch, so the head after each is the next node id.
        let heads: Vec<u64> = rx.try_iter().map(|e| e.node.unwrap()).collect();
        assert_eq!(heads, (0..400).collect::<Vec<_>>());
    }

    /// Events are published while the write lock is held (which is what
    /// keeps them in order): a waker finds the session locked.
    #[test]
    fn events_are_published_under_the_write_lock() {
        let dir = tempfile::tempdir().unwrap();
        let h = host(dir.path());
        let lock = Arc::clone(h.session());
        let held = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&held);
        let _rx = h.subscribe(move || {
            seen.lock().unwrap().push(lock.try_read().is_err());
        });
        h.apply(Actor::Human, relabel(0, PhyLabelOp::SetGood))
            .unwrap();
        h.checkout(Actor::Human, None).unwrap();
        assert_eq!(*held.lock().unwrap(), [true, true]);
    }

    /// A head move reports the clusters of the edits it crossed, including
    /// the id a crossed split allocated.
    #[test]
    fn checkout_event_lists_the_touched_clusters() {
        let dir = tempfile::tempdir().unwrap();
        let h = host(dir.path());
        let a = h
            .apply(Actor::Human, relabel(1, PhyLabelOp::SetGood))
            .unwrap();
        let split = CurationCommand::Split {
            cluster: ClusterId(0),
            spike_idx: vec![1],
            new_cluster: ClusterId(u32::MAX),
            by: crate::command::Method::Manual,
        };
        h.apply(Actor::Human, split).unwrap();
        let back = h.checkout(Actor::Human, a.node).unwrap();
        assert_eq!(back.clusters, [ClusterId(0), ClusterId(2)], "the split");
        let root = h.checkout(Actor::Human, None).unwrap();
        assert_eq!(root.clusters, [ClusterId(1)], "the relabel");
        let fwd = h.checkout(Actor::Human, a.node).unwrap();
        assert_eq!(fwd.clusters, [ClusterId(1)]);
    }

    /// Moving between sibling split branches that allocate the same id for
    /// different spikes (the cluster count does not change) still names it.
    #[test]
    fn same_size_checkout_between_split_branches_names_the_child() {
        let dir = tempfile::tempdir().unwrap();
        let h = host(dir.path());
        let split = |i| CurationCommand::Split {
            cluster: ClusterId(0),
            spike_idx: vec![i],
            new_cluster: ClusterId(u32::MAX),
            by: crate::command::Method::Manual,
        };
        let a = h.apply(Actor::Human, split(1)).unwrap();
        h.checkout(Actor::Human, None).unwrap();
        h.apply(Actor::Human, split(0)).unwrap();
        let ev = h.checkout(Actor::Human, a.node).unwrap();
        assert_eq!(ev.clusters, [ClusterId(0), ClusterId(2)]);
    }

    /// Undoing a split names the child id it frees, as the split named it.
    #[test]
    fn undo_of_a_split_reports_the_freed_id() {
        let dir = tempfile::tempdir().unwrap();
        let h = host(dir.path());
        let split = CurationCommand::Split {
            cluster: ClusterId(0),
            spike_idx: vec![1],
            new_cluster: ClusterId(u32::MAX),
            by: crate::command::Method::Manual,
        };
        let done = h.apply(Actor::Human, split).unwrap();
        assert!(done.clusters.contains(&ClusterId(2)));
        let undone = h.apply(Actor::Human, CurationCommand::Undo).unwrap();
        assert!(undone.clusters.contains(&ClusterId(2)), "{undone:?}");
    }

    /// The check runs under the apply's write lock: an edit that lands
    /// between a guest's cursor read and its apply makes the check fail.
    #[test]
    fn apply_if_checks_under_the_write_lock() {
        let dir = tempfile::tempdir().unwrap();
        let h = host(dir.path());
        let seen = h.read().version();
        h.apply(Actor::Human, relabel(0, PhyLabelOp::SetGood))
            .unwrap(); // host edit lands
        let refused = h.apply_if(Actor::Human, relabel(1, PhyLabelOp::SetNoise), |s| {
            anyhow::ensure!(s.version() == seen, "stale");
            Ok(())
        });
        assert_eq!(refused.unwrap_err().to_string(), "stale");
        assert_eq!(h.read().label(ClusterId(1)), Some(0), "nothing applied");
        h.apply_if(Actor::Human, relabel(1, PhyLabelOp::SetNoise), |_| Ok(()))
            .unwrap();
    }

    /// Tag commands carry a replacement list, so they must be built from the
    /// state the apply sees: a tag edit that lands between reading the
    /// session and applying survives accept and reject when `apply_built`
    /// builds under the lock, and is overwritten when built from a stale read.
    #[test]
    fn apply_built_keeps_a_tag_edit_that_landed_first() {
        use crate::proposals::{Action, Proposal, Source};
        let tag = |c: u32, t: &str| CurationCommand::Tag {
            cluster: ClusterId(c),
            tags: vec![t.into()],
        };
        let p = Proposal::new(
            Source::Agent,
            Action::Merge {
                clusters: vec![ClusterId(0), ClusterId(1)],
            },
            0.5,
            vec![],
            Default::default(),
        );
        for accept in [true, false] {
            let build = |s: &Session<Stub>| {
                let cmds = if accept {
                    p.to_commands(s)
                } else {
                    p.reject_commands(s)
                };
                CurationCommand::batch(cmds)
            };
            // Old flow: commands from a read, a tag edit lands, then apply.
            let dir = tempfile::tempdir().unwrap();
            let h = host(dir.path());
            let stale = build(&h.read());
            h.apply(
                Actor::Agent {
                    client: "mcp".into(),
                },
                tag(0, "mine"),
            )
            .unwrap();
            h.apply(Actor::Human, stale.unwrap()).unwrap();
            assert!(
                !h.read().tags(ClusterId(0)).contains(&"mine".to_owned()),
                "a stale build overwrites the tag"
            );
            // New flow: the builder runs under the write lock, after the edit.
            let dir = tempfile::tempdir().unwrap();
            let h = host(dir.path());
            h.apply(
                Actor::Agent {
                    client: "mcp".into(),
                },
                tag(0, "mine"),
            )
            .unwrap();
            h.apply_built(Actor::Human, |s| {
                assert!(h.session().try_read().is_err(), "write lock is held");
                Ok(build(s))
            })
            .unwrap();
            assert!(
                h.read().tags(ClusterId(0)).contains(&"mine".to_owned()),
                "accept={accept}: the tag edit survives"
            );
        }
    }

    /// A proposal still `Pending` in the audit log when the host closed
    /// comes back as a card (split basis intact) on the next open; a decided
    /// one does not, and restoring twice does not duplicate.
    #[test]
    fn pending_proposals_survive_a_restart() {
        use crate::proposals::{self, Source};
        let dir = tempfile::tempdir().unwrap();
        let new = |action| Proposal::new(Source::Agent, action, 0.5, vec![], Default::default());
        let mut split = new(Action::Split {
            cluster: ClusterId(0),
            spike_idx: vec![0],
        });
        let accept = new(Action::Accept {
            cluster: ClusterId(1),
        });
        let (split_id, accept_id) = (split.id, accept.id);
        let first = host(dir.path());
        // The proposer stamps the basis when it parses, before the audit line.
        split.basis = Some(spike_basis(&first.read(), ClusterId(0)));
        for p in [split, accept] {
            proposals::append(dir.path(), &p).unwrap();
            first.propose(p);
        }
        proposals::record_outcome(dir.path(), accept_id, Outcome::Rejected).unwrap();
        let basis = first.proposals()[0].basis.clone();
        assert!(basis.is_some());
        drop(first);

        let second = host(dir.path());
        assert!(second.proposals().is_empty(), "a new host starts empty");
        second.restore_proposals(dir.path());
        second.restore_proposals(dir.path());
        let back = second.proposals();
        assert_eq!(back.len(), 1, "only the undecided one, once");
        assert_eq!((back[0].id, back[0].basis.clone()), (split_id, basis));
    }

    /// An agent edit that passed an outer Direct check and waited on the
    /// session write lock must still be refused once the human flips to
    /// ProposeOnly before the write lock is released.
    #[test]
    fn in_flight_agent_apply_is_refused_after_policy_switches_to_propose_only() {
        let dir = tempfile::tempdir().unwrap();
        let h = std::sync::Arc::new(host(dir.path()));
        let guard = h.write();
        let h2 = std::sync::Arc::clone(&h);
        let handle = std::thread::spawn(move || {
            h2.apply(
                Actor::Agent {
                    client: "bot".into(),
                },
                CurationCommand::Relabel {
                    cluster: ClusterId(0),
                    op: PhyLabelOp::SetGood,
                },
            )
        });
        std::thread::sleep(std::time::Duration::from_millis(20));
        h.set_policy(AgentPolicy::ProposeOnly);
        drop(guard);
        let res = handle.join().unwrap();
        assert!(
            res.is_err(),
            "in-flight agent apply must be refused under ProposeOnly"
        );
        assert_eq!(h.read().label(ClusterId(0)), Some(0));
    }
}
