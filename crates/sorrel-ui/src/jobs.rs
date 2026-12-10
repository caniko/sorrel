//! Background jobs: run a closure against the shared session on a worker
//! thread, hand the result back to the UI thread, and drop it if the
//! inputs it was computed for are no longer what the UI wants.
//!
//! The session lives behind an `Arc<RwLock<_>>`. Session jobs hold a read lock
//! for the duration of one job; a curation command takes the write lock
//! and therefore waits for in-flight jobs — the UI cancels them first and
//! jobs poll the cancel flag between steps, so that wait stays short.
//! Geometry/hit-test/render previews use `spawn_owned` / `ensure_owned` over
//! immutable snapshots instead, so they never hold this lock during curation.
//!
//! ponytail: a job that ignores the flag inside a long sorrel-data call
//! (`rank_merge_candidates` on 1k+ clusters) can still hold the write
//! lock off for seconds; the upgrade path is a cancel parameter inside
//! those ranking loops.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

/// Read-lock helper that survives a poisoned lock (a panicking worker
/// must not take the UI down with it).
pub fn read<S>(lock: &RwLock<S>) -> RwLockReadGuard<'_, S> {
    lock.read().unwrap_or_else(|p| p.into_inner())
}

pub fn write<S>(lock: &RwLock<S>) -> RwLockWriteGuard<'_, S> {
    lock.write().unwrap_or_else(|p| p.into_inner())
}

/// What a view needs to start a job: the shared session and a way to
/// wake the UI when the result lands.
pub struct JobCtx<S> {
    pub session: Arc<RwLock<S>>,
    pub egui: egui::Context,
}

impl<S> JobCtx<S> {
    pub fn repaint(&self) -> impl Fn() + Send + 'static {
        let ctx = self.egui.clone();
        move || ctx.request_repaint()
    }
}

/// One in-flight computation keyed by the inputs it was started for.
pub struct Job<K, T> {
    key: K,
    rx: Receiver<T>,
    cancel: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

pub(crate) enum JobPoll<T> {
    Pending,
    Ready(T),
    Disconnected,
}

fn run_worker<T>(
    tx: Sender<T>,
    cancel: &AtomicBool,
    done: &AtomicBool,
    repaint: impl FnOnce(),
    work: impl FnOnce() -> Option<T>,
) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if cancel.load(Ordering::Relaxed) {
            return;
        }
        if let Some(out) = work().filter(|_| !cancel.load(Ordering::Relaxed)) {
            let _ = tx.send(out);
        }
    }));
    // Publish the result or disconnection before waking the UI. The owning
    // pane may be hidden, so clearing "working…" must not depend on polling.
    drop(tx);
    done.store(true, Ordering::Release);
    repaint();
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
}

impl<K, T> Job<K, T> {
    /// Work on an owned immutable snapshot, without holding the session's
    /// read lock. Preview work must never delay a curation write.
    pub fn spawn_owned<F>(key: K, repaint: impl Fn() + Send + 'static, f: F) -> Self
    where
        T: Send + 'static,
        F: FnOnce(&AtomicBool) -> T + Send + 'static,
    {
        let cancel = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        let flag = Arc::clone(&cancel);
        let finished = Arc::clone(&done);
        let handle = std::thread::Builder::new()
            .name("sorrel-preview".into())
            .spawn(move || run_worker(tx, &flag, &finished, repaint, || Some(f(&flag))))
            .expect("spawn sorrel preview thread");
        Self {
            key,
            rx,
            cancel,
            done,
            handle: Some(handle),
        }
    }

    /// Spawn `f` on a worker thread holding a read lock on `session`.
    /// `repaint` is called when the worker finishes so an idle UI wakes up.
    pub fn spawn<S, F>(
        key: K,
        session: Arc<RwLock<S>>,
        repaint: impl Fn() + Send + 'static,
        f: F,
    ) -> Self
    where
        S: Send + Sync + 'static,
        T: Send + 'static,
        F: FnOnce(&S, &AtomicBool) -> T + Send + 'static,
    {
        let cancel = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        let flag = Arc::clone(&cancel);
        let finished = Arc::clone(&done);
        let handle = std::thread::Builder::new()
            .name("sorrel-job".into())
            .spawn(move || {
                run_worker(tx, &flag, &finished, repaint, || {
                    let guard = read(&session);
                    // Acquiring the lock can outlast cancellation.
                    (!flag.load(Ordering::Relaxed)).then(|| f(&guard, &flag))
                })
            })
            .expect("spawn sorrel job thread");
        Self {
            key,
            rx,
            cancel,
            done,
            handle: Some(handle),
        }
    }

    pub fn key(&self) -> &K {
        &self.key
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    /// Cancel and wait for worker cleanup. Ordinary job drops do not wait.
    pub fn cancel_and_join(&mut self) {
        self.cancel();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

    pub fn is_running(&self) -> bool {
        !self.done.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn settle_test_job(&self) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while self.is_running() {
            assert!(Instant::now() < deadline, "worker did not finish");
            std::thread::yield_now();
        }
    }

    /// The result, once the worker delivered it.
    pub fn try_take(&self) -> Option<T> {
        match self.poll_result() {
            JobPoll::Ready(value) => Some(value),
            JobPoll::Pending | JobPoll::Disconnected => None,
        }
    }

    pub(crate) fn poll_result(&self) -> JobPoll<T> {
        match self.rx.try_recv() {
            Ok(value) => JobPoll::Ready(value),
            Err(TryRecvError::Empty) => JobPoll::Pending,
            Err(TryRecvError::Disconnected) => JobPoll::Disconnected,
        }
    }
}

impl<K, T> Drop for Job<K, T> {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Last computed value plus, possibly, a job computing the next one.
pub struct Memo<K, T> {
    value: Option<(K, T)>,
    /// One superseded value, kept only with [`Memo::with_history`]: Undo
    /// restores an earlier key and must not recompute it from scratch.
    previous: Option<(K, T)>,
    history: bool,
    job: Option<Job<K, Option<T>>>,
    failed_key: Option<K>,
}

impl<K, T> Default for Memo<K, T> {
    fn default() -> Self {
        Self {
            value: None,
            previous: None,
            history: false,
            job: None,
            failed_key: None,
        }
    }
}

impl<K: PartialEq + Clone, T> Memo<K, T> {
    /// Keep the value a newer one supersedes, so flipping back to it is
    /// instant. Opt-in because a value can be large.
    pub fn with_history() -> Self {
        Self {
            history: true,
            ..Self::default()
        }
    }

    /// Take a finished job's value; with history, keep the value it replaces.
    fn settle_job(&mut self, cacheable: impl FnOnce(&T) -> bool) -> Option<(K, T)> {
        let job = self.job.as_ref()?;
        let value = match job.poll_result() {
            JobPoll::Pending => return None,
            JobPoll::Ready(value) => value,
            JobPoll::Disconnected => {
                self.failed_key = Some(job.key().clone());
                self.job = None;
                return None;
            }
        };
        let key = job.key().clone();
        self.job = None;
        let value = value?;
        if !cacheable(&value) {
            return Some((key, value));
        }
        if let Some(old) = self.value.take() {
            if self.history && old.0 != key {
                self.previous = Some(old);
            }
        }
        self.value = Some((key, value));
        None
    }

    /// Make a kept superseded value current again (Undo), cancelling any job
    /// chasing the key we just left.
    fn recall_previous(&mut self, key: &K) -> bool {
        if self.previous.as_ref().is_some_and(|(k, _)| k == key) {
            std::mem::swap(&mut self.value, &mut self.previous);
            self.job = None;
            true
        } else {
            false
        }
    }

    /// As `ensure`, but the closure owns its inputs and takes no session lock.
    pub fn ensure_owned<F>(
        &mut self,
        key: K,
        repaint: impl Fn() + Send + 'static,
        f: F,
    ) -> Option<&T>
    where
        T: Send + 'static,
        F: FnOnce(&AtomicBool) -> T + Send + 'static,
    {
        self.ensure_owned_optional(key, repaint, move |cancel| Some(f(cancel)))
    }

    /// `None` means superseded: never admit it to current or Undo history.
    pub fn ensure_owned_optional<F>(
        &mut self,
        key: K,
        repaint: impl Fn() + Send + 'static,
        f: F,
    ) -> Option<&T>
    where
        T: Send + 'static,
        F: FnOnce(&AtomicBool) -> Option<T> + Send + 'static,
    {
        self.settle_job(|_| true);
        if self.failed_key.as_ref() == Some(&key) {
            return None;
        }
        self.failed_key = None;
        if self.value.as_ref().is_some_and(|(k, _)| *k == key) {
            self.job = None;
            return self.value.as_ref().map(|(_, value)| value);
        }
        if self.recall_previous(&key) {
            return self.value.as_ref().map(|(_, value)| value);
        }
        if !matches!(&self.job, Some(job) if *job.key() == key) {
            self.job = Some(Job::spawn_owned(key, repaint, f));
        }
        None
    }

    pub fn new() -> Self {
        Self::default()
    }

    /// Make sure a value for `key` exists or is being computed. Returns
    /// the value when it is current; use [`Self::pending`] to tell whether
    /// a job is still running. A finished job for another key is kept so
    /// flipping back to it is instant, but a new job is started.
    pub fn ensure<S, F>(
        &mut self,
        key: K,
        session: &Arc<RwLock<S>>,
        repaint: impl Fn() + Send + 'static,
        f: F,
    ) -> Option<&T>
    where
        S: Send + Sync + 'static,
        T: Send + 'static,
        F: FnOnce(&S, &AtomicBool) -> T + Send + 'static,
    {
        self.ensure_optional(key, session, repaint, move |s, cancel| Some(f(s, cancel)))
    }

    pub fn ensure_optional<S, F>(
        &mut self,
        key: K,
        session: &Arc<RwLock<S>>,
        repaint: impl Fn() + Send + 'static,
        f: F,
    ) -> Option<&T>
    where
        S: Send + Sync + 'static,
        T: Send + 'static,
        F: FnOnce(&S, &AtomicBool) -> Option<T> + Send + 'static,
    {
        self.ensure_classified(key, session, repaint, f, |_| true)
            .and_then(Result::ok)
    }

    /// Return a transient result once, without putting it in current or
    /// Undo history. Callers can display it and bound any retries separately.
    pub fn ensure_classified<S, F>(
        &mut self,
        key: K,
        session: &Arc<RwLock<S>>,
        repaint: impl Fn() + Send + 'static,
        f: F,
        cacheable: impl FnOnce(&T) -> bool,
    ) -> Option<Result<&T, T>>
    where
        S: Send + Sync + 'static,
        T: Send + 'static,
        F: FnOnce(&S, &AtomicBool) -> Option<T> + Send + 'static,
    {
        let transient = self.settle_job(cacheable);
        if self.failed_key.as_ref() == Some(&key) {
            return None;
        }
        self.failed_key = None;
        if let Some((_, value)) = transient.filter(|(k, _)| *k == key) {
            return Some(Err(value));
        }
        if self.value.as_ref().is_some_and(|(k, _)| *k == key) {
            // Current: drop any job still chasing an older key.
            self.job = None;
            return self.value.as_ref().map(|(_, v)| Ok(v));
        }
        if self.recall_previous(&key) {
            return self.value.as_ref().map(|(_, v)| Ok(v));
        }
        if !matches!(&self.job, Some(j) if *j.key() == key) {
            self.job = Some(Job::spawn(key, Arc::clone(session), repaint, f));
        }
        None
    }

    /// The last value regardless of key (for views that prefer stale data
    /// over nothing while recomputing).
    pub fn last(&self) -> Option<&T> {
        self.value.as_ref().map(|(_, v)| v)
    }

    /// The key of the value returned by `last()`, even while another key loads.
    pub fn last_key(&self) -> Option<&K> {
        self.value.as_ref().map(|(k, _)| k)
    }

    pub fn pending(&self) -> bool {
        self.job.as_ref().is_some_and(Job::is_running)
    }

    #[cfg(test)]
    pub(crate) fn requested_key(&self) -> Option<&K> {
        self.job
            .as_ref()
            .map(Job::key)
            .or_else(|| self.value.as_ref().map(|(key, _)| key))
    }

    /// Cancel the running job (before a curation write) and forget the
    /// values so the next `ensure` recomputes.
    pub fn invalidate(&mut self) {
        self.job = None;
        self.value = None;
        self.previous = None;
        self.failed_key = None;
    }

    /// Cancel the running job but keep the value.
    pub fn cancel(&mut self) {
        self.job = None;
    }

    #[cfg(test)]
    pub(crate) fn settle_test_job(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while self.job.is_some() {
            assert!(Instant::now() < deadline, "worker did not finish");
            self.settle_job(|_| true);
            std::thread::yield_now();
        }
    }
}

const TRACE_RETRIES: usize = 5;
const TRACE_RETRY_DELAY: Duration = Duration::from_millis(100);

/// Keep partial trace results separate from the permanent cache. Recent
/// failed keys remember their retry budget even when hover changes keys.
pub(crate) struct TraceRetries<K, T>(Vec<(K, Instant, usize, T)>);

impl<K, T> Default for TraceRetries<K, T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<K: PartialEq, T> TraceRetries<K, T> {
    pub fn partial(&self, key: &K) -> Option<&T> {
        self.0.iter().find(|(k, ..)| k == key).map(|e| &e.3)
    }

    pub fn ready(&self, key: &K, now: Instant, ctx: Option<&egui::Context>) -> bool {
        let Some((_, next, failures, _)) = self.0.iter().find(|(k, ..)| k == key) else {
            return true;
        };
        if *failures > TRACE_RETRIES {
            return false;
        }
        if let Some(delay) = next.checked_duration_since(now).filter(|d| !d.is_zero()) {
            if let Some(ctx) = ctx {
                ctx.request_repaint_after(delay);
            }
            return false;
        }
        true
    }

    pub fn exhausted(&self, key: &K) -> bool {
        self.0
            .iter()
            .any(|(k, _, failures, _)| k == key && *failures > TRACE_RETRIES)
    }

    pub fn missed(
        &mut self,
        key: K,
        now: Instant,
        fetching: bool,
        partial: T,
        score: impl Fn(&T) -> usize,
    ) {
        let (failures, partial) = if let Some(i) = self.0.iter().position(|(k, ..)| *k == key) {
            let (_, _, failures, old) = self.0.remove(i);
            (
                failures,
                if score(&old) >= score(&partial) {
                    old
                } else {
                    partial
                },
            )
        } else {
            if self.0.len() == 16 {
                self.0.remove(0);
            }
            (0, partial)
        };
        let failures = failures + usize::from(!fetching);
        let delay = if fetching {
            TRACE_RETRY_DELAY
        } else {
            TRACE_RETRY_DELAY * (1 << (failures - 1).min(5))
        };
        self.0.push((key, now + delay, failures, partial));
    }

    pub fn clear(&mut self, key: &K) {
        self.0.retain(|(k, ..)| k != key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn wait_until(mut f: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !f() {
            assert!(Instant::now() < deadline, "timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn trace_retries_back_off_and_stop_per_key_without_losing_partial() {
        let mut retry = TraceRetries::default();
        let now = Instant::now();
        assert!(retry.ready(&1, now, None));
        for n in 0..=TRACE_RETRIES {
            let now = now + Duration::from_secs(10 * n as u64);
            assert!(retry.ready(&1, now, None));
            retry.missed(1, now, false, 11 - n, |&size| size);
            assert!(!retry.ready(&1, now, None));
            assert!(retry.ready(&2, now, None));
        }
        assert!(retry.exhausted(&1));
        assert!(!retry.ready(&1, now + Duration::from_secs(1000), None));
        assert_eq!(retry.partial(&1), Some(&11));
        retry.clear(&1);
        assert!(retry.ready(&1, now, None));
    }

    #[test]
    fn in_flight_trace_fetches_do_not_spend_the_terminal_retry_budget() {
        let mut retry = TraceRetries::default();
        let mut now = Instant::now();
        for _ in 0..(TRACE_RETRIES * 3) {
            assert!(retry.ready(&1, now, None));
            retry.missed(1, now, true, 10, |&size| size);
            assert!(!retry.ready(&1, now, None));
            assert!(!retry.exhausted(&1));
            now += TRACE_RETRY_DELAY;
        }
        // The fetch can finish and the next attempt is still allowed.
        assert!(retry.ready(&1, now, None));
        assert_eq!(retry.partial(&1), Some(&10));
        // Only subsequent misses without an active fetch count.
        for _ in 0..=TRACE_RETRIES {
            assert!(retry.ready(&1, now, None));
            retry.missed(1, now, false, 0, |&size| size);
            now += Duration::from_secs(10);
        }
        assert!(retry.exhausted(&1));
    }

    #[test]
    fn finished_hidden_memo_is_not_pending_and_can_still_settle() {
        let mut memo = Memo::new();
        let (repaint_tx, repaint_rx) = channel();
        let (release_tx, release_rx) = channel();
        assert!(memo
            .ensure_owned(
                1,
                move || repaint_tx.send(()).unwrap(),
                move |_| {
                    release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    42
                },
            )
            .is_none());
        assert!(memo.pending());
        release_tx.send(()).unwrap();
        repaint_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(!memo.pending());
        assert!(memo.job.is_some() && memo.last().is_none());
        memo.settle_test_job();
        assert_eq!(memo.last(), Some(&42));
    }

    #[test]
    fn a_worker_without_a_result_clears_pending_and_repaints() {
        let (tx, rx) = channel::<Option<u32>>();
        let cancel = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let mut memo = Memo {
            job: Some(Job {
                key: 1,
                rx,
                cancel: Arc::clone(&cancel),
                done: Arc::clone(&done),
                handle: None,
            }),
            ..Memo::default()
        };
        assert!(memo.pending());
        let mut repainted = false;
        run_worker(
            tx,
            &cancel,
            &done,
            || {
                repainted = true;
                assert!(!memo.pending());
                assert!(memo.job.is_some());
            },
            || None,
        );
        assert!(repainted);
        memo.settle_test_job();
        assert!(memo.last().is_none());
    }

    #[test]
    fn a_worker_cancelled_before_start_reports_completion() {
        let (tx, rx) = channel::<()>();
        let cancel = AtomicBool::new(true);
        let done = AtomicBool::new(false);
        run_worker(
            tx,
            &cancel,
            &done,
            || {
                assert!(done.load(Ordering::Acquire));
                assert_eq!(rx.try_recv(), Err(TryRecvError::Disconnected));
            },
            || panic!("cancelled work must not start"),
        );
        assert!(done.load(Ordering::Acquire));
    }

    #[test]
    fn panicking_worker_wakes_the_ui_and_memo_clears_the_disconnected_job() {
        let mut memo: Memo<u32, u32> = Memo::new();
        let (repaint_tx, repaint_rx) = channel();
        let (start_tx, start_rx) = channel();
        memo.ensure_owned(
            1,
            move || repaint_tx.send(()).unwrap(),
            move |_| {
                start_rx.recv().unwrap();
                panic!("test worker panic");
            },
        );
        memo.settle_job(|_| true);
        assert!(memo.pending(), "an empty channel is not a disconnection");
        start_tx.send(()).unwrap();
        repaint_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(!memo.pending());
        assert!(memo.job.is_some());
        memo.settle_job(|_| true);
        assert!(memo.job.is_none());
        assert!(memo.last().is_none());

        for _ in 0..3 {
            assert_eq!(memo.ensure_owned(1, || {}, |_| 0), None);
            assert!(memo.job.is_none());
        }
        memo.ensure_owned(2, || {}, |_| 21);
        memo.settle_test_job();
        assert_eq!(memo.last(), Some(&21));
        memo.ensure_owned(1, || {}, |_| 42);
        memo.settle_test_job();
        assert_eq!(memo.last(), Some(&42));
    }

    #[test]
    fn classified_memo_retries_a_failed_key_only_after_invalidation() {
        let session = Arc::new(RwLock::new(()));
        let mut memo: Memo<u32, u32> = Memo::new();
        memo.ensure(1, &session, || {}, |_, _| panic!("test worker panic"));
        memo.settle_test_job();
        assert_eq!(memo.ensure(1, &session, || {}, |_, _| 0), None);
        assert!(memo.job.is_none());

        memo.invalidate();
        memo.ensure(1, &session, || {}, |_, _| 42);
        memo.settle_test_job();
        assert_eq!(memo.last(), Some(&42));
    }

    #[test]
    fn memo_delivers_result_and_discards_stale_key() {
        let session = Arc::new(RwLock::new(10u32));
        let mut memo: Memo<u32, u32> = Memo::new();
        // First ask: spawns, nothing yet.
        assert!(memo.ensure(1, &session, || {}, |s, _| *s * 2).is_none());
        wait_until(|| memo.ensure(1, &session, || {}, |s, _| *s * 2).is_some());
        assert_eq!(memo.last(), Some(&20));
        // Different key: the old value is not reported as current.
        assert!(memo.ensure(2, &session, || {}, |s, _| *s * 3).is_none());
        wait_until(|| memo.ensure(2, &session, || {}, |s, _| *s * 3) == Some(&30));
    }

    #[test]
    fn memo_history_reuses_the_previous_value_without_a_job() {
        let session = Arc::new(RwLock::new(10u32));
        let mut memo: Memo<u32, u32> = Memo::with_history();
        assert!(memo.ensure(1, &session, || {}, |s, _| *s).is_none());
        wait_until(|| memo.ensure(1, &session, || {}, |s, _| *s).is_some());
        assert!(memo.ensure(2, &session, || {}, |s, _| *s * 2).is_none());
        wait_until(|| memo.ensure(2, &session, || {}, |s, _| *s * 2) == Some(&20));
        // Back to the superseded key (Undo): the value is kept, no job.
        let ran = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&ran);
        let back = memo
            .ensure(
                1,
                &session,
                || {},
                move |s, _| {
                    flag.store(true, Ordering::Relaxed);
                    *s
                },
            )
            .copied();
        assert_eq!(back, Some(10));
        assert!(!ran.load(Ordering::Relaxed), "must not recompute");
        assert!(!memo.pending());
        // And forward again is still kept too.
        assert_eq!(memo.ensure(2, &session, || {}, |s, _| *s * 2), Some(&20));
    }

    #[test]
    fn a_worker_finishing_after_cancel_cannot_publish_its_old_result() {
        let session = Arc::new(RwLock::new(()));
        let mut memo: Memo<u32, u32> = Memo::new();
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (finished_tx, finished_rx) = std::sync::mpsc::channel();
        memo.ensure(
            1,
            &session,
            || {},
            move |_, cancel| {
                started_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                finished_tx.send(cancel.load(Ordering::Relaxed)).unwrap();
                42
            },
        );
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        memo.cancel();
        release_tx.send(()).unwrap();
        assert!(finished_rx.recv_timeout(Duration::from_secs(5)).unwrap());
        assert!(!memo.pending());
        assert!(
            memo.last().is_none(),
            "the abandoned cut result stays discarded"
        );
    }

    #[test]
    fn owned_preview_does_not_hold_the_session_and_cannot_publish_after_cancel() {
        let session = Arc::new(RwLock::new(10u32));
        let snapshot = *read(&session);
        let mut memo: Memo<u32, u32> = Memo::new();
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (finished_tx, finished_rx) = std::sync::mpsc::channel();
        memo.ensure_owned(
            1,
            || {},
            move |cancel| {
                started_tx.send(()).unwrap();
                release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                finished_tx.send(cancel.load(Ordering::Relaxed)).unwrap();
                snapshot
            },
        );
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        *session
            .try_write()
            .expect("preview must not lock out curation") = 20;
        memo.cancel();
        release_tx.send(()).unwrap();
        assert!(finished_rx.recv_timeout(Duration::from_secs(5)).unwrap());
        assert!(memo.last().is_none());
        wait_until(|| memo.ensure_owned(2, || {}, |_| 20).is_some());
        assert_eq!(memo.last(), Some(&20));
    }

    #[test]
    fn cancel_unblocks_the_writer_and_drops_the_result() {
        let session = Arc::new(RwLock::new(0u32));
        let mut memo: Memo<u32, u32> = Memo::new();
        memo.ensure(
            1,
            &session,
            || {},
            |_, cancel| {
                let start = Instant::now();
                while !cancel.load(Ordering::Relaxed) && start.elapsed() < Duration::from_secs(5) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                42
            },
        );
        // The job holds the read lock; cancelling lets a writer in.
        memo.cancel();
        let t = Instant::now();
        *write(&session) = 5;
        assert!(t.elapsed() < Duration::from_secs(2), "writer was blocked");
        assert!(!memo.pending());
        assert!(memo.last().is_none(), "cancelled result must not land");
    }
}
