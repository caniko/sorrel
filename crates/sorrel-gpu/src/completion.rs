//! Completion notifications for native render loops that can sleep indefinitely
//! between repaints. Submission time, or a poll *before* submit, is not a fence.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

#[derive(Default)]
struct State {
    pending: AtomicUsize,
    stop: AtomicBool,
}

/// One polling thread per profiled device, parked between submissions.
pub struct Completion {
    state: Arc<State>,
    device: wgpu::Device,
    worker: Option<thread::JoinHandle<()>>,
}

impl Completion {
    pub fn new(device: &wgpu::Device) -> Self {
        let state = Arc::new(State::default());
        let flags = state.clone();
        let gpu = device.clone();
        let worker = thread::spawn(move || {
            while !flags.stop.load(Ordering::Acquire) {
                if flags.pending.load(Ordering::Acquire) == 0 {
                    thread::park();
                } else {
                    // The encoder may still be recording. Do not block a UI
                    // submit on a lock held by a synchronous device wait.
                    if let Err(e) = gpu.poll(wgpu::PollType::Poll) {
                        log::error!("frame completion poll: {e}");
                        break;
                    }
                    thread::park_timeout(Duration::from_micros(50));
                }
            }
        });
        Self {
            state,
            device: device.clone(),
            worker: Some(worker),
        }
    }

    /// Register on the actual frame encoder, not the queue's previous submission.
    pub fn track(&self, encoder: &wgpu::CommandEncoder, done: impl FnOnce() + Send + 'static) {
        let state = self.state.clone();
        state.pending.fetch_add(1, Ordering::Release);
        encoder.on_submitted_work_done(move || {
            done();
            state.pending.fetch_sub(1, Ordering::Release);
        });
        self.worker.as_ref().unwrap().thread().unpark();
    }

    /// Drain submitted work before reading the completed samples.
    pub fn drain(&self) -> Result<(), wgpu::PollError> {
        let started = std::time::Instant::now();
        self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(30)),
        })?;
        // A concurrent poll can already have taken a callback out of the
        // device queue without having finished writing its sample.
        while self.state.pending.load(Ordering::Acquire) != 0 {
            if started.elapsed() >= Duration::from_secs(30) {
                return Err(wgpu::PollError::Timeout);
            }
            thread::sleep(Duration::from_micros(50));
        }
        Ok(())
    }
}

impl Drop for Completion {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            worker.thread().unpark();
            let _ = worker.join();
        }
    }
}
