//! A tab owns both ends of its refit lifecycle. Only the worker touches the
//! blocking client; closing the tab or changing endpoints drops the channels,
//! so even a late reply cannot reach another dataset.

use anyhow::{bail, Context, Result};
use egui::{Context as EguiContext, Ui};
use sorrel_data::session::ApplyPhyLabel;
use sorrel_data::{CurationCommand, HostEvent, Session, SessionHost};
use sorrel_io::{
    janus::Component, DataProvider, RefitClient, RefitConfig, RefitPatch, RefitWindowRequest,
};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, RwLock, Weak};

enum Target {
    Component(i64),
    Physical(CurationCommand),
}

struct Request {
    version: u64,
    seq: u64,
    target: Target,
}

impl Request {
    fn prepare<P: ApplyPhyLabel>(
        &self,
        shared: &Weak<RwLock<Session<P>>>,
    ) -> Result<RefitWindowRequest> {
        let session = shared.upgrade().context("Dataset closed")?;
        let s = crate::jobs::read(&session);
        anyhow::ensure!(
            self.version == s.version(),
            "Session changed; ignored stale refit."
        );
        match &self.target {
            Target::Physical(cmd) => s.physical_refit(cmd),
            Target::Component(id) => {
                let c = s.provider.generative().unwrap().component(*id)?;
                let mut window = RefitWindowRequest {
                    segment_id: c.segment_id,
                    t_start: c.t_start.try_into()?,
                    t_stop: c.t_stop.try_into()?,
                    component_id: Some(*id),
                    ..Default::default()
                };
                s.prepare_refit(&mut window)?;
                Ok(window)
            }
        }
    }
}

pub(crate) struct Completed {
    version: u64,
    seq: u64,
    window: RefitWindowRequest,
    patch: RefitPatch,
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Connecting,
    Ready,
    Running(u64),
    Stale,
}

struct Worker {
    phase: Phase,
    send: Sender<Request>,
    replies: Receiver<Result<Option<Completed>>>,
}

impl Worker {
    fn start<P: ApplyPhyLabel>(
        ctx: EguiContext,
        config: RefitConfig,
        session: Weak<RwLock<Session<P>>>,
    ) -> Result<Self> {
        let (send, requests) = channel::<Request>();
        let (tx, replies) = channel();
        std::thread::Builder::new()
            .name("janus-refit".into())
            .spawn(move || {
                let publish = |reply| {
                    let sent = tx.send(reply).is_ok();
                    ctx.request_repaint_of(egui::ViewportId::ROOT);
                    sent
                };
                let connect = || match (&config.cmd, &config.socket) {
                    (Some(cmd), None) => RefitClient::spawn(cmd),
                    (None, Some(socket)) => RefitClient::connect_unix(socket),
                    _ => bail!("expected one refit command or socket"),
                };
                let mut client = match connect() {
                    Ok(client) => client,
                    Err(err) => {
                        publish(Err(err));
                        return;
                    }
                };
                let health = client.health().context("refit health check").map(|_| None);
                let healthy = health.is_ok();
                if publish(health) && healthy {
                    for request in requests {
                        // Preparing a first request can scan all alternatives.
                        // Release the session read lock before any RPC.
                        let reply = request.prepare(&session).and_then(|window| {
                            let patch = client.refit_window(&window)?;
                            Ok(Some(Completed {
                                version: request.version,
                                seq: request.seq,
                                window,
                                patch,
                            }))
                        });
                        if !publish(reply) {
                            break;
                        }
                    }
                }
                if config.cmd.is_some() {
                    if let Err(err) = client.shutdown() {
                        log::warn!("Janus refit shutdown: {err:#}");
                    }
                }
            })
            .context("start refit worker")?;
        Ok(Self {
            phase: Phase::Connecting,
            send,
            replies,
        })
    }
}

#[derive(Default)]
pub(crate) struct Refit {
    config: RefitConfig,
    from_manifest: bool,
    worker: Option<Worker>,
    error: Option<String>,
    delta: Option<f64>,
    /// Sampled alongside the session shown in the inspector.
    pub(crate) frame_seq: u64,
    applied_seq: u64,
}

impl Refit {
    pub(crate) fn configure<P: ApplyPhyLabel>(
        &mut self,
        ctx: &EguiContext,
        cli: &RefitConfig,
        session: &Arc<RwLock<Session<P>>>,
    ) {
        let shared = crate::settings::shared(ctx);
        let settings = shared.lock().unwrap();
        let trusted = if cli == &RefitConfig::default() {
            &settings.settings.refit
        } else {
            cli
        };
        let changed = if self.from_manifest {
            trusted != &RefitConfig::default()
        } else {
            self.config != *trusted
        };
        if changed {
            *self = Self {
                config: trusted.clone(),
                ..Default::default()
            };
        }
        drop(settings);
        if self.worker.is_none() && self.error.is_none() && self.config != RefitConfig::default() {
            match Worker::start(ctx.clone(), self.config.clone(), Arc::downgrade(session)) {
                Ok(worker) => self.worker = Some(worker),
                Err(err) => self.error = Some(format!("{err:#}")),
            }
        }
    }

    pub(crate) fn ready(&self) -> bool {
        self.worker
            .as_ref()
            .is_some_and(|w| w.phase == Phase::Ready)
    }

    pub(super) fn busy(&self) -> bool {
        self.worker.is_some() && !self.ready()
    }

    pub(crate) fn physical(&mut self, version: u64, seq: u64, cmd: CurationCommand) {
        self.submit(Request {
            version,
            seq,
            target: Target::Physical(cmd),
        });
    }

    fn submit(&mut self, request: Request) {
        self.delta = None;
        self.error = None;
        let worker = self.worker.as_mut().unwrap();
        let seq = request.seq;
        if worker.send.send(request).is_ok() {
            worker.phase = Phase::Running(seq);
        } else {
            self.worker = None;
            self.error = Some("Refit worker stopped".into());
        }
    }

    /// The local reply is published as a remote edit. Ignore its echo so it
    /// neither clears Δ L2 nor changes the user's selection.
    pub(crate) fn observe_event(&mut self, event: &HostEvent) -> bool {
        if event.seq == self.applied_seq {
            return true;
        }
        self.delta = None;
        if let Some(worker) = &mut self.worker {
            // Older events (including the physical request) may still be queued.
            if matches!(worker.phase, Phase::Running(seq) if event.seq > seq) {
                worker.phase = Phase::Stale;
            }
        }
        false
    }

    pub(crate) fn poll(&mut self) -> Option<Completed> {
        let worker = self.worker.as_mut()?;
        let reply = match worker.replies.try_recv() {
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => {
                self.worker = None;
                self.error = Some("Refit worker stopped".into());
                return None;
            }
            Ok(reply) => reply,
        };
        if worker.phase == Phase::Stale {
            worker.phase = Phase::Ready;
            self.error = Some("Session changed; ignored stale refit.".into());
            return None;
        }
        match reply {
            Ok(completed) => {
                worker.phase = Phase::Ready;
                completed
            }
            Err(err) => {
                if worker.phase == Phase::Connecting {
                    self.worker = None;
                } else {
                    worker.phase = Phase::Ready;
                }
                self.error = Some(format!("{err:#}"));
                None
            }
        }
    }

    pub(crate) fn apply<P: ApplyPhyLabel>(
        &mut self,
        host: &SessionHost<P>,
        fit: Completed,
    ) -> bool {
        let delta = fit.patch.residual_l2_after - fit.patch.residual_l2_before;
        match host.apply_refit(fit.version, fit.seq, &fit.window, fit.patch) {
            Ok(event) => {
                self.applied_seq = event.seq;
                self.delta = Some(delta);
                true
            }
            Err(err) => {
                self.error = Some(format!("{err:#}"));
                false
            }
        }
    }

    pub(super) fn status(&self, ui: &mut Ui) {
        if self.busy() {
            ui.spinner();
            if self.worker.as_ref().unwrap().phase == Phase::Connecting {
                ui.label("Checking refit service…");
            } else {
                ui.label("Refitting window…");
            }
        } else if let Some(err) = &self.error {
            ui.colored_label(ui.visuals().error_fg_color, format!("Refit: {err}"));
        } else if let Some(delta) = self.delta {
            ui.label(format!("Δ L2 = {delta:+.6}"))
                .on_hover_text("Residual L2 after − before the last refit");
        } else if self.ready() {
            ui.label("Refit connected");
        }
    }

    pub(super) fn inspector<P: DataProvider>(
        &mut self,
        ui: &mut Ui,
        session: &Session<P>,
        pending: &[CurationCommand],
    ) {
        if self.config == RefitConfig::default() {
            let manifest = session.provider.generative().unwrap().manifest();
            if let Some(config) = &manifest.refit {
                ui.collapsing("Untrusted refit suggestion", |ui| {
                    ui.label("This bundle suggests the following endpoint. Only enable it if you trust the producer and endpoint.");
                    let label = match (&config.cmd, &config.socket) {
                        (Some(cmd), None) => {
                            ui.monospace(format!("Command: {cmd:?}"));
                            "Run this command for this tab"
                        }
                        (None, Some(socket)) => {
                            ui.monospace(format!("Socket: {socket:?}"));
                            "Connect to this socket for this tab"
                        }
                        _ => {
                            ui.weak("Expected a single command or socket.");
                            return;
                        }
                    };
                    if ui.button(label).clicked() {
                        self.config = config.clone();
                        self.from_manifest = true;
                        ui.ctx().request_repaint();
                    }
                });
            }
            return;
        }
        ui.horizontal_wrapped(|ui| {
            self.status(ui);
            if self.error.is_some() && ui.button("Reconnect").clicked() {
                self.worker = None;
                self.error = None;
                ui.ctx().request_repaint();
            }
            if self.ready() && !pending.is_empty() {
                ui.menu_button("Refit pending request", |ui| {
                    for cmd in pending {
                        if ui.button(sorrel_data::describe_command(cmd)).clicked() {
                            self.physical(session.version(), self.frame_seq, cmd.clone());
                            ui.close();
                            break;
                        }
                    }
                });
            }
        });
    }

    pub(super) fn component<P: DataProvider>(
        &mut self,
        ui: &mut Ui,
        s: &Session<P>,
        c: &Component,
    ) {
        if ui
            .add_enabled(self.ready(), egui::Button::new("Refit Window"))
            .on_disabled_hover_text("Requires a connected, idle Janus refit service. See Settings.")
            .on_hover_text(format!(
                "Segment {} · [{}, {})",
                c.segment_id, c.t_start, c.t_stop
            ))
            .clicked()
        {
            self.submit(Request {
                version: s.version(),
                seq: self.frame_seq,
                target: Target::Component(c.component_id),
            });
        }
    }
}
