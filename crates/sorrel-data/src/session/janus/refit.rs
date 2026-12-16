//! Live Janus requests carry a snapshot of the active window. Only their
//! validated six-field patches become replayable edits; RPC metadata does not.

use super::*;
use sorrel_io::{RefitPatch, RefitWindowRequest, RescueHint};
use std::ops::Range;

impl BundleState {
    fn next_refit_event_id(&self) -> Result<i64> {
        let trial = self.max_trial_id.get().context("unprepared Janus refit")?;
        self.max_event_id
            .max(*trial)
            .checked_add(1)
            .context("Janus event IDs exhausted")
    }
}

impl<P: DataProvider> Session<P> {
    /// Unresolved physical requests on the applied path, including after undo and reopen.
    pub fn pending_refits(&self) -> Vec<&BundleRecord> {
        crate::bundle::pending_refits(self.bundle_records(), self.provider.generative())
    }
}

impl<P: ApplyPhyLabel> Session<P> {
    fn refit_rows(&self, req: &RefitWindowRequest) -> Result<Range<usize>> {
        ensure!(self.bundle.is_some(), "not a seeded Janus session");
        let model = self.model();
        req.validate(model.manifest().sampling_rate_hz)?;
        let segment = model
            .segments()
            .get(req.segment_id as usize)
            .context("unknown Janus segment")?;
        ensure!(
            req.t_stop as u64 <= segment.n_samples,
            "refit outside segment"
        );
        if let Some(id) = req.component_id {
            ensure!(
                model.component(id)?.segment_id == req.segment_id,
                "wrong refit segment"
            );
        }
        for &unit in req.active_unit_idxs.iter().flatten() {
            self.cluster_for_unit(unit)?;
        }
        for hint in &req.rescue_hints {
            self.cluster_for_unit(hint.unit_idx)?;
            ensure!(
                hint.channel_hint
                    .is_none_or(|ch| ch < self.provider.n_channels()),
                "channel hint outside recording"
            );
        }
        // Two-stage halo: Janus pads the refit voltage slice by `pre_samples + 2`
        // on each side, and untouched neighbors within one more spline support
        // window contribute tails into that padded slice.
        let w = model.template_window();
        let left = (req.t_start as u64).saturating_sub(w.pre_samples as u64 + 2);
        let right = (req.t_stop as u64 + w.pre_samples as u64 + 2).min(segment.n_samples);
        let start = left.saturating_sub(w.post_samples as u64 + 1);
        let stop = (right + w.pre_samples as u64 + 2).min(segment.n_samples);
        model.event_rows(req.segment_id, start, stop)
    }

    pub fn prepare_refit(&self, req: &mut RefitWindowRequest) -> Result<()> {
        let rows = self.refit_rows(req)?;
        let model = self.model();
        let current: Vec<_> = rows.map(|row| model.event(row).unwrap()).collect();
        let mut constrained =
            HashSet::with_capacity(req.forbidden_event_ids.len() + req.pinned_events.len());
        for pin in &req.pinned_events {
            self.cluster_for_unit(pin.unit_idx)?;
        }
        for id in req
            .forbidden_event_ids
            .iter()
            .copied()
            .chain(req.pinned_events.iter().map(|p| p.event_id))
        {
            ensure!(
                constrained.insert(id),
                "repeated refit constraint for event {id}"
            );
        }
        for event in &current {
            if constrained.is_empty() {
                break;
            }
            if (req.t_start..req.t_stop).contains(&(event.sample_index as i64)) {
                constrained.remove(&event.event_id);
            }
        }
        ensure!(
            constrained.is_empty(),
            "inactive event or event outside refit window"
        );
        // Do not parse every trial at bundle open or for every RPC. Even IDs
        // only used by inactive alternatives must be reserved by the client.
        let state = self.bundle.as_ref().unwrap();
        if state.max_trial_id.get().is_none() {
            let mut max = -1;
            for id in 0..model.n_components() {
                for alt in model.component(id as i64)?.alternatives {
                    for event in alt.events {
                        max = max.max(event.event_id);
                    }
                }
            }
            state.max_trial_id.get_or_init(|| max);
        }
        req.min_next_event_id = Some(state.next_refit_event_id()?);
        req.current_events = Some(current);
        Ok(())
    }

    /// Translate a deferred physical command without publishing it. All times
    /// are local to the segment, even when the display concatenates segments.
    pub fn physical_refit(&self, cmd: &CurationCommand) -> Result<RefitWindowRequest> {
        use CurationCommand::*;
        ensure!(self.bundle.is_some(), "not a seeded Janus session");
        let model = self.model();
        let mut req = RefitWindowRequest::default();
        let center = match *cmd {
            PromoteAbstention {
                component_id,
                rejected_seed_id,
                target_unit_idx,
            } => {
                let c = model.component(component_id)?;
                let rejection = c
                    .rejected
                    .iter()
                    .find(|r| r.seed_id == rejected_seed_id && r.is_abstention(&c.status))
                    .context("no matching abstention")?;
                req.segment_id = c.segment_id;
                req.component_id = Some(component_id);
                req.rescue_hints.push(RescueHint {
                    sample_index: rejection.sample_index.try_into()?,
                    unit_idx: target_unit_idx,
                    channel_hint: None,
                    template_version_idx: (target_unit_idx as u32 == rejection.unit_idx)
                        .then_some(rejection.template_version_idx as i32),
                });
                rejection.sample_index
            }
            RequestRescueSpike {
                segment_id,
                sample_index,
                channel_hint,
                target_unit_idx,
            } => {
                self.check_tick(segment_id, sample_index)?;
                req.segment_id = segment_id;
                req.rescue_hints.push(RescueHint {
                    sample_index,
                    unit_idx: target_unit_idx,
                    channel_hint,
                    template_version_idx: None,
                });
                sample_index as u64
            }
            RequestDeleteEvent { event_id } => {
                let e = self.active_event(event_id)?;
                req.segment_id = e.segment_id;
                req.component_id = (e.component_id != -1).then_some(e.component_id);
                req.forbidden_event_ids.push(event_id);
                e.sample_index
            }
            _ => bail!("expected a Janus physical request"),
        };
        let bounds = if let Some(id) = req.component_id {
            let c = model.component(id)?;
            c.t_start.min(center)..c.t_stop.max(center + 1)
        } else {
            let w = model.template_window();
            let n = model.segments()[req.segment_id as usize].n_samples;
            center.saturating_sub(w.pre_samples as u64 + 2)
                ..(center + w.post_samples as u64 + 2).min(n)
        };
        req.t_start = bounds.start.try_into()?;
        req.t_stop = bounds.end.try_into()?;
        self.prepare_refit(&mut req)?;
        Ok(req)
    }

    pub fn apply_refit(
        &mut self,
        req: &RefitWindowRequest,
        mut patch: RefitPatch,
        request: Option<(Actor, CurationCommand)>,
    ) -> Result<()> {
        patch.validate()?;
        let rows = self.refit_rows(req)?;
        let current = req
            .current_events
            .as_deref()
            .context("unprepared Janus refit")?;
        // Undo restores the window, but IDs allocated on another branch stay reserved.
        ensure!(
            req.min_next_event_id == Some(self.bundle.as_ref().unwrap().next_refit_event_id()?),
            "stale Janus refit event ID bound"
        );
        let model = self.model();
        ensure!(
            rows.map(|row| model.event(row).unwrap())
                .eq(current.iter().copied()),
            "stale Janus refit window"
        );
        let window = req.t_start..req.t_stop;
        let mut removed: HashSet<_> = patch.replaced_event_ids.iter().copied().collect();
        for pin in &req.pinned_events {
            let id = pin.event_id;
            let retained = if removed.contains(&id) {
                patch
                    .new_events
                    .iter()
                    .any(|e| e.event_id == id && e.unit_idx == pin.unit_idx)
            } else {
                current
                    .iter()
                    .any(|e| e.event_id == id && e.unit_idx as i32 == pin.unit_idx)
            };
            ensure!(retained, "refit violated pinned event {id}");
        }
        for event in current {
            if removed.is_empty() {
                break;
            }
            if window.contains(&(event.sample_index as i64)) {
                removed.remove(&event.event_id);
            }
        }
        ensure!(removed.is_empty(), "replaced event outside refit window");
        ensure!(
            patch
                .new_events
                .iter()
                .all(|e| e.segment_id == req.segment_id && window.contains(&e.sample_index)),
            "new event outside refit window"
        );
        for id in &req.forbidden_event_ids {
            ensure!(
                patch.replaced_event_ids.contains(id)
                    && !patch.new_events.iter().any(|e| e.event_id == *id),
                "refit retained forbidden event {id}"
            );
        }
        let mut max_trial = -1;
        if let Some(id) = req.component_id {
            let mut indices = HashSet::new();
            for alt in &mut patch.alternatives {
                ensure!(indices.insert(alt.alt_idx), "duplicate refit alternative");
                alt.component_id = id;
                alt.segment_id = req.segment_id;
                for e in &mut alt.events {
                    self.cluster_for_unit(i32::try_from(e.unit_idx)?)?;
                    ensure!(
                        (e.template_version_idx as usize) < model.template_versions().len()
                            && window.contains(&(e.sample_index as i64)),
                        "invalid refit alternative event"
                    );
                    e.component_id = id;
                    e.segment_id = req.segment_id;
                    max_trial = max_trial.max(e.event_id);
                }
            }
        } else {
            patch.alternatives.clear();
        }
        let evidence_only = patch.replaced_event_ids.is_empty() && patch.new_events.is_empty();
        let cmd = CurationCommand::ApplyRefitPatch {
            refit_id: patch.refit_id,
            component_id: req.component_id,
            replaced_event_ids: patch.replaced_event_ids,
            new_events: patch.new_events,
            new_residual_l2: patch.residual_l2_after,
            patch_sha256: patch.patch_sha256,
        };
        let actor = Actor::Remote {
            peer: "janus-refit/v1".into(),
        };
        if let Some((author, physical)) = request {
            let matches = match physical {
                CurationCommand::RequestDeleteEvent { event_id } => {
                    req.forbidden_event_ids.contains(&event_id)
                }
                CurationCommand::RequestRescueSpike {
                    segment_id,
                    sample_index,
                    channel_hint,
                    target_unit_idx,
                } => {
                    req.segment_id == segment_id
                        && req.rescue_hints.iter().any(|hint| {
                            hint.sample_index == sample_index
                                && hint.unit_idx == target_unit_idx
                                && hint.channel_hint == channel_hint
                        })
                }
                CurationCommand::PromoteAbstention {
                    component_id,
                    rejected_seed_id,
                    target_unit_idx,
                } => {
                    req.component_id == Some(component_id)
                        && model.component(component_id)?.rejected.iter().any(|seed| {
                            seed.seed_id == rejected_seed_id
                                && req.rescue_hints.iter().any(|hint| {
                                    hint.sample_index as u64 == seed.sample_index
                                        && hint.unit_idx == target_unit_idx
                                })
                        })
                }
                _ => false,
            };
            ensure!(
                matches,
                "physical command does not match Janus refit request"
            );
            let first = self.stage_bundle(author, physical, None, None)?;
            let second = match self.stage_bundle(actor, cmd, None, Some(&first)) {
                Ok(edit) => edit,
                Err(err) => {
                    self.rollback_bundle(first);
                    return Err(err);
                }
            };
            if let Err(err) = self
                .journal
                .append_bundle_pair(&first.record, &second.record)
            {
                self.rollback_bundle(second);
                self.rollback_bundle(first);
                return Err(err);
            }
            self.publish_bundle(first);
            self.publish_bundle(second);
        } else {
            self.dispatch_as(actor, cmd)?;
        }
        if !patch.alternatives.is_empty() {
            let bundle = self.bundle.as_mut().unwrap();
            bundle.max_event_id = bundle.max_event_id.max(max_trial);
            let node = bundle.nodes.last_mut().unwrap();
            node.evidence = Some(Box::new(RefitEvidence {
                component_id: req.component_id.unwrap(),
                alternatives: Some(patch.alternatives),
                evidence_only,
                selection: Some(None),
            }));
            node.swap_evidence(self.provider.janus_mut().unwrap());
        }
        Ok(())
    }
}
