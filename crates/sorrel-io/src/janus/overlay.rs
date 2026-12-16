//! Sparse edits at whole (segment, tick) boundaries. Between edits both row
//! orders still refer to the same contiguous run of the mapped baseline.

use super::{Alternative, Event, GenerativeProvider, JanusBundleProvider};
use anyhow::{ensure, Result};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;

type Center = (u32, u64);
const UNIT_PAGE: usize = 1024;

#[derive(Debug, Default)]
pub(super) struct Overlay {
    pub(super) selected: HashMap<i64, Option<u32>>,
    pub(super) alternatives: HashMap<i64, Vec<Alternative>>,
    ticks: Vec<Tick>,
    /// Copy on first relabel of a page, indexed by *mapped* wire row.
    units: Vec<Option<Box<[u32]>>>,
}

#[derive(Debug)]
struct Tick {
    center: Center,
    base: Range<usize>,
    start: usize,
    events: Vec<Event>,
    wire_by_spike: Vec<u32>,
}

impl Tick {
    fn end(&self) -> usize {
        self.start + self.events.len()
    }

    fn after(&self, base: usize) -> usize {
        self.end() + (base - self.base.end)
    }
}

enum Row {
    Mapped(usize),
    Edited(usize, usize),
}

impl Overlay {
    pub(super) fn len(&self, base: usize) -> usize {
        self.ticks.last().map_or(base, |t| t.after(base))
    }

    fn bound(&self, center: Center, base: usize) -> usize {
        let n = self.ticks.partition_point(|t| t.center < center);
        self.ticks[..n].last().map_or(base, |t| t.after(base))
    }

    fn reindex(&mut self) {
        self.ticks.sort_unstable_by_key(|t| t.center);
        let mut previous: Option<&Tick> = None;
        for tick in &mut self.ticks {
            tick.start = previous.map_or(tick.base.start, |prev| prev.after(tick.base.start));
            previous = Some(tick);
        }
    }
}

impl JanusBundleProvider {
    pub(super) fn active_rows(&self, segment: u32, ticks: Range<u64>) -> Range<usize> {
        let base = self.columns.timeline().rows(segment, ticks.clone());
        self.overlay.bound((segment, ticks.start), base.start)
            ..self.overlay.bound((segment, ticks.end), base.end)
    }

    fn locate(&self, mut row: usize, spike_order: bool) -> Row {
        let wire = |order: &[u32], i: usize| {
            if spike_order && !order.is_empty() {
                order[i] as usize
            } else {
                i
            }
        };
        let ticks = &self.overlay.ticks;
        let n = ticks.partition_point(|t| t.start <= row);
        if let Some(t) = ticks[..n].last() {
            if row < t.end() {
                return Row::Edited(n - 1, wire(&t.wire_by_spike, row - t.start));
            }
            row = t.base.end + (row - t.end());
        }
        Row::Mapped(wire(&self.wire_by_spike, row))
    }

    fn mapped_event(&self, row: usize) -> Event {
        let mut event = self.columns.event(row);
        if let Some(Some(page)) = self.overlay.units.get(row / UNIT_PAGE) {
            event.unit_idx = page[row % UNIT_PAGE];
        }
        event
    }

    fn active_event(&self, row: Row) -> Event {
        match row {
            Row::Mapped(i) => self.mapped_event(i),
            Row::Edited(t, i) => self.overlay.ticks[t].events[i],
        }
    }

    pub(super) fn wire_event(&self, row: usize) -> Event {
        self.active_event(self.locate(row, false))
    }

    pub(super) fn spike_event(&self, row: usize) -> Event {
        self.active_event(self.locate(row, true))
    }

    /// Change the external assignment at a current global spike row without
    /// changing the fitted template or either permutation.
    pub fn set_spike_unit(&mut self, row: usize, unit_idx: u32) {
        match self.locate(row, true) {
            Row::Edited(t, i) => self.overlay.ticks[t].events[i].unit_idx = unit_idx,
            Row::Mapped(i) => {
                let units = self.columns.units();
                let pages = &mut self.overlay.units;
                let page = i / UNIT_PAGE;
                if pages.get(page).is_none_or(Option::is_none) {
                    if units[i] as u32 == unit_idx {
                        return;
                    }
                    if pages.is_empty() {
                        pages.resize_with(units.len().div_ceil(UNIT_PAGE), || None);
                    }
                    let start = page * UNIT_PAGE;
                    let src = &units[start..units.len().min(start + UNIT_PAGE)];
                    pages[page] = Some(src.iter().map(|&u| u as u32).collect());
                }
                pages[page].as_mut().unwrap()[i % UNIT_PAGE] = unit_idx;
            }
        }
    }

    fn edited_tick(&self, center: Center, mut events: Vec<Event>) -> Option<Tick> {
        let (seg, sample) = center;
        let base = self.columns.timeline().rows(seg, sample..sample + 1);
        events.sort_unstable_by_key(|e| e.event_id);
        if events.len() == base.len()
            && base
                .clone()
                .map(|i| self.mapped_event(i))
                .eq(events.iter().copied())
        {
            return None;
        }
        // Wire order already breaks fitted-unit ties by signed event ID.
        let fitted = |e: &Event| self.versions[e.template_version_idx as usize].unit_idx;
        let mut wire_by_spike = Vec::new();
        if !events.iter().map(fitted).is_sorted() {
            wire_by_spike.extend(0..events.len() as u32);
            wire_by_spike.sort_unstable_by_key(|&i| (fitted(&events[i as usize]), i));
        }
        Some(Tick {
            center,
            base,
            start: 0,
            events,
            wire_by_spike,
        })
    }

    /// Atomically substitute a session-validated partition (possibly silence).
    /// The original alternatives remain evidence, independent of active unit IDs.
    pub fn replace_component(
        &mut self,
        component_id: i64,
        events: &[Event],
        selected: Option<u32>,
    ) -> Result<()> {
        let component = self.components.read(component_id)?;
        for e in events {
            ensure!(e.component_id == component_id, "wrong component");
            e.validate_active(self.segment(component.segment_id)?, &self.versions)?;
        }
        self.substitute(events, |_, owner| owner == component_id, None)?;
        if selected == component.selected_alternative_idx {
            self.overlay.selected.remove(&component_id);
        } else {
            self.overlay.selected.insert(component_id, selected);
        }
        Ok(())
    }

    /// Replace exactly the named active rows, not their siblings at a tied
    /// tick or other isolated events. Return the prior fits for the inverse.
    pub fn replace_events(
        &mut self,
        component_id: Option<i64>,
        replaced: &[i64],
        events: &[Event],
    ) -> Result<Vec<Event>> {
        let ids: HashSet<_> = replaced.iter().copied().collect();
        ensure!(ids.len() == replaced.len(), "repeated replaced event");
        let mut segments = HashMap::new();
        if let Some(id) = component_id {
            segments.insert(id, self.components.read(id)?.segment_id);
        }
        for e in events {
            e.validate_active(self.segment(e.segment_id)?, &self.versions)?;
            ensure!(
                component_id.is_none_or(|id| id == e.component_id),
                "patch event outside refit component"
            );
            if e.component_id != -1 {
                let segment = match segments.entry(e.component_id) {
                    std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        *entry.insert(self.components.read(e.component_id)?.segment_id)
                    }
                };
                ensure!(
                    segment == e.segment_id,
                    "patch event outside component segment"
                );
            }
        }
        self.substitute(
            events,
            |id, owner| ids.contains(&id) && component_id.is_none_or(|c| owner == c),
            Some(ids.len()),
        )
    }

    /// Swap a sparse selection override. None restores the mapped selection.
    pub fn swap_selection(&mut self, id: i64, value: Option<Option<u32>>) -> Option<Option<u32>> {
        match value {
            Some(selected) => self.overlay.selected.insert(id, selected),
            None => self.overlay.selected.remove(&id),
        }
    }

    /// Refit evidence is session-local and never written over producer files.
    pub fn swap_refit_alternatives(
        &mut self,
        id: i64,
        value: Option<Vec<Alternative>>,
    ) -> Option<Vec<Alternative>> {
        match value {
            Some(alternatives) => self.overlay.alternatives.insert(id, alternatives),
            None => self.overlay.alternatives.remove(&id),
        }
    }

    pub fn refit_alternatives(&self, id: i64) -> Option<&[Alternative]> {
        self.overlay.alternatives.get(&id).map(Vec::as_slice)
    }

    fn substitute(
        &mut self,
        events: &[Event],
        remove: impl Fn(i64, i64) -> bool,
        capture: Option<usize>,
    ) -> Result<Vec<Event>> {
        let mut ids = HashSet::with_capacity(events.len());
        let mut changed = BTreeMap::<Center, Vec<Event>>::new();
        for &e in events {
            ensure!(
                ids.insert(e.event_id),
                "duplicate Janus event_id {}",
                e.event_id
            );
            changed
                .entry((e.segment_id, e.sample_index))
                .or_default()
                .push(e);
        }

        // Scan only the two identity columns. A patched tick shadows *all* its
        // mapped rows, including neighbors; check those in the active set below.
        for (row, (id, owner)) in self.columns.identities().enumerate() {
            if !remove(id, owner) && !ids.contains(&id) {
                continue;
            }
            let e = self.columns.event(row);
            let key = (e.segment_id, e.sample_index);
            if self
                .overlay
                .ticks
                .binary_search_by_key(&key, |t| t.center)
                .is_ok()
            {
                continue;
            }
            ensure!(remove(id, owner), "duplicate Janus event_id {id}");
            changed.entry(key).or_default();
        }
        for tick in &self.overlay.ticks {
            for e in &tick.events {
                if remove(e.event_id, e.component_id) {
                    changed.entry(tick.center).or_default();
                } else {
                    ensure!(
                        !ids.contains(&e.event_id),
                        "duplicate Janus event_id {}",
                        e.event_id
                    );
                }
            }
        }
        let mut kept = self.n_events();
        let mut previous = Vec::with_capacity(capture.unwrap_or_default());
        for (&(seg, sample), next) in &mut changed {
            for row in self.active_rows(seg, sample..sample + 1) {
                let e = self.wire_event(row);
                if remove(e.event_id, e.component_id) {
                    if capture.is_some() {
                        previous.push(e);
                    }
                    kept -= 1;
                } else {
                    next.push(e);
                }
            }
        }
        ensure!(
            capture.is_none_or(|n| n == previous.len()),
            "unknown replaced event or event outside refit component"
        );
        ensure!(
            events.len() <= u32::MAX as usize - kept,
            "too many Janus spikes"
        );

        // No fallible work after this point. Compact restored ticks back to the
        // maps; never retain an edit history or rebuild a recording-wide order.
        self.overlay
            .ticks
            .retain(|t| !changed.contains_key(&t.center));
        for (center, events) in changed {
            if let Some(tick) = self.edited_tick(center, events) {
                self.overlay.ticks.push(tick);
            }
        }
        self.overlay.reindex();
        Ok(previous)
    }
}
