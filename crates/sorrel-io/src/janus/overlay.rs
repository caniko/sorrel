//! Sparse edits at whole (segment, tick) boundaries. Between edits both row
//! orders still refer to the same contiguous run of the mapped baseline.

use super::{Event, GenerativeProvider, JanusBundleProvider};
use anyhow::{ensure, Result};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;

type Center = (u32, u64);
const UNIT_PAGE: usize = 1024;

#[derive(Debug, Default)]
pub(super) struct Overlay {
    pub(super) selected: HashMap<i64, Option<u32>>,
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
        let segment = self.segment(component.segment_id)?;
        let mut ids = HashSet::with_capacity(events.len());
        let mut changed = BTreeMap::<Center, Vec<Event>>::new();
        for &e in events {
            ensure!(e.component_id == component_id, "wrong component");
            e.validate_active(segment, &self.versions)?;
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
            if owner != component_id && !ids.contains(&id) {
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
            ensure!(owner == component_id, "duplicate Janus event_id {id}");
            changed.entry(key).or_default();
        }
        for tick in &self.overlay.ticks {
            for e in &tick.events {
                if e.component_id == component_id {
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
        for (&(seg, sample), next) in &mut changed {
            for row in self.active_rows(seg, sample..sample + 1) {
                let e = self.wire_event(row);
                if e.component_id == component_id {
                    kept -= 1;
                } else {
                    next.push(e);
                }
            }
        }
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
        if selected == component.selected_alternative_idx {
            self.overlay.selected.remove(&component_id);
        } else {
            self.overlay.selected.insert(component_id, selected);
        }
        Ok(())
    }
}
