//! Read-only v1 arrays. The hashed bytes and the typed views share the same maps.

use super::model::Timeline;
use super::{Component, Event};
use anyhow::{ensure, Context, Result};
use bytemuck::Pod;
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::fmt::Write;
use std::fs::File;
use std::marker::PhantomData;
use std::ops::Deref;
use std::path::Path;

pub(super) fn map(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    // SAFETY: bundles and external voltage files must remain immutable while open.
    unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))
}

#[derive(Debug)]
pub(super) struct Array<T> {
    map: Mmap,
    offset: usize,
    element: PhantomData<T>,
}

impl<T: Pod> Array<T> {
    fn open(path: &Path, dtype: &str, tail: &[usize]) -> Result<Self> {
        let (header, map) = crate::npy::read_payload(path)?;
        let offset = header.data_offset as usize;
        ensure!(
            header.dtype == dtype && header.shape.get(1..) == Some(tail),
            "{}: expected C-order {dtype} [n, {tail:?}], got {} {:?}",
            path.display(),
            header.dtype,
            header.shape
        );
        let bytes = header
            .shape
            .iter()
            .try_fold(std::mem::size_of::<T>(), |n, &dim| n.checked_mul(dim));
        ensure!(
            bytes == Some(map.len() - offset)
                && bytemuck::try_cast_slice::<u8, T>(&map[offset..]).is_ok(),
            "{}: wrong payload length or alignment",
            path.display()
        );
        Ok(Self {
            map,
            offset,
            element: PhantomData,
        })
    }
}

impl<T: Pod> Deref for Array<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        bytemuck::cast_slice(&self.map[self.offset..])
    }
}

fn verify(hash: Sha256, name: &str, expected: &str) -> Result<()> {
    let mut actual = String::with_capacity(64);
    for byte in hash.finalize().iter() {
        write!(actual, "{byte:02x}")?;
    }
    ensure!(
        actual == expected,
        "Janus {name} mismatch: expected {expected}, computed {actual}"
    );
    Ok(())
}

pub(super) fn templates(root: &Path, shape: [usize; 3], expected: &str) -> Result<Array<f32>> {
    let array = Array::open(&root.join("templates.npy"), "<f4", &shape[1..])?;
    ensure!(
        shape.into_iter().try_fold(1usize, usize::checked_mul) == Some(array.len()),
        "templates.npy: wrong version count"
    );
    let mut hash = Sha256::new();
    hash.update(&array.map[..]);
    verify(hash, "templates_sha256", expected)?;
    Ok(array)
}

#[derive(Debug)]
pub(super) struct Columns {
    event_id: Array<i64>,
    segment_id: Array<u32>,
    sample_index: Array<i64>,
    fractional_offset: Array<f32>,
    amplitude_rel: Array<f32>,
    unit_idx: Array<i32>,
    template_version_idx: Array<i32>,
    component_id: Array<i64>,
    flags: Array<u16>,
}

impl Columns {
    pub fn open(root: &Path, expected: &str) -> Result<Self> {
        let dir = root.join("events");
        // The digest covers all events/*.npy, including additive columns.
        let mut paths = std::fs::read_dir(&dir)?
            .map(|entry| entry.map(|e| e.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        paths.retain(|p| p.extension().is_some_and(|ext| ext == "npy"));
        paths.sort_unstable();
        let mut hash = Sha256::new();
        macro_rules! columns {
            ($($name:ident: $dtype:literal),+ $(,)?) => {{
                let columns = Self {
                    $($name: Array::open(
                        &dir.join(concat!(stringify!($name), ".npy")), $dtype, &[],
                    )?,)+
                };
                $(ensure!(
                    columns.$name.len() == columns.len(),
                    concat!("events/", stringify!($name), ".npy: inconsistent event count")
                );)+
                for path in paths {
                    match path.file_name().and_then(|name| name.to_str()) {
                        $(Some(concat!(stringify!($name), ".npy")) => hash.update(&columns.$name.map[..]),)+
                        _ => hash.update(&map(&path)?[..]),
                    }
                }
                columns
            }};
        }
        let columns = columns! {
            event_id: "<i8",
            segment_id: "<u4",
            sample_index: "<i8",
            fractional_offset: "<f4",
            amplitude_rel: "<f4",
            unit_idx: "<i4",
            template_version_idx: "<i4",
            component_id: "<i8",
            flags: "<u2",
        };
        verify(hash, "events_sha256", expected)?;
        ensure!(columns.len() <= u32::MAX as usize, "too many Janus spikes");
        let ids = &columns.event_id;
        if !ids.windows(2).all(|pair| pair[0] < pair[1]) {
            let mut sorted = ids.to_vec();
            sorted.sort_unstable();
            ensure!(
                sorted.windows(2).all(|pair| pair[0] != pair[1]),
                "duplicate Janus event_id"
            );
        }
        Ok(columns)
    }

    pub fn len(&self) -> usize {
        self.event_id.len()
    }

    pub fn timeline(&self) -> Timeline<'_> {
        Timeline {
            segments: &self.segment_id,
            samples: &self.sample_index,
        }
    }

    pub fn spike_order(&self) -> Vec<u32> {
        self.timeline().spike_order(&self.unit_idx)
    }

    pub fn units(&self) -> &[i32] {
        &self.unit_idx
    }

    pub fn identities(&self) -> impl Iterator<Item = (i64, i64)> + '_ {
        self.event_id
            .iter()
            .copied()
            .zip(self.component_id.iter().copied())
    }

    pub fn event(&self, row: usize) -> Event {
        Event {
            event_id: self.event_id[row],
            segment_id: self.segment_id[row],
            sample_index: self.sample_index[row] as u64,
            fractional_offset: self.fractional_offset[row].into(),
            amplitude_rel: self.amplitude_rel[row].into(),
            unit_idx: self.unit_idx[row] as u32,
            template_version_idx: self.template_version_idx[row] as u32,
            component_id: self.component_id[row],
            flags: self.flags[row],
        }
    }
}

#[derive(Debug)]
pub(super) struct Components {
    index: Array<i64>,
    json: Mmap,
}

impl Components {
    pub fn open(root: &Path) -> Result<Self> {
        Ok(Self {
            index: Array::open(&root.join("components.idx.npy"), "<i8", &[2])?,
            json: map(&root.join("components.jsonl"))?,
        })
    }

    pub fn len(&self) -> usize {
        self.index.len() / 2
    }

    pub fn read(&self, id: i64) -> Result<Component> {
        ensure!((0..self.len() as i64).contains(&id), "no component {id}");
        let i = id as usize * 2;
        let offset = usize::try_from(self.index[i]).context("invalid component offset")?;
        let len = usize::try_from(self.index[i + 1]).context("invalid component length")?;
        let bytes = self
            .json
            .get(offset..)
            .and_then(|tail| tail.get(..len))
            .with_context(|| format!("component {id} outside components.jsonl"))?;
        let mut component: Component = serde_json::from_slice(bytes)
            .with_context(|| format!("components.jsonl: component {id}"))?;
        ensure!(
            component.component_id == id,
            "component_id mismatch at {id}"
        );
        for alt in &mut component.alternatives {
            alt.component_id = id;
            alt.segment_id = component.segment_id;
            for event in &mut alt.events {
                event.component_id = id;
                event.segment_id = component.segment_id;
            }
        }
        Ok(component)
    }
}
