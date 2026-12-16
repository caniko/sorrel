//! In-process Janus curation. The data session owns replay, history and persistence.

use super::{dispatch, err, label_str};
use anyhow::{Context, Result};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use serde::ser::{Serialize, SerializeSeq, Serializer};
use sorrel_data::bundle::decode_command;
use sorrel_data::{generative, open_janus, seed_janus, Actor, CurationCommand, Session};
use sorrel_io::{
    ClusterId, GenerativeProvider, JanusBundleProvider, RefitClient, RefitPatch, RefitWindowRequest,
};
use std::borrow::Cow;
use std::path::{Path, PathBuf};

#[pyclass(unsendable)]
pub(super) struct BundleSession {
    inner: Session<JanusBundleProvider>,
    journal_path: PathBuf,
    client: Option<RefitClient>,
}

fn json<T: Serialize + ?Sized>(value: &T) -> PyResult<String> {
    serde_json::to_string(value).map_err(|e| err(e.into()))
}

fn invalid(e: anyhow::Error) -> PyErr {
    PyValueError::new_err(format!("{e:#}"))
}

// Serialize directly from mapped rows: don't materialize another event table
// or keep every component's alternatives alive while building the response.
fn rows_json<T: Serialize>(rows: impl Iterator<Item = Result<T>>) -> Result<String> {
    let mut serializer = serde_json::Serializer::new(Vec::new());
    let mut seq = serializer.serialize_seq(None)?;
    for row in rows {
        seq.serialize_element(&row?)?;
    }
    seq.end()?;
    Ok(String::from_utf8(serializer.into_inner())?)
}

impl BundleSession {
    fn request_patch(
        &mut self,
        py: Python<'_>,
        request: &RefitWindowRequest,
        handler: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<RefitPatch> {
        if let Some(handler) = handler {
            let reply = handler.call1((json(request)?,))?;
            return serde_json::from_str(&reply.extract::<Cow<'_, str>>()?)
                .context("invalid refit handler patch")
                .map_err(invalid);
        }
        let client = self.client.as_mut().ok_or_else(|| {
            PyRuntimeError::new_err("attach a refit handler or connect_refit first")
        })?;
        py.allow_threads(|| client.refit_window(request))
            .map_err(err)
    }
}

#[pymethods]
impl BundleSession {
    #[staticmethod]
    fn open(path: PathBuf) -> PyResult<Self> {
        let root = path.canonicalize()?;
        let mut inner = open_janus(&root).map_err(err)?;
        seed_janus(&mut inner).map_err(err)?;
        Ok(Self {
            inner,
            journal_path: root.join("curation_journal.jsonl"),
            client: None,
        })
    }

    fn events_json(&self) -> PyResult<String> {
        let model = &self.inner.provider;
        rows_json((0..model.n_events()).map(|i| model.event(i).context("missing Janus event")))
            .map_err(err)
    }

    fn template_versions_json(&self) -> PyResult<String> {
        json(self.inner.provider.template_versions())
    }

    fn templates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let model = &self.inner.provider;
        let channels = model.manifest().n_channels as usize;
        let templates = PyList::empty_bound(py);
        for version in model.template_versions() {
            let coefficients = model
                .template_coefficients(version.template_version_idx)
                .map_err(err)?;
            let knots = coefficients
                .chunks_exact(channels)
                .map(|row| PyList::new_bound(py, row));
            templates.append(PyList::new_bound(py, knots))?;
        }
        Ok(templates)
    }

    fn components_json(&self) -> PyResult<String> {
        let model = &self.inner.provider;
        rows_json((0..model.n_components()).map(|i| model.component(i as i64))).map_err(err)
    }

    fn alternatives_json(&self, component_id: i64) -> PyResult<String> {
        let component = self.inner.provider.component(component_id).map_err(err)?;
        json(&component.alternatives)
    }

    fn notes_json(&self) -> PyResult<String> {
        json(self.inner.bundle_notes())
    }

    fn suggest_json(&self) -> PyResult<String> {
        json(&generative::suggest(&self.inner).map_err(err)?)
    }

    fn journal_json(&self) -> PyResult<String> {
        json(self.inner.bundle_records())
    }

    fn pending_requests_json(&self) -> PyResult<String> {
        json(&self.inner.pending_refits())
    }

    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let labels = PyDict::new_bound(py);
        for (i, label) in self.inner.labels().iter().enumerate() {
            if let Some(unit) = self.inner.janus_unit_idx(ClusterId(i as u32)) {
                labels.set_item(unit, label_str(label))?;
            }
        }
        Ok(labels)
    }

    #[pyo3(signature = (cmd=None, socket=None))]
    fn connect_refit(
        &mut self,
        py: Python<'_>,
        cmd: Option<&str>,
        socket: Option<PathBuf>,
    ) -> PyResult<()> {
        let mut client = match (cmd, socket) {
            (Some(cmd), None) => py.allow_threads(|| RefitClient::spawn(cmd)),
            (None, Some(path)) => py.allow_threads(|| RefitClient::connect_unix(&path)),
            _ => {
                return Err(PyValueError::new_err(
                    "specify exactly one of refit_cmd or refit_socket",
                ))
            }
        }
        .map_err(err)?;
        py.allow_threads(|| client.health()).map_err(err)?;
        self.disconnect_refit(py);
        self.client = Some(client);
        Ok(())
    }

    fn disconnect_refit(&mut self, py: Python<'_>) {
        // Drop shuts down an owned process but never stops a shared socket server.
        if let Some(client) = self.client.take() {
            py.allow_threads(move || drop(client));
        }
    }

    #[pyo3(signature = (params, handler=None))]
    fn refit_window_json(
        &mut self,
        py: Python<'_>,
        params: &str,
        handler: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<String> {
        let mut request = serde_json::from_str(params)
            .context("invalid refit window")
            .map_err(invalid)?;
        self.inner.prepare_refit(&mut request).map_err(invalid)?;
        let patch = self.request_patch(py, &request, handler)?;
        let reply = json(&patch)?;
        self.inner
            .apply_refit(&request, patch, None)
            .map_err(invalid)?;
        Ok(reply)
    }

    #[pyo3(signature = (kind, payload, author=None, handler=None))]
    fn apply_command(
        &mut self,
        py: Python<'_>,
        kind: &str,
        payload: &str,
        author: Option<String>,
        handler: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<u64> {
        let payload =
            serde_json::from_str(payload).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let actor = author.map_or(Actor::Human, |peer| Actor::Remote { peer });
        let cmd = decode_command(kind, payload).map_err(invalid)?;
        if (handler.is_some() || self.client.is_some())
            && matches!(
                cmd,
                CurationCommand::PromoteAbstention { .. }
                    | CurationCommand::RequestRescueSpike { .. }
                    | CurationCommand::RequestDeleteEvent { .. }
            )
        {
            let request = self.inner.physical_refit(&cmd).map_err(invalid)?;
            let patch = self.request_patch(py, &request, handler)?;
            self.inner
                .apply_refit(&request, patch, Some((actor, cmd)))
                .map_err(invalid)?;
        } else {
            self.inner.dispatch_as(actor, cmd).map_err(invalid)?;
        }
        Ok(self.inner.version())
    }

    fn undo(&mut self) -> PyResult<u64> {
        dispatch(&mut self.inner, CurationCommand::Undo)
    }

    fn redo(&mut self) -> PyResult<u64> {
        dispatch(&mut self.inner, CurationCommand::Redo)
    }

    fn save_journal(&mut self) -> PyResult<&Path> {
        self.inner.save_bundle_journal().map_err(err)?;
        Ok(&self.journal_path)
    }
}
