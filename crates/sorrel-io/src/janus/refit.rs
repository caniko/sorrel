//! Blocking, single-request-at-a-time janus-refit/v1 RPC over NDJSON.

use super::{Alternative, Event, SCHEMA};
use anyhow::{bail, ensure, Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use std::io::{BufRead, BufReader, Write};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RefitHealth {
    pub protocol: String,
    pub bundle_schema: String,
    pub single_thread_deterministic: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PinnedEvent {
    pub event_id: i64,
    pub unit_idx: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RescueHint {
    pub sample_index: i64,
    pub unit_idx: i32,
    pub channel_hint: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_version_idx: Option<i32>,
}

/// A segment-local, half-open sample window. Validate against the bundle rate before sending.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RefitWindowRequest {
    pub segment_id: u32,
    pub t_start: i64,
    pub t_stop: i64,
    #[serde(default)]
    pub pinned_events: Vec<PinnedEvent>,
    #[serde(default)]
    pub forbidden_event_ids: Vec<i64>,
    #[serde(default)]
    pub rescue_hints: Vec<RescueHint>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_unit_idxs: Option<Vec<i32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_events: Option<Vec<Event>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_next_event_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub component_id: Option<i64>,
}

impl RefitWindowRequest {
    pub fn validate(&self, sampling_rate_hz: f64) -> Result<()> {
        ensure!(
            sampling_rate_hz.is_finite() && sampling_rate_hz > 0.0,
            "invalid sampling_rate_hz"
        );
        self.validate_params()?;
        ensure!(
            self.t_stop - self.t_start <= (0.200 * sampling_rate_hz).floor() as i64,
            "Janus refit window exceeds 200 ms"
        );
        Ok(())
    }

    fn validate_params(&self) -> Result<()> {
        ensure!(
            self.t_start >= 0 && self.t_stop > self.t_start,
            "invalid Janus refit window {}..{}",
            self.t_start,
            self.t_stop
        );
        for hint in &self.rescue_hints {
            ensure!(
                (self.t_start..self.t_stop).contains(&hint.sample_index),
                "rescue hint outside refit window"
            );
        }
        // serde_json would silently encode non-finite floats as null.
        for event in self.current_events.iter().flatten() {
            event.validate_fit()?;
        }
        Ok(())
    }
}

/// An event supplied by a refit, not a row in the immutable fitted baseline.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GenerativeEvent {
    pub event_id: i64,
    pub segment_id: u32,
    pub sample_index: i64,
    pub fractional_offset: f64,
    pub amplitude_rel: f64,
    pub unit_idx: i32,
    pub template_version_idx: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub component_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flags: Option<u16>,
    /// Additive producer fields travel with the event on re-encoding.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RefitPatch {
    pub refit_id: String,
    pub replaced_event_ids: Vec<i64>,
    pub new_events: Vec<GenerativeEvent>,
    #[serde(default)]
    pub alternatives: Vec<Alternative>,
    pub residual_l2_before: f64,
    pub residual_l2_after: f64,
    pub patch_sha256: String,
}

impl RefitPatch {
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.refit_id.trim().is_empty(), "missing refit_id");
        ensure!(
            self.patch_sha256.len() == 64
                && self.patch_sha256.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid patch_sha256"
        );
        ensure!(
            self.residual_l2_before.is_finite() && self.residual_l2_before >= 0.0,
            "invalid residual_l2_before"
        );
        ensure!(
            self.residual_l2_after.is_finite() && self.residual_l2_after >= 0.0,
            "invalid residual_l2_after"
        );
        for event in &self.new_events {
            ensure!(
                event.fractional_offset.is_finite() && event.amplitude_rel.is_finite(),
                "non-finite fit for event {}",
                event.event_id
            );
        }
        for alt in &self.alternatives {
            ensure!(
                alt.score.is_none_or(f64::is_finite) && alt.loss_delta.is_none_or(f64::is_finite),
                "non-finite fit for alternative {}",
                alt.alt_idx
            );
            for event in &alt.events {
                event.validate_fit()?;
            }
        }
        Ok(())
    }
}

// Only quoting and escaping, never shell expansion or command substitution.
fn argv(cmd: &str) -> Result<Vec<String>> {
    let mut args = Vec::new();
    let mut chars = cmd.chars().peekable();
    loop {
        while chars.next_if(|c| c.is_whitespace()).is_some() {}
        if chars.peek().is_none() {
            break;
        }
        let mut arg = String::new();
        let mut quote = None;
        while let Some(c) = chars.next() {
            match c {
                '\'' | '"' if quote.is_none() => quote = Some(c),
                _ if quote == Some(c) => quote = None,
                '\\' if quote != Some('\'') => {
                    ensure!(chars.peek().is_some(), "trailing escape in refit command");
                    if let Some(next) =
                        chars.next_if(|c| matches!(c, '\\' | '"' | '\'') || c.is_whitespace())
                    {
                        arg.push(next);
                    } else {
                        arg.push(c);
                    }
                }
                _ if quote.is_none() && c.is_whitespace() => break,
                _ => arg.push(c),
            }
        }
        ensure!(quote.is_none(), "unclosed quote in refit command");
        args.push(arg);
    }
    ensure!(
        !args.is_empty() && !args[0].is_empty(),
        "empty refit command"
    );
    Ok(args)
}

enum Transport {
    Stdio {
        child: Child,
        stdout: BufReader<ChildStdout>,
    },
    #[cfg(unix)]
    Unix(BufReader<UnixStream>),
}

/// Explicit connection to a Janus refitter. Only spawned processes are owned.
pub struct RefitClient {
    transport: Option<Transport>,
    id: u64,
    frame: Vec<u8>,
}

impl RefitClient {
    fn new(transport: Transport) -> Self {
        Self {
            transport: Some(transport),
            id: 0,
            frame: Vec::new(),
        }
    }

    /// Run a trusted command directly. Stderr is inherited for server diagnostics.
    pub fn spawn(cmd: &str) -> Result<Self> {
        let args = argv(cmd)?;
        let mut child = Command::new(&args[0])
            .args(&args[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("spawn Janus refitter {:?}", args[0]))?;
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Ok(Self::new(Transport::Stdio { child, stdout }))
    }

    #[cfg(unix)]
    pub fn connect_unix(path: &Path) -> Result<Self> {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let bytes = path.as_os_str().as_bytes();
        let path = OsStr::from_bytes(bytes.strip_prefix(b"unix://").unwrap_or(bytes));
        let socket = UnixStream::connect(path)
            .with_context(|| format!("connect to Janus refitter at {path:?}"))?;
        Ok(Self::new(Transport::Unix(BufReader::new(socket))))
    }

    #[cfg(not(unix))]
    pub fn connect_unix(_path: &Path) -> Result<Self> {
        bail!("Janus refit Unix sockets are unsupported on this platform")
    }

    pub fn health(&mut self) -> Result<RefitHealth> {
        let health: RefitHealth = self.call("janus.health", &serde_json::json!({}))?;
        ensure!(
            health.protocol == "janus-refit/v1",
            "unsupported refit protocol"
        );
        ensure!(
            health.bundle_schema == SCHEMA,
            "unsupported refit bundle_schema"
        );
        ensure!(
            health.single_thread_deterministic,
            "Janus refitter is not single_thread_deterministic"
        );
        Ok(health)
    }

    /// The transport has no bundle rate. Call `request.validate(rate)` for the 200 ms limit.
    pub fn refit_window(&mut self, request: &RefitWindowRequest) -> Result<RefitPatch> {
        request.validate_params()?;
        let patch: RefitPatch = self.call("janus.refit_window", request)?;
        patch.validate()?;
        Ok(patch)
    }

    pub fn shutdown(&mut self) -> Result<()> {
        #[derive(Deserialize)]
        struct Shutdown {
            ok: bool,
        }
        if self.transport.is_none() {
            return Ok(());
        }
        let reply = self.call::<Shutdown>("janus.shutdown", &serde_json::json!({}));
        self.close();
        ensure!(reply?.ok, "janus.shutdown returned ok=false");
        Ok(())
    }

    fn send(&mut self, method: &str, params: &impl Serialize) -> Result<()> {
        #[derive(Serialize)]
        struct Request<'a, P> {
            jsonrpc: &'static str,
            id: u64,
            method: &'a str,
            params: P,
        }
        let writer: &mut dyn Write = match self.transport.as_mut().context("refitter closed")? {
            Transport::Stdio { child, .. } => child.stdin.as_mut().unwrap(),
            #[cfg(unix)]
            Transport::Unix(socket) => socket.get_mut(),
        };
        self.id += 1;
        self.frame.clear();
        serde_json::to_writer(
            &mut self.frame,
            &Request {
                jsonrpc: "2.0",
                id: self.id,
                method,
                params,
            },
        )?;
        self.frame.push(b'\n');
        writer.write_all(&self.frame)?;
        writer.flush()?;
        Ok(())
    }

    fn call<T: DeserializeOwned>(&mut self, method: &str, params: &impl Serialize) -> Result<T> {
        self.send(method, params)
            .with_context(|| format!("send {method}"))?;
        let reader: &mut dyn BufRead = match self.transport.as_mut().unwrap() {
            Transport::Stdio { stdout, .. } => stdout,
            #[cfg(unix)]
            Transport::Unix(socket) => socket,
        };
        self.frame.clear();
        reader.read_until(b'\n', &mut self.frame)?;
        ensure!(
            self.frame.ends_with(b"\n"),
            "unexpected EOF reading {method}"
        );
        let mut reply: Value = serde_json::from_slice(&self.frame)
            .with_context(|| format!("malformed JSON in {method} response"))?;
        ensure!(
            reply["jsonrpc"] == "2.0",
            "invalid {method} JSON-RPC version"
        );
        if let Some(error) = reply.get("error") {
            ensure!(
                reply.get("result").is_none(),
                "{method}: both result and error"
            );
            let code = error["code"]
                .as_i64()
                .context("invalid JSON-RPC error code")?;
            let message = error["message"]
                .as_str()
                .context("invalid JSON-RPC error message")?;
            // Parse/invalid-request errors may legitimately have no recoverable id.
            ensure!(
                reply["id"] == self.id
                    || (matches!(code, -32700 | -32600) && reply.get("id") == Some(&Value::Null)),
                "{method}: mismatched response id ({code}: {message})"
            );
            bail!("{method}: JSON-RPC error {code}: {message}");
        }
        ensure!(reply["id"] == self.id, "{method}: mismatched response id");
        ensure!(
            reply["result"].is_object(),
            "{method}: expected result object"
        );
        serde_json::from_value(reply["result"].take())
            .with_context(|| format!("invalid {method} result"))
    }

    fn close(&mut self) {
        if let Some(Transport::Stdio {
            mut child,
            stdout: _stdout,
        }) = self.transport.take()
        {
            drop(child.stdin.take());
            let deadline = Instant::now() + Duration::from_secs(1);
            while Instant::now() < deadline {
                match child.try_wait() {
                    Ok(Some(_)) => return,
                    Ok(None) => std::thread::sleep(Duration::from_millis(5)),
                    Err(_) => break,
                }
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for RefitClient {
    fn drop(&mut self) {
        if matches!(self.transport, Some(Transport::Stdio { .. })) {
            // Don't block reading a reply from an unresponsive child during teardown.
            let _ = self.send("janus.shutdown", &serde_json::json!({}));
            self.close();
        }
    }
}
