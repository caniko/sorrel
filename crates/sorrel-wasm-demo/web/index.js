import init, { SorrelDemo } from "./sorrel_wasm_demo.js";

const dark = {
  scheme: "dark", paper: "#0d1117", surface: "#161b22", ink: "#e6edf3",
  inkSoft: "#8b949e", line: "#30363d", accent: "#59a14f",
  accentSoft: "rgba(89, 161, 79, 0.16)", secondary: "#4e79a7",
};
const light = {
  ...dark, scheme: "light", paper: "#f6f8fa", surface: "#fff", ink: "#18212c",
  inkSoft: "#495563", line: "#c7cfd7", accent: "#28672b", secondary: "#315f92",
};
const styles = `
  :host { display: block; }
  * { box-sizing: border-box; }
  article {
    color-scheme: var(--scheme); color: var(--ink); background: var(--paper);
    font: 14px/1.5 Inter, system-ui, sans-serif; font-variant-numeric: tabular-nums;
    border: 1px solid var(--line); border-radius: 12px; padding: clamp(12px, 3vw, 24px);
    container-type: inline-size;
  }
  h2, h3, p, figure { margin: 0; }
  h2 { font-size: clamp(1.4rem, 4vw, 2rem); }
  h3 { font-size: 1rem; }
  p { margin-block: .35rem; }
  header, .toolbar, .choices, .legend { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  header { justify-content: space-between; margin-block-end: 12px; }
  header > div:first-child { flex: 1 1 250px; }
  .kicker { color: var(--accent); letter-spacing: .1em; font-size: .75rem; font-weight: 700; }
  .muted, .caption, small { color: var(--inkSoft); }
  .block { margin-block-start: 16px; }
  button {
    background: var(--surface); color: var(--ink); border: 1px solid var(--line);
    border-radius: 6px; padding: 7px 10px; min-height: 36px; cursor: pointer; font: inherit;
  }
  button:focus-visible { outline: 2px solid var(--ink); outline-offset: 3px; }
  button:hover:not(:disabled), [aria-pressed="true"], [aria-current="true"], .primary {
    border-color: var(--accent); background: var(--accentSoft);
  }
  button:disabled { opacity: .55; cursor: default; }
  .grid, .metrics { display: grid; gap: 10px; grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .metrics { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .panel, .metric, #feedback:not(:empty) {
    background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 12px;
  }
  svg { width: 100%; height: auto; display: block; }
  svg text { fill: var(--inkSoft); font-size: 15px; }
  svg path, svg line { vector-effect: non-scaling-stroke; }
  .axis { stroke: var(--line); }
  .wave-a { stroke: var(--secondary); }
  .wave-b { stroke: var(--orange); }
  .ccg { fill: var(--secondary); }
  .window { fill: var(--accentSoft); }
  .cutoff, .baseline { stroke-dasharray: 5 3; stroke: var(--accent); }
  .baseline { stroke: var(--inkSoft); }
  .dot { display: inline-block; width: .65em; height: .65em; border-radius: 50%; background: var(--secondary); }
  .dot.b { background: var(--orange); }
  .badge { border-radius: 5px; background: var(--accentSoft); padding: 2px 6px; }
  #feedback[data-kind="correct"] { border-inline-start: 3px solid var(--accent); }
  #feedback[data-kind="info"] { border-inline-start: 3px solid var(--secondary); }
  #feedback[data-kind="incorrect"], .warning { border-inline-start: 3px solid var(--orange); padding-inline-start: 8px; }
  .metric strong { display: block; font: 600 1.1rem ui-monospace, monospace; overflow-wrap: anywhere; }
  #history { list-style: none; padding: 0; margin-block: 8px 0; }
  #history li + li { margin-block-start: 5px; }
  #history button { text-align: start; }
  #history li[data-active] { border-inline-start: 2px solid var(--accent); padding-inline-start: 5px; }
  .table { overflow: auto; }
  table { width: 100%; border-collapse: collapse; text-align: start; }
  th, td { padding: 5px 8px; border-bottom: 1px solid var(--line); text-align: start; white-space: nowrap; }
  [hidden] { display: none !important; }
  @container (max-width: 720px) {
    .grid { grid-template-columns: 1fr; }
    .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
`;

const escape = (value) => String(value).replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const number = (value, digits = 2) => value == null ? "—" : value.toFixed(digits);
const percent = (fraction) => fraction == null ? "—" : `${number(fraction * 100)}%`;
const signed = (value) => value == null ? "—" : `${value > 0 ? "+" : ""}${number(value, 3)}`;
const axes = (x, y) => `<path class="axis" fill="none" d="M42 24V152H457"/>
  <text x="42" y="18">${y}</text><text x="250" y="194" text-anchor="middle">${x}</text>`;
const plot = (label, body) => `<svg viewBox="0 0 470 200" role="img" aria-label="${escape(label)}">${body}</svg>`;

function waveforms(p, [a, b]) {
  const amplitude = Math.max(0.01, ...p.waves.flat().map(Math.abs));
  return plot(`Peak-channel waveforms for units ${a} and ${b}; cosine ${number(p.cosine)}`,
    `${axes("Time (ms)", "Template amplitude (a.u.)")}
    <path class="axis" d="M42 88H457"/>
    <text x="37" y="93" text-anchor="end">0</text>
    <text x="37" y="38" text-anchor="end">${number(amplitude, 1)}</text>
    <text x="37" y="148" text-anchor="end">−${number(amplitude, 1)}</text>
    <text x="42" y="174">0</text><text x="247" y="174" text-anchor="middle">${number(p.duration_ms / 2)}</text>
    <text x="455" y="174" text-anchor="end">${number(p.duration_ms)}</text>
    ${p.waves.map((wave, i) => `<path class="wave-${i ? "b" : "a"}" fill="none" stroke-width="2"
      d="${wave.map((v, j) => `${j ? "L" : "M"}${42 + 415 * j / (wave.length - 1)},${88 - 55 * v / amplitude}`).join("")}"/>`).join("")}`);
}

function histogram(bins, lag, baseline = 0, refractory = 0) {
  const max = Math.max(1, baseline, ...bins);
  const y = (value) => 152 - 114 * value / max;
  const width = 415 / bins.length;
  const shade = 415 * refractory / lag;
  const left = 249.5 - shade / 2;
  const right = left + shade;
  return `${axes("Lag (ms)", "Spike pairs / 0.5 ms")}
    ${refractory ? `<rect class="window" x="${left}" y="24" width="${shade}" height="128"/>` : ""}
    ${bins.map((n, i) => `<rect class="ccg" x="${42 + i * width}" y="${y(n)}" width="${width * .88}" height="${152 - y(n)}"/>`).join("")}
    ${refractory ? `<path class="cutoff" d="M${left} 24V152 M${right} 24V152"/>
      <path class="baseline" d="M42 ${y(baseline)}H457"/>` : ""}
    <text x="36" y="44" text-anchor="end">${number(max, 0)}</text>
    <text x="42" y="174">−${lag}</text><text x="250" y="174" text-anchor="middle">0</text>
    <text x="457" y="174" text-anchor="end">+${lag}</text>`;
}

function metric(label, value, detail) {
  return `<div class="metric"><small>${label}</small><strong>${value}</strong><small>${detail}</small></div>`;
}

function unitCells(row) {
  return row
    ? `<td>${escape(row.label)}</td><td>${row.spikes}</td><td>${number(row.isi_per_second)}</td><td>${number(row.quality)}</td>`
    : "<td>—</td><td>—</td><td>—</td><td>—</td>";
}

let initialized;

export async function mount(container, ctx = {}) {
  const { signal } = ctx;
  signal?.throwIfAborted();
  // wasm-bindgen has one module instance; concurrent widgets must share initialization.
  initialized ??= init({
    module_or_path: ctx.wasmUrl || new URL("./sorrel_wasm_demo_bg.wasm", new URL(ctx.assetBaseUrl || ".", import.meta.url)),
  }).catch((error) => { initialized = undefined; throw error; });
  let cancelWait;
  try {
    await (signal ? Promise.race([initialized, new Promise((_, reject) => {
      cancelWait = () => reject(signal.reason);
      signal.addEventListener("abort", cancelWait, { once: true });
    })]) : initialized);
  } finally {
    if (cancelWait) signal.removeEventListener("abort", cancelWait);
  }
  signal?.throwIfAborted();

  const host = document.createElement("div");
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `<style>${styles}</style>
    <article aria-labelledby="title">
      <header>
        <div><div class="kicker">SORREL / CURATION SANDBOX</div><h2 id="title">Same Neuron or Two?</h2>
          <p class="muted">Compare two spike trains from a 60-second simulation. Would you merge them?</p></div>
        <div class="choices" role="group" aria-label="Candidate pair">
          <button data-act="same" aria-pressed="false">Unit 14 + Unit 19</button>
          <button data-act="decoy" aria-pressed="false">Unit 14 + Unit 27</button>
        </div>
        <button data-act="reset">Reset</button>
      </header>
      <div class="grid">
        <figure class="panel"><h3>Overlaid Waveforms</h3><div id="waves"></div></figure>
        <figure class="panel"><h3>Cross-Correlogram (CCG)</h3><div id="ccg"></div>
          <details><summary>Individual autocorrelograms</summary><div id="acgs"></div></details></figure>
      </div>
      <section class="block" aria-labelledby="preview"><h3 id="preview">Live Merge Preview</h3>
        <div id="metrics" class="metrics"></div><p id="warning" class="warning" hidden></p>
        <p id="feedback" role="status" aria-atomic="true"></p>
      </section>
      <div class="toolbar block" role="group" aria-label="Curation actions">
        <button class="primary" data-act="commit-merge">Commit Merge</button>
        <button data-act="keep-separate">Keep Separate</button><button data-act="label-good">Label Good</button>
        <button data-act="undo">Undo</button><button data-act="redo">Redo</button>
      </div>
      <section class="panel block" aria-labelledby="journal"><h3 id="journal">Branching History</h3>
        <p class="muted">Undo and make a different edit to create a branch. Select any entry to check it out.</p>
        <ul id="history"></ul>
      </section>
      <section class="panel block" aria-labelledby="nwb"><h3 id="nwb">NWB Units Preview</h3>
        <p id="digests" class="muted"></p>
        <div class="table" tabindex="0" role="region" aria-label="Before and after NWB Units">
          <table aria-label="NWB Units before and after curation"><thead>
            <tr><th rowspan="2" scope="col">Unit</th><th colspan="4" scope="colgroup">Before</th><th colspan="4" scope="colgroup">After</th><th rowspan="2" scope="col">Change</th></tr>
            <tr>${"<th scope=\"col\">Label</th><th scope=\"col\">Spikes</th><th scope=\"col\">ISI/s</th><th scope=\"col\">Quality</th>".repeat(2)}</tr>
          </thead><tbody id="rows"></tbody></table>
        </div>
      </section>
    </article>`;
  const find = (id) => root.getElementById(id);
  const actionButton = (action) => root.querySelector(`button[data-act="${action}"]`);
  const demo = new SorrelDemo();
  let visible = true;
  let disposed = false;
  let frame = 0;

  function draw() {
    const state = JSON.parse(demo.snapshot());
    const p = state.preview;
    const [a, b] = state.candidate_ids;
    for (const pair of ["same", "decoy"]) actionButton(pair).setAttribute("aria-pressed", state.pair === pair);
    for (const [action, allowed] of Object.entries({
      "commit-merge": state.can_merge, "keep-separate": state.can_keep, "label-good": state.can_label,
      undo: state.can_undo, redo: state.can_redo,
    })) actionButton(action).disabled = !allowed;
    find("waves").innerHTML = p ? `${waveforms(p, [a, b])}
      <p class="legend caption"><span><i class="dot"></i> Unit ${a} · ch ${p.peak_channels[0]}</span>
      <span><i class="dot b"></i> Unit ${b} · ch ${p.peak_channels[1]}</span>
      <span class="badge">Cosine ${number(p.cosine)}</span><span>${number(p.distance_um, 1)} µm apart</span></p>`
      : `<p class="muted">${state.blocked_by == null
        ? `Unit ${b} is no longer separate. Undo or check out a prior edit to compare the pair.`
        : `Unit ${a} already includes unit ${state.blocked_by}. Undo or check out an earlier entry to compare units ${a} and ${b}.`}</p>`;
    find("ccg").innerHTML = p ? `${plot(`Cross-correlogram; ${p.refractory_pairs} spike pairs in the refractory window`,
      histogram(p.ccg, p.lag_ms, p.ccg_baseline, p.refractory_ms))}
      <p class="caption"><b>${p.refractory_pairs} pairs</b> in the shaded ±${p.refractory_ms} ms refractory window.
      Dashed horizontal line: ${number(p.ccg_baseline)} expected pairs/bin for independent firing.</p>`
      : `<p class="muted">${state.blocked_by == null
        ? "Cross-correlogram unavailable after merge."
        : `Cross-correlogram paused while unit ${a} contains unit ${state.blocked_by}.`}</p>`;
    find("acgs").parentElement.hidden = !p;
    find("acgs").innerHTML = p ? p.acgs.map((bins, i) => plot(`Autocorrelogram for unit ${[a, b][i]}`,
      histogram(bins, p.lag_ms)) + `<p class="muted">Unit ${[a, b][i]} autocorrelogram</p>`).join("") : "";
    find("metrics").innerHTML = p ? [
      metric("Combined spikes", p.combined_spikes, "If committed"),
      metric("Merged ISI violations", percent(p.merged_isi.fraction), `${p.merged_isi.count} short intervals · ${number(p.merged_isi.per_second)}/s`),
      metric("Waveform cosine", number(p.cosine, 3), "Multichannel templates"),
      metric("Quality / contamination Δ", `${signed(p.composite_delta)} / ${signed(p.contamination_delta)}`,
        `Quality ${number(p.pre.composite)} → ${number(p.post.composite)}`),
    ].join("") : `<p class="muted">${state.blocked_by == null
      ? "Merge applied. See the live Units table for the result."
      : `Undo or check out an earlier history entry before evaluating units ${a} and ${b}.`}</p>`;
    find("warning").hidden = !p?.warning;
    find("warning").textContent = p?.warning ? "Sorrel warns that this merge degrades quality or increases estimated contamination." : "";
    const feedback = find("feedback");
    feedback.dataset.kind = state.feedback?.kind ?? "";
    if (feedback.textContent !== (state.feedback?.text ?? "")) feedback.textContent = state.feedback?.text ?? "";

    const history = find("history");
    const focused = history.contains(root.activeElement) ? root.activeElement.dataset.act : null;
    history.innerHTML = `<li><button data-act="root" aria-current="${state.head === null}"><code>root</code> · Original units${state.head === null ? " · HEAD" : ""}</button></li>` +
      state.history.map((node) => `<li ${node.active ? "data-active" : ""} style="margin-inline-start:${Math.min(node.depth + 1, 5) * 11}px">
        <button data-act="checkout:${node.id}" aria-current="${node.head}"><code>#${node.id} ${escape(node.hash)}</code> · ${escape(node.summary)}
        <small>from ${node.parent === null ? "root" : `#${node.parent}`}${node.branch ? " · branch" : ""}${node.head ? " · HEAD" : ""}</small></button></li>`).join("");
    if (focused) actionButton(focused)?.focus({ preventScroll: true });
    find("digests").textContent = `Journal digest · before ${state.nwb.before_digest.slice(0, 10)} · after ${state.nwb.after_digest.slice(0, 10)}`;
    find("rows").innerHTML = state.nwb.rows.map(({ before, after, status, merged_into }) => `<tr>
      <th scope="row">${before.id}</th>${unitCells(before)}${unitCells(after)}
      <td><span class="badge">${merged_into == null ? escape(status) : `Merged into ${merged_into}`}</span></td></tr>`).join("");
  }

  function repaint() {
    if (disposed || !visible || frame) return;
    frame = requestAnimationFrame(() => { frame = 0; draw(); });
  }

  function onThemeChange(theme = {}) {
    if (disposed) return;
    const base = theme?.scheme === "light" ? light : dark;
    const style = root.querySelector("article").style;
    for (const [key, fallback] of Object.entries(base)) style.setProperty(`--${key}`, theme?.[key] || fallback);
    style.setProperty("--orange", base === light ? "#9b4b00" : "#f28e2b");
  }

  function onVisibilityChange(next) {
    if (disposed) return;
    visible = next;
    if (visible) repaint();
    else { cancelAnimationFrame(frame); frame = 0; }
  }

  function click(event) {
    const button = event.target.closest("button[data-act]");
    if (!button || button.disabled) return;
    try {
      demo.act(button.dataset.act);
      repaint();
    } catch (error) {
      find("feedback").textContent = error.message;
    }
  }

  function unmount() {
    if (disposed) return;
    disposed = true;
    cancelAnimationFrame(frame);
    signal?.removeEventListener("abort", unmount);
    root.removeEventListener("click", click);
    host.remove();
    demo.free();
  }

  try {
    if (ctx.props?.initialPair === "decoy") demo.act("decoy");
    if (ctx.reducedMotion) host.setAttribute("data-reduced-motion", "");
    onThemeChange(ctx.theme);
    draw();
    root.addEventListener("click", click);
    signal?.addEventListener("abort", unmount, { once: true });
    container.append(host);
  } catch (error) {
    unmount();
    throw error;
  }
  return { unmount, onThemeChange, onVisibilityChange };
}
