import init, { SorrelDemo } from "./sorrel_wasm_demo.js";

const dark = {
  scheme: "dark", paper: "#0D141D", surface: "#152332", ink: "#F1F6F9",
  inkSoft: "#B1C4D5", line: "#344B60", accent: "#69D8E9",
  accentSoft: "#1C3848", secondary: "#FFAD8F",
};
const light = {
  scheme: "light", paper: "#fff", surface: "#f0f5f8", ink: "#102131",
  inkSoft: "#465667", line: "#b1bdc8", accent: "#006675",
  accentSoft: "#d8eff2", secondary: "#a13915",
};

const styles = `
  :host { display:block; container-type:inline-size }
  * { box-sizing:border-box }
  article {
    --mono:var(--pp-font-mono,monospace);
    background:var(--surface); color:var(--ink); color-scheme:var(--scheme);
    padding:clamp(16px,2.2cqi,32px); line-height:1.55; font-size:1rem;
    font-variant-numeric:tabular-nums; overflow-wrap:anywhere;
  }
  h2,h3,p,figure,ul { margin:0 }
  h2 { font-size:1.5rem; letter-spacing:-.025em; line-height:1.2 }
  h3 { font-size:1.16rem; line-height:1.3; margin-bottom:12px }
  p,small,summary { color:var(--inkSoft) }
  summary { cursor:pointer; padding-block:10px; color:var(--accent) }
  header,.choices,.toolbar,.legend { display:flex; align-items:center; flex-wrap:wrap; gap:8px }
  .toolbar { scroll-margin-block:160px 16px }
  header { gap:16px; margin-bottom:24px }
  header > div:first-child { margin-right:auto }
  button {
    background:var(--paper); color:var(--ink); font:inherit; font-weight:650;
    border:1px solid var(--inkSoft); border-radius:5px; padding:8px 16px;
    min-height:44px; cursor:pointer;
  }
  button:disabled { opacity:.55; cursor:not-allowed }
  button:enabled:hover,button[aria-current=true],button[aria-pressed=true] {
    color:var(--accent); background:var(--accentSoft); border-color:currentColor;
  }
  .primary { color:var(--paper); background:var(--accent); border-color:var(--accent) }
  .primary:enabled:hover { background:var(--ink); color:var(--paper); border-color:var(--ink) }
  :focus-visible { outline:3px solid var(--secondary); outline-offset:3px }
  .choices { flex-wrap:nowrap; position:relative }
  .choices button { font:500 .94rem var(--mono); padding:8px 12px 8px 28px }
  .choices::before,h3 .marker {
    display:inline-block; width:8px; height:8px; border-radius:50%; background:var(--accent);
  }
  .choices::before {
    content:""; position:absolute; left:12px; pointer-events:none; width:calc(50% + 4px); border-radius:0;
    background:radial-gradient(circle at 4px, var(--accent) 4px, transparent 4.5px);
  }
  .choices:has([data-act=decoy][aria-pressed=true])::before { transform:translateX(100%) }
  h3 .marker { margin:0 20px 3px 0 }
  article:has([data-act=decoy][aria-pressed=true]) .marker { transform:translateX(10px); background:var(--secondary) }
  @media (prefers-reduced-motion:no-preference) {
    article:not([data-paused]) .choices::before, article:not([data-paused]) .marker {
      transition:transform 240ms cubic-bezier(.22,1,.36,1);
    }
    article:not([data-paused]) button { transition:background-color 140ms,border-color 140ms }
  }
  .grid,.metrics { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px }
  .metrics { grid-template-columns:repeat(4,minmax(0,1fr)) }
  .metrics p { grid-column:1/-1 }
  .panel,.metric { background:var(--paper); border:1px solid var(--line); padding:16px; border-radius:6px; min-width:0 }
  .block { margin-top:24px }
  .metric strong { display:block; font:500 clamp(1rem,1.8cqi,1.4rem)/1.5 var(--mono); color:var(--accent) }
  small { font-size:.875rem; line-height:1.4; display:block }
  svg { display:block; width:100%; overflow:visible }
  text { fill:var(--inkSoft); font:16px var(--mono) }
  .axis { stroke:var(--inkSoft) }
  .ccg,.dot { fill:var(--accent); background:var(--accent) }
  .window { fill:var(--secondary); opacity:.2 }
  .wave-a { stroke:var(--accent); stroke-width:4 }
  .wave-b,.cutoff { stroke:var(--secondary); stroke-width:2 }
  .wave-b { stroke-dasharray:6 4 }
  .baseline { stroke:var(--ink); stroke-dasharray:4 4 }
  .caption { margin-top:12px; font-size:.94rem }
  .dot { display:inline-block; width:14px; height:3px; vertical-align:middle }
  .dot.b { background:none; border-top:3px dashed var(--secondary) }
  .legend { gap:4px 16px }
  .badge,b { color:var(--ink); font-weight:650 }
  .warning,#feedback:not(:empty) { margin-top:12px; border-left:3px solid; padding-left:12px; color:var(--secondary) }
  #feedback[data-kind=correct] { color:var(--accent) }
  [data-act=undo] { margin-left:auto }
  ul { padding:0; list-style:none }
  li { margin-top:8px }
  li button { text-align:left; border-color:var(--line); font-weight:450 }
  li[data-active] { border-left:2px solid var(--accent); padding-left:8px }
  code,#digests { font:400 .875rem/1.5 var(--mono) }
  table { width:100%; margin-top:16px; text-align:left; border-collapse:collapse; font-size:.94rem }
  th,td { vertical-align:top; border-top:1px solid var(--line); padding:10px }
  td { color:var(--inkSoft) }
  tbody th { width:20% }
  tr[data-changed] { background:var(--accentSoft) }
  tr[data-changed] small { color:var(--accent) }
  @container (max-width:900px) {
    .metrics { grid-template-columns:repeat(2,minmax(0,1fr)) }
    header > div:first-child { width:100% }
    .grid { grid-template-columns:minmax(0,1fr) }
    .toolbar button { flex:auto }
  }
  @container (max-width:520px) {
    header { gap:12px 8px }
    .metrics { gap:8px }
    .panel,.metric { padding:12px }
    .metric:last-child { grid-column:1/-1 }
    .metric:nth-child(3) { grid-column:1/-1 }
    .toolbar button,header > button { padding-inline:10px }
    .choices button { font-size:.81rem; padding-right:8px; padding-left:24px }
    .choices::before { margin-left:-4px }
    th,td { padding:8px 4px }
    tbody th { width:27% }
    table,small { font-size:.85rem }
    text { font-size:18px }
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
  return plot(`Peak-channel waveforms for units ${a} and ${b}; cosine ${number(p.cosine, 3)}`,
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

function unitCell(row) {
  if (!row) return "<td>—</td>";
  return `<td><b>${escape(row.label)}</b> · ${row.spikes} spikes
    <small>${number(row.isi_per_second)} ISI/s · ${number(row.quality)} quality</small>
    ${row.parents.length ? `<small>Parents: ${row.parents.join(", ")}</small>` : ""}
    ${row.tags.map(tag => `<small>${escape(tag)}</small>`).join("")}</td>`;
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
        <div><h2 id="title">Compare units</h2>
          <p>60 s synthetic recording · Choose a pair</p></div>
        <div class="choices" role="group" aria-label="Candidate pair">
          <button data-act="same" aria-pressed="false">14 + 19</button>
          <button data-act="decoy" aria-pressed="false">14 + 27</button>
        </div>
        <button data-act="reset">Reset</button>
      </header>
      <div class="grid">
        <figure class="panel"><h3><span class="marker"></span>Overlaid waveforms</h3><div id="waves"></div></figure>
        <figure class="panel"><h3><span class="marker"></span>Cross-correlogram</h3><div id="ccg"></div>
          <details><summary>Individual autocorrelograms</summary><div id="acgs"></div></details></figure>
      </div>
      <section class="block" aria-labelledby="preview"><h3 id="preview">Merge preview</h3>
        <div id="metrics" class="metrics"></div><p id="warning" class="warning" role="status" hidden></p>
        <p id="feedback" role="status" aria-atomic="true"></p>
      </section>
      <div class="toolbar block" role="group" aria-label="Curation actions">
        <button class="primary" data-act="commit-merge">Merge</button>
        <button data-act="keep-separate">Keep Separate</button><button data-act="label-good">Label Good</button>
        <button data-act="undo">Undo</button><button data-act="redo">Redo</button>
      </div>
      <section class="panel block" aria-labelledby="journal"><h3 id="journal">Branching history</h3>
        <p class="muted">Undo and make a different edit to create a branch. Select any entry to check it out.</p>
        <ul id="history"></ul>
      </section>
      <section class="panel block" aria-labelledby="nwb"><h3 id="nwb">NWB Units preview</h3>
        <p id="digests" class="muted"></p>
        <table aria-label="NWB Units before and after curation"><thead>
          <tr><th scope="col">Unit</th><th scope="col">Before</th><th scope="col">After</th></tr>
        </thead><tbody id="rows"></tbody></table>
      </section>
    </article>`;
  const find = (id) => root.getElementById(id);
  const article = root.querySelector("article");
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
    const active = root.activeElement;
    for (const [action, allowed] of Object.entries({
      "commit-merge": state.can_merge, "keep-separate": state.can_keep, "label-good": state.can_label,
      undo: state.can_undo, redo: state.can_redo,
    })) actionButton(action).disabled = !allowed;
    if (active?.disabled) actionButton(state.can_undo ? "undo" : "redo").focus({ preventScroll: true });
    find("waves").innerHTML = p ? `${waveforms(p, [a, b])}
      <p class="legend caption"><span><i class="dot"></i> Unit ${a} · ch ${p.peak_channels[0]}</span>
      <span><i class="dot b"></i> Unit ${b} · ch ${p.peak_channels[1]}</span>
      <span class="badge">Cosine ${number(p.cosine, 3)}</span><span>${number(p.distance_um, 1)} µm apart</span></p>`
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
    find("rows").innerHTML = state.nwb.rows.map(({ before, after, status, merged_into }) =>
      `<tr${status !== "unchanged" ? " data-changed" : ""}>
        <th scope="row">${before.id}<small>${merged_into == null ? (status === "unchanged" ? "No change" : escape(status)) : `Merged into ${merged_into}`}</small></th>
        ${unitCell(before)}${unitCell(after)}</tr>`).join("");
  }

  function repaint(toolbar) {
    if (disposed || !visible || frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      draw();
      // Applying a merge collapses both plots above the focused controls.
      toolbar?.scrollIntoView({ block: "nearest", behavior: "instant" });
    });
  }

  function onThemeChange(theme = {}) {
    if (disposed) return;
    const base = theme?.scheme === "light" ? light : dark;
    const style = article.style;
    for (const [key, fallback] of Object.entries(base)) style.setProperty(`--${key}`, theme?.[key] || fallback);
  }

  function onVisibilityChange(next) {
    if (disposed) return;
    visible = next;
    article.toggleAttribute("data-paused", !visible);
    if (visible) repaint();
    else { cancelAnimationFrame(frame); frame = 0; }
  }

  function click(event) {
    const button = event.target.closest("button[data-act]");
    if (!button || button.disabled) return;
    try {
      demo.act(button.dataset.act);
      repaint(button.closest(".toolbar"));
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
