// Render the click-to-load sandbox's first frame from the same WASM build it mounts.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [, , bundle, out] = process.argv;
const { initSync, SorrelDemo } = await import(pathToFileURL(resolve(bundle, "sorrel_wasm_demo.js")));
initSync({ module: readFileSync(resolve(bundle, "sorrel_wasm_demo_bg.wasm")) });
const demo = new SorrelDemo();
const { candidate_ids: units, preview: p } = JSON.parse(demo.snapshot());
demo.free();

function poster(mobile) {
  const width = mobile ? 350 : 1160;
  const left = mobile ? 16 : 156;
  const right = width - (mobile ? 16 : 48);
  const calibration = mobile ? right : width - 24;
  const lane = mobile ? 141 : 134;
  const bottom = 2 * lane;
  const amplitudes = p.waves.flat();
  const scale = (lane - (mobile ? 44 : 22)) / (Math.max(...amplitudes) - Math.min(...amplitudes));
  const x = t => (left + (right - left) * t / p.duration_ms).toFixed(2);
  const ticks = [];
  for (let i = 0; i * 0.1 < p.duration_ms; i++) {
    const major = i % 5 === 0;
    const at = x(i / 10);
    ticks.push(`<path stroke="${major ? '#385268' : '#203648'}" d="M${at} 0V${bottom + (major ? 7 : 3)}"/>`);
    if (major) ticks.push(`<text x="${at}" y="${bottom + 24}" text-anchor="${i ? 'middle' : 'start'}">${(i / 10).toFixed(1)}</text>`);
  }
  const traces = p.waves.map((wave, i) => {
    const zero = i * lane + (mobile ? 68 : 46);
    const y = v => (zero - v * scale).toFixed(2);
    const coords = wave.map((v, j) => `${x(j * p.duration_ms / (wave.length - 1))},${y(v)}`);
    const peak = wave.indexOf(Math.min(...wave));
    const color = i ? '#FFAD8F' : '#69D8E9';
    const label = mobile ? i * lane + 25 : zero + 6;
    return `<path d="M${left} ${zero}H${right}" stroke="#547086" stroke-dasharray="3 4"/>
      <text x="${mobile ? 16 : 28}" y="${label}" font-size="${mobile ? 16 : 22}" font-weight="bold" fill="${color}">Unit ${units[i]}</text>
      <text x="${mobile ? 104 : 28}" y="${mobile ? label : label + 24}">CH ${p.peak_channels[i]}</text>
      <polyline fill="none" stroke="${color}" stroke-linejoin="round" stroke-width="${mobile ? 2 : 3}" points="${coords.join(' ')}"/>
      <circle cx="${x(peak * p.duration_ms / (wave.length - 1))}" cy="${y(wave[peak])}" r="4" stroke="${color}" stroke-width="2" fill="#0D141D"/>`;
  });
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${bottom + 36}" viewBox="0 0 ${width} ${bottom + 36}" font-family="monospace" font-size="${mobile ? 12 : 18}" fill="#B1C4D5">
    <title>Peak-channel templates, units ${units.join(' and ')}. Time in milliseconds, amplitude in arbitrary units.</title>
    <rect width="100%" height="100%" fill="#101C29"/>
    ${ticks.join('\n')}
    <path d="M0 ${lane}H${width}M0 ${bottom}H${width}" stroke="#344B60"/>
    ${traces.join('\n')}
    <path d="M${calibration - 6} 12h6v${scale / 2}h-6" stroke="#B1C4D5" fill="none"/>
    <text x="${calibration - 12}" y="28" text-anchor="end">0.5 a.u.</text>
    <text x="${right}" y="${bottom + 24}" text-anchor="end">${p.duration_ms.toFixed(2)} ms</text>
  </svg>`;
}

mkdirSync(out, { recursive: true });
for (const size of ["desktop", "mobile"]) writeFileSync(resolve(out, `${size}.svg`), poster(size === "mobile"));
