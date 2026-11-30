// Development check and timing of the BATCHED merged Qwen3-TTS code-predictor graph (tools/export/merge_qwen3_tts_cp.py
// --batch B): B streams (slides) per run. Every stream's codes and embedding sum must equal what the one-stream graph
// gives for the same hidden state, first code and noise; then the time per run for B streams against one.
//
//   /cp-batch-probe.html?batch=4[&file=frame_b4.onnx][&dir=code_predictor_i8][&frames=20]
// Results in `window.__bench`.

import { getGpuDevice } from '../device/gpu';
import { bytesSource } from '../runtime/onnx/external-weights';
import { createGraphSession } from '../runtime/onnx/onnx-adapter';
import { loadOrt } from '../runtime/onnx/ort-env';

const params = new URLSearchParams(location.search);
const repo = params.get('model') ?? 'Qwen__Qwen3-TTS-12Hz-0.6B-Base';
const dir = params.get('dir') ?? 'code_predictor_i8';
const BATCH = Number(params.get('batch') ?? 4);
const file = params.get('file') ?? `frame_b${BATCH}.onnx`;
const FRAMES = Number(params.get('frames') ?? 20);
const WIDTH = 1024;
const GROUP = 2048;
const STEPS = 15;
const TEMPERATURE = 0.9;

const state: { done: boolean; error?: string; log: string[]; results: Record<string, unknown> } = { done: false, log: [], results: {} };
(window as unknown as { __bench: typeof state }).__bench = state;
const out = document.getElementById('out')!;
const log = (line: string) => {
  state.log.push(line);
  out.textContent += line + '\n';
};
const fetchBytes = async (url: string) => {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
};
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
let seed = 424242;
const random = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;
const gumbel = (n: number) => Float32Array.from({ length: n }, () => -TEMPERATURE * Math.log(-Math.log(1e-6 + random() * (1 - 2e-6))));

async function run(): Promise<void> {
  const ort = await loadOrt();
  const device = await getGpuDevice();
  const base = `/__models/${repo}/local/${dir}`;
  const [single, batched, data] = await Promise.all([fetchBytes(`${base}/frame.onnx`), fetchBytes(`${base}/${file}`), fetchBytes(`${base}/model.onnx.data`)]);
  const external = { 'model.onnx.data': bytesSource(data) };
  const one = await createGraphSession(bytesSource(single), device, external, []);
  const many = await createGraphSession(bytesSource(batched), device, external, []);
  log(`sessions ready: one-stream and ${BATCH}-stream (${file})`);

  type Streams = { hidden: Float32Array[]; c0: number[]; noise: Float32Array[] };
  const streams = (): Streams => ({
    hidden: Array.from({ length: BATCH }, () => Float32Array.from({ length: WIDTH }, () => (random() - 0.5) * 2)),
    c0: Array.from({ length: BATCH }, () => Math.floor(random() * 2048)),
    noise: Array.from({ length: BATCH }, () => gumbel(STEPS * GROUP)),
  });
  async function runOne(s: Streams, b: number) {
    const res = await one.run({
      hidden: new ort.Tensor('float32', s.hidden[b]!, [1, 1, WIDTH]),
      c0: new ort.Tensor('int64', BigInt64Array.of(BigInt(s.c0[b]!)), [1, 1]),
      gumbel: new ort.Tensor('float32', s.noise[b]!, [STEPS, 1, GROUP]),
    });
    const codes = Array.from(res.codes!.data as Float32Array, Math.round);
    const sum = (res.embed_sum!.data as Float32Array).slice();
    res.codes!.dispose();
    res.embed_sum!.dispose();
    return { codes, sum };
  }
  async function runMany(s: Streams) {
    const hidden = new Float32Array(BATCH * WIDTH);
    const noise = new Float32Array(BATCH * STEPS * GROUP);
    s.hidden.forEach((h, b) => hidden.set(h, b * WIDTH));
    s.noise.forEach((n, b) => noise.set(n, b * STEPS * GROUP));
    const res = await many.run({
      hidden: new ort.Tensor('float32', hidden, [BATCH, 1, WIDTH]),
      c0: new ort.Tensor('int64', BigInt64Array.from(s.c0, BigInt), [BATCH, 1]),
      gumbel: new ort.Tensor('float32', noise, [BATCH, STEPS, GROUP]),
    });
    const codes = Array.from(res.codes!.data as Float32Array, Math.round);
    const sum = (res.embed_sum!.data as Float32Array).slice();
    res.codes!.dispose();
    res.embed_sum!.dispose();
    return { codes, sum };
  }

  // Correctness: stream b of the batch equals the one-stream graph on the same inputs.
  let mismatches = 0;
  let maxSumDiff = 0;
  const trials = 6;
  for (let t = 0; t < trials; t++) {
    const s = streams();
    const m = await runMany(s);
    for (let b = 0; b < BATCH; b++) {
      const o = await runOne(s, b);
      const mine = m.codes.slice(b * STEPS, (b + 1) * STEPS);
      if (!o.codes.every((c, i) => c === mine[i])) {
        mismatches++;
        if (mismatches <= 3) log(`trial ${t} stream ${b}: codes differ\n  one   ${o.codes.join(',')}\n  batch ${mine.join(',')}`);
      }
      for (let i = 0; i < WIDTH; i++) maxSumDiff = Math.max(maxSumDiff, Math.abs(o.sum[i]! - m.sum[b * WIDTH + i]!));
    }
  }
  log(`${trials} trials x ${BATCH} streams: ${trials * BATCH - mismatches} identical code sets; max |embed_sum difference| ${maxSumDiff.toExponential(2)}`);
  const distinct = new Set(streamsSample(await runMany(streams()))).size;
  log(`streams give different codes from each other: ${distinct > 1}`);

  for (let i = 0; i < 3; i++) {
    const s = streams();
    await runMany(s);
    await runOne(s, 0);
  }
  const t1: number[] = [];
  const tn: number[] = [];
  for (let i = 0; i < FRAMES; i++) {
    const s = streams();
    let t = performance.now();
    await runOne(s, 0);
    t1.push(performance.now() - t);
    t = performance.now();
    await runMany(s);
    tn.push(performance.now() - t);
  }
  const summary = { oneStreamMs: +median(t1).toFixed(1), batchMs: +median(tn).toFixed(1), batch: BATCH };
  state.results = { ...summary, mismatches, maxSumDiff };
  log(`per run, median of ${FRAMES}: 1 stream ${summary.oneStreamMs} ms; ${BATCH} streams ${summary.batchMs} ms (${(summary.batchMs / BATCH).toFixed(1)} ms per stream)`);
}

function streamsSample(r: { codes: number[] }): string[] {
  return Array.from({ length: BATCH }, (_, b) => r.codes.slice(b * STEPS, (b + 1) * STEPS).join(','));
}

run()
  .catch((err: unknown) => {
    state.error = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
    log(`error: ${state.error}`);
  })
  .finally(() => {
    state.done = true;
  });
