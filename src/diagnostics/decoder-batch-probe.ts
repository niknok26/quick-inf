// Development check of the Qwen3-TTS codec decoder with a batch: streams of different lengths, right-padded with zero
// frames to one length, must give each stream the audio it gets alone (up to its own length); then the time.
//
//   /decoder-batch-probe.html?batch=4[&frames=100,60,100,80][&runs=8]
// Results in `window.__bench`.

import { getGpuDevice } from '../device/gpu';
import { bytesSource } from '../runtime/onnx/external-weights';
import { createGraphSession } from '../runtime/onnx/onnx-adapter';
import { loadOrt } from '../runtime/onnx/ort-env';

const params = new URLSearchParams(location.search);
const repo = params.get('model') ?? 'Qwen__Qwen3-TTS-12Hz-0.6B-Base';
const BATCH = Number(params.get('batch') ?? 4);
const RUNS = Number(params.get('runs') ?? 8);
const given = (params.get('frames') ?? '').split(',').filter(Boolean).map(Number);
const lengths = Array.from({ length: BATCH }, (_, b) => given[b] ?? 100 - b * 12);
const SAMPLES = 1920;

const state: { done: boolean; error?: string; log: string[]; results: Record<string, unknown> } = { done: false, log: [], results: {} };
(window as unknown as { __bench: typeof state }).__bench = state;
const out = document.getElementById('out')!;
const log = (line: string) => {
  state.log.push(line);
  out.textContent += line + '\n';
};
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;
let seed = 31337;
const random = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;

async function run(): Promise<void> {
  const ort = await loadOrt();
  const device = await getGpuDevice();
  const bytes = new Uint8Array(await (await fetch(`/__models/${repo}/local/tok_decoder_q4c8.onnx`)).arrayBuffer());
  const session = await createGraphSession(bytesSource(bytes), device, {}, []);
  const streams = lengths.map((n) => Array.from({ length: n }, () => Array.from({ length: 16 }, () => Math.floor(random() * 2048))));
  const decode = async (frames: number[][][], width: number): Promise<Float32Array> => {
    const codes = new BigInt64Array(frames.length * 16 * width);
    frames.forEach((f, b) => f.forEach((frame, t) => frame.forEach((c, g) => (codes[(b * 16 + g) * width + t] = BigInt(c)))));
    const res = await session.run({ codes: new ort.Tensor('int64', codes, [frames.length, 16, width]) });
    const audio = (res.audio!.data as Float32Array).slice();
    res.audio!.dispose();
    return audio;
  };
  const width = Math.max(...lengths);
  const batched = await decode(streams, width);
  let maxDiff = 0;
  let maxTail = 0;
  for (let b = 0; b < BATCH; b++) {
    const alone = await decode([streams[b]!], lengths[b]!);
    for (let i = 0; i < lengths[b]! * SAMPLES; i++) maxDiff = Math.max(maxDiff, Math.abs(alone[i]! - batched[b * width * SAMPLES + i]!));
    for (let i = 0; i < alone.length; i++) maxTail = Math.max(maxTail, Math.abs(alone[i]!));
  }
  log(`${BATCH} streams of ${lengths.join(',')} frames padded to ${width}: max |difference| to each alone ${maxDiff.toExponential(2)} (audio peak ${maxTail.toFixed(3)})`);
  const alone: number[] = [];
  const together: number[] = [];
  for (let r = 0; r < RUNS + 2; r++) {
    let t = performance.now();
    for (let b = 0; b < BATCH; b++) await decode([streams[b]!], lengths[b]!);
    if (r >= 2) alone.push(performance.now() - t);
    t = performance.now();
    await decode(streams, width);
    if (r >= 2) together.push(performance.now() - t);
  }
  state.results = { maxDiff, oneByOneMs: +median(alone).toFixed(0), batchedMs: +median(together).toFixed(0) };
  log(`${BATCH} streams: one by one ${median(alone).toFixed(0)} ms, batched ${median(together).toFixed(0)} ms`);
}

run()
  .catch((err: unknown) => {
    state.error = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
    log(`error: ${state.error}`);
  })
  .finally(() => {
    state.done = true;
  });
