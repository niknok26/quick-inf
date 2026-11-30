// Graph-capture probe for the per-step code-predictor builder graph.
// Loads the int8 builder graph, creates two sessions (uncaptured and captured),
// runs STEPS steps each, measures per-step timing, and checks logits parity.
//
//   /capture-probe.html?model=Qwen__Qwen3-TTS-12Hz-0.6B-Base&kv=32&steps=15&runs=3
// Results in `window.__bench`.

import { getGpuDevice } from '../device/gpu';
import { loadOrt } from '../runtime/onnx/ort-env';
import { bytesSource } from '../runtime/onnx/external-weights';

const params = new URLSearchParams(location.search);
const repo = params.get('model') ?? 'Qwen__Qwen3-TTS-12Hz-0.6B-Base';
const STEPS = Number(params.get('steps') ?? 15);
const KV_LEN = Number(params.get('kv') ?? 32);
const HEAD_DIM = 128;
const KV_HEADS = 8;
const LAYERS = 5;
const WIDTH = 1024;
const BASE_RUNS = Number(params.get('runs') ?? 3);
const WARMUP = 5;

const state: { done: boolean; error?: string; log: string[]; results: Record<string, unknown> } = { done: false, log: [], results: {} };
(window as unknown as { __bench: typeof state }).__bench = state;
const out = document.getElementById('out')!;
const log = (line: string) => { state.log.push(line); out.textContent += line + '\n'; };

const fetchBytes = async (url: string) => {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
};

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;

let seed = 987654321;
const random = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;

async function run(): Promise<void> {
  const ort = await loadOrt();
  const device = await getGpuDevice();
  if (!device) {
    state.error = 'No WebGPU device available';
    log('error: no WebGPU device');
    state.done = true;
    return;
  }

  const base = `/__models/${repo}/local`;
  log(`loading graph from ${base}/code_predictor_i8/model.onnx ...`);

  const [graph, data] = await Promise.all([
    fetchBytes(`${base}/code_predictor_i8/model.onnx`),
    fetchBytes(`${base}/code_predictor_i8/model.onnx.data`),
  ]);

  // Use modelInput-style externalData: array of { path, data }
  const extData = [{ path: 'model.onnx.data', data: bytesSource(data) }];

  // --- Create UNCAPTURED session ---
  log('creating uncaptured session ...');
  let uncapturedSession: ReturnType<typeof ort.InferenceSession.create> | null = null;
  try {
    uncapturedSession = await ort.InferenceSession.create(graph, {
      externalData: extData,
      executionProviders: [{ name: 'webgpu', device, storageBufferCacheMode: 'bucket' }],
      graphOptimizationLevel: 'all',
      enableCpuMemArena: false,
    });
    log('uncaptured session created OK');
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    log(`uncaptured session failed: ${msg}`);
    state.error = `Uncaptured session creation failed: ${msg}`;
    state.done = true;
    return;
  }

  // --- Create CAPTURED session ---
  log('creating captured session (enableGraphCapture) ...');
  let capturedSession: ReturnType<typeof ort.InferenceSession.create> | null = null;
  let captureError: string | null = null;
  try {
    capturedSession = await ort.InferenceSession.create(graph, {
      externalData: extData,
      executionProviders: [{
        name: 'webgpu',
        device,
        storageBufferCacheMode: 'bucket',
        qiOptions: { maxNumPendingDispatches: '256', enableGraphCapture: '1', enableInt64: '1' },
      }],
      graphOptimizationLevel: 'all',
      enableCpuMemArena: false,
    });
    log('captured session created OK');
  } catch (err) {
    captureError = err instanceof Error ? err.message : String(err);
    log(`captured session FAILED: ${captureError}`);
  }

  if (!capturedSession && !uncapturedSession) {
    state.error = 'Both sessions failed';
    state.done = true;
    return;
  }

  // --- Helper: create empty past tensor ---
  const emptyPast = (): ort.Tensor =>
    new ort.Tensor('float32', new Float32Array(0), [1, KV_HEADS, 0, HEAD_DIM]);

  // --- Helper: prepare inputs for a step ---
  function makeFeeds(hidden: Float32Array, totalLen: number, pastKv: Record<string, ort.Tensor> | undefined): Record<string, ort.Tensor> {
    const feeds: Record<string, ort.Tensor> = {
      inputs_embeds: new ort.Tensor('float32', hidden, [1, 1, WIDTH]),
      attention_mask: new ort.Tensor('int64', new BigInt64Array(totalLen).fill(1n), [1, totalLen]),
    };
    if (pastKv) {
      Object.assign(feeds, pastKv);
    } else {
      for (let i = 0; i < LAYERS; i++) {
        feeds[`past_key_values.${i}.key`] = emptyPast();
        feeds[`past_key_values.${i}.value`] = emptyPast();
      }
    }
    return feeds;
  }

  // --- Helper: extract present tensors from outputs ---
  function extractPresent(outputs: Record<string, unknown>): Record<string, ort.Tensor> {
    const present: Record<string, ort.Tensor> = {};
    for (let i = 0; i < LAYERS; i++) {
      for (const side of ['key', 'value'] as const) {
        const name = `present.${i}.${side}`;
        present[name] = outputs[name] as ort.Tensor;
      }
    }
    return present;
  }

  // --- Correctness check: single step ---
  log('correctness check (single-step logits)...');
  const trialHidden = Float32Array.from({ length: WIDTH }, () => (random() - 0.5) * 2);

  const uncF1 = makeFeeds(trialHidden, 1, undefined);
  const uncR1 = await uncapturedSession.run!(uncF1);
  const uncLogits = new Float32Array((uncR1['logits'] as ort.Tensor).data as ArrayBuffer);

  let maxDiff = 0;
  if (capturedSession) {
    const capF1 = makeFeeds(trialHidden, 1, undefined);
    const capR1 = await capturedSession.run!(capF1, { runOptions: { runId: 'cap-test' } });
    const capLogits = new Float32Array((capR1['logits'] as ort.Tensor).data as ArrayBuffer);
    for (let i = 0; i < uncLogits.length; i++) {
      const d = Math.abs(uncLogits[i] - capLogits[i]);
      if (d > maxDiff) maxDiff = d;
    }
    log(`single-step logits: uncaptured[${uncLogits.length}] vs captured[${capLogits.length}], max |diff| = ${maxDiff.toExponential(4)}`);
    (capR1['logits'] as ort.Tensor)?.dispose();
    for (const k of Object.keys(capR1)) {
      if (k.startsWith('present.')) (capR1[k] as ort.Tensor)?.dispose();
    }
  } else {
    log('no captured session — skipping single-step correctness');
  }

  // Dispose uncaptured resources
  (uncR1['logits'] as ort.Tensor)?.dispose();
  (uncR1['hidden_states'] as ort.Tensor)?.dispose();
  for (const k of Object.keys(uncR1)) {
    if (k.startsWith('present.')) (uncR1[k] as ort.Tensor)?.dispose();
  }

  // --- Multi-step correctness: 15 steps ---
  log('multi-step correctness (15 steps)...');
  let multiMaxDiff = 0;
  const stepDiffs: [number, number][] = [];

  let totalLength = 0;
  let pastKU: Record<string, ort.Tensor> | null = null;

  for (let step = 0; step < STEPS; step++) {
    totalLength++;
    const hidden = Float32Array.from({ length: WIDTH }, () => (random() - 0.5) * 2);

    const uncF = makeFeeds(hidden, totalLength, pastKU || undefined);
    const uncR = await uncapturedSession.run!(uncF);
    const uncL = new Float32Array((uncR['logits'] as ort.Tensor).data as ArrayBuffer);

    if (capturedSession) {
      const capF = makeFeeds(hidden, totalLength, pastKU || undefined);
      const capR = await capturedSession.run!(capF, { runOptions: { runId: `step-${step}` } });
      const capL = new Float32Array((capR['logits'] as ort.Tensor).data as ArrayBuffer);
      const diff = Math.max(...Array.from(uncL).map((v, i) => Math.abs(v - capL[i]!)));
      stepDiffs.push([step, diff]);
      if (diff > multiMaxDiff) multiMaxDiff = diff;
      (capR['logits'] as ort.Tensor)?.dispose();
      for (const k of Object.keys(capR)) {
        if (k.startsWith('present.')) (capR[k] as ort.Tensor)?.dispose();
      }
    }

    // Update past with present from uncaptured run
    if (pastKU) {
      for (const k of Object.keys(pastKU)) pastKU[k].dispose();
    }
    pastKU = extractPresent(uncR);
    (uncR['logits'] as ort.Tensor)?.dispose();
    (uncR['hidden_states'] as ort.Tensor)?.dispose();
    for (const k of Object.keys(uncR)) {
      if (!k.startsWith('present.')) (uncR[k] as ort.Tensor)?.dispose();
    }
  }

  log(`multi-step max |diff| after ${STEPS} steps: ${multiMaxDiff.toExponential(4)}`);
  if (pastKU) {
    for (const v of Object.values(pastKU)) v.dispose();
  }

  // --- Timing measurement ---
  log('timing measurement...');

  // Warmup
  for (let w = 0; w < WARMUP; w++) {
    const h = Float32Array.from({ length: WIDTH }, () => (random() - 0.5) * 2);
    await uncapturedSession.run!(makeFeeds(h, 1, undefined));
    if (capturedSession) {
      await capturedSession.run!(makeFeeds(h, 1, undefined), { runOptions: { runId: `warmup-${w}` } });
    }
  }

  const uncTimes: number[] = [];
  const capTimes: number[] = [];
  const uncPerStep: number[] = [];
  const capPerStep: number[] = [];

  for (let run = 0; run < BASE_RUNS; run++) {
    // Uncaptured: 15 steps with readback each step
    let t0 = performance.now();
    let totalLenU = 0;
    let pastKU2: Record<string, ort.Tensor> | null = null;
    for (let s = 0; s < STEPS; s++) {
      totalLenU++;
      const h = Float32Array.from({ length: WIDTH }, () => (random() - 0.5) * 2);
      const f = makeFeeds(h, totalLenU, pastKU2 || undefined);
      const r = await uncapturedSession.run!(f);
      const l = new Float32Array((r['logits'] as ort.Tensor).data as ArrayBuffer);
      (r['logits'] as ort.Tensor).dispose();
      (r['hidden_states'] as ort.Tensor)?.dispose();
      const present = extractPresent(r);
      for (const p of Object.values(present)) p.dispose();
      if (pastKU2) {
        for (const k of Object.keys(pastKU2)) pastKU2[k].dispose();
      }
      pastKU2 = present;
    }
    const uncElapsed = performance.now() - t0;
    uncTimes.push(uncElapsed);
    uncPerStep.push(uncElapsed / STEPS);
    log(`run ${run}: uncaptured ${STEPS} steps = ${uncElapsed.toFixed(1)} ms (${(uncElapsed / STEPS).toFixed(2)} ms/step)`);
    if (pastKU2) {
      for (const v of Object.values(pastKU2)) v.dispose();
    }

    // Captured: 15 steps, NO readback until the end
    t0 = performance.now();
    let totalLenC = 0;
    let pastKC2: Record<string, ort.Tensor> | null = null;
    for (let s = 0; s < STEPS; s++) {
      totalLenC++;
      const h = Float32Array.from({ length: WIDTH }, () => (random() - 0.5) * 2);
      const f = makeFeeds(h, totalLenC, pastKC2 || undefined);
      const r = await capturedSession!.run!(f, { runOptions: { runId: `measure-${run}-${s}` } });
      (r['logits'] as ort.Tensor)?.dispose();
      (r['hidden_states'] as ort.Tensor)?.dispose();
      const present = extractPresent(r);
      for (const p of Object.values(present)) p.dispose();
      if (pastKC2) {
        for (const k of Object.keys(pastKC2)) pastKC2[k].dispose();
      }
      pastKC2 = present;
    }
    await device.queue.onSubmittedWorkDone();
    const capElapsed = performance.now() - t0;
    capTimes.push(capElapsed);
    capPerStep.push(capElapsed / STEPS);
    log(`run ${run}: captured ${STEPS} steps (no readback) = ${capElapsed.toFixed(1)} ms (${(capElapsed / STEPS).toFixed(2)} ms/step)`);
    if (pastKC2) {
      for (const v of Object.values(pastKC2)) v.dispose();
    }
  }

  // --- Summary ---
  const summary = {
    captureOk: capturedSession !== null,
    captureError: captureError,
    singleStepMaxDiff: maxDiff,
    multiStepMaxDiff: multiMaxDiff,
    uncapturedMs: uncTimes.map(t => +t.toFixed(1)),
    capturedMs: capTimes.map(t => +t.toFixed(1)),
    uncapturedMedianMs: +median(uncTimes).toFixed(1),
    capturedMedianMs: +median(capTimes).toFixed(1),
    uncapturedBestMs: +Math.min(...uncTimes).toFixed(1),
    capturedBestMs: +Math.min(...capTimes).toFixed(1),
    uncapturedPerStepMedianMs: +median(uncPerStep).toFixed(2),
    capturedPerStepMedianMs: +median(capPerStep).toFixed(2),
    steps: STEPS,
    kvLen: KV_LEN,
    runs: BASE_RUNS,
  };
  state.results = summary;
  log('=== SUMMARY ===');
  log(`graph capture: ${summary.captureOk ? 'YES' : 'NO'}`);
  if (captureError) log(`capture error: ${captureError}`);
  log(`single-step max |logit diff|: ${maxDiff.toExponential(4)}`);
  log(`multi-step max |logit diff| (${STEPS} steps): ${multiMaxDiff.toExponential(4)}`);
  log(`uncaptured ${STEPS}-step median: ${summary.uncapturedMedianMs} ms, best: ${summary.uncapturedBestMs} ms`);
  log(`captured ${STEPS}-step median: ${summary.capturedMedianMs} ms, best: ${summary.capturedBestMs} ms`);
  log(`per-step median: uncaptured ${summary.uncapturedPerStepMedianMs} ms, captured ${summary.capturedPerStepMedianMs} ms`);
  state.done = true;
}

run().catch((err: unknown) => {
  state.error = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
  log(`error: ${state.error}`);
  state.done = true;
});
