// Development probe: does ONNX Runtime WebGPU graph capture speed up the Qwen3-TTS code predictor's per-step graph?
// The int8 builder graph (5 layers, 71 nodes) is rewired the way the chat models' static cache is (GroupQueryAttention
// takes its lengths from GPU inputs; the mask's CPU-side shape arithmetic goes: staticAttentionInputs), then a frame is
// run as the engine would: a 2-position prefill (uncaptured) and 14 single-position steps, with KV buffers shared by
// past and present, in four ways (uncaptured / captured session, logits read back each step / only a final fence).
//
//   /capture-probe.html?model=Qwen__Qwen3-TTS-12Hz-0.6B-Base&frames=30[&dir=code_predictor_i8]
// Results in `window.__bench`.

import { getGpuAdapter, getGpuDevice } from '../device/gpu';
import { bytesSource, staticAttentionInputs, SEQLENS_INPUT, TOTAL_LENGTH_INPUT } from '../runtime/onnx/external-weights';
import { modelInput } from '../runtime/onnx/onnx-adapter';
import { loadOrt } from '../runtime/onnx/ort-env';

const params = new URLSearchParams(location.search);
const repo = params.get('model') ?? 'Qwen__Qwen3-TTS-12Hz-0.6B-Base';
const dir = params.get('dir') ?? 'code_predictor_i8';
const FRAMES = Number(params.get('frames') ?? 30);
const WARMUP = 6;
const BATCH = Number(params.get('batch') ?? 1);
const LAYERS = Number(params.get('layers') ?? 5);
const KV_HEADS = 8;
const HEAD_DIM = 128;
const WIDTH = 1024;
const LOGITS = Number(params.get('logits') ?? 30720);
const MAX_LENGTH = Number(params.get('maxlen') ?? 32);
const STEPS = Number(params.get('steps') ?? 15);
const STORAGE = 0x80;
const COPY_SRC = 0x4;
const COPY_DST = 0x8;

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
let seed = 12345;
const random = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;

async function run(): Promise<void> {
  const ort = await loadOrt();
  type Tensor = InstanceType<typeof ort.Tensor>;
  type Session = Awaited<ReturnType<typeof ort.InferenceSession.create>>;
  const device = await getGpuDevice();
  const adapter = await getGpuAdapter();
  if (adapter) ort.env.webgpu.adapter = adapter;
  const base = `/__models/${repo}/local/${dir}`;
  const [graphBytes, dataBytes] = await Promise.all([fetchBytes(`${base}/model.onnx`), fetchBytes(`${base}/model.onnx.data`)]);
  const input = modelInput(bytesSource(graphBytes), { 'model.onnx.data': bytesSource(dataBytes) });
  const read = (location: string, offset: number, length: number) => input.sources[location]?.read(offset, length) ?? null;
  const rewired = staticAttentionInputs(input.bytes, read);
  if (!rewired) throw new Error('staticAttentionInputs: not a static-cache graph');
  log(`graph rewired for static attention (${input.bytes.length} -> ${rewired.graph.length} bytes, rotary tables: ${rewired.rotaryFrequencies ? 'as inputs' : 'in the graph'})`);

  const options = (capture: boolean) => ({
    externalData: input.externalData,
    executionProviders: [
      { name: 'webgpu', device, storageBufferCacheMode: 'lazyRelease', qiOptions: { maxNumPendingDispatches: '256', ...(capture && { enableGraphCapture: '1', enableInt64: '1' }) } },
    ],
    preferredOutputLocation: 'gpu-buffer' as const,
    graphOptimizationLevel: 'all' as const,
    enableCpuMemArena: false,
  });
  const plain: Session = await ort.InferenceSession.create(rewired.graph, options(false) as never);
  log(`uncaptured session ready; inputs: ${plain.inputNames.join(', ')}`);
  let captured: Session;
  try {
    captured = await ort.InferenceSession.create(rewired.graph, options(true) as never);
    log('captured session created (graph capture accepted)');
  } catch (err) {
    log(`captured session FAILED: ${err instanceof Error ? err.message : String(err)}`);
    state.results = { captureCreated: false, error: String(err) };
    return;
  }

  interface Store {
    kv: Tensor[];
    kvNames: string[];
    presentNames: string[];
    mask: Tensor;
    seqlens: Tensor;
    total: Tensor;
    embeds: Tensor;
    logits: Tensor;
  }
  const buffer = (dataType: 'float32' | 'int64' | 'int32', dims: number[]) => {
    const bytes = dims.reduce((a, b) => a * b, 1) * (dataType === 'int64' ? 8 : 4);
    const gpuBuffer = device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage: STORAGE | COPY_SRC | COPY_DST });
    return ort.Tensor.fromGpuBuffer(gpuBuffer, { dataType, dims, dispose: () => gpuBuffer.destroy() });
  };
  /** Reads a static GPU tensor (they have no downloader of their own) through a staging buffer. */
  const download = async (tensor: Tensor): Promise<Float32Array> => {
    const source = tensor.gpuBuffer as GPUBuffer;
    const staging = device.createBuffer({ size: source.size, usage: 0x1 | COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, staging, 0, source.size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(1);
    const data = new Float32Array(staging.getMappedRange().slice(0));
    staging.destroy();
    return data.subarray(0, LOGITS);
  };
  const makeStore = (): Store => {
    const names = Array.from({ length: LAYERS }, (_, i) => [`${i}.key`, `${i}.value`]).flat();
    const mask = buffer('int64', [BATCH, MAX_LENGTH]);
    device.queue.writeBuffer(mask.gpuBuffer as GPUBuffer, 0, new BigInt64Array(BATCH * MAX_LENGTH).fill(1n));
    return {
      kv: names.map(() => buffer('float32', [BATCH, KV_HEADS, MAX_LENGTH, HEAD_DIM])),
      kvNames: names.map((n) => `past_key_values.${n}`),
      presentNames: names.map((n) => `present.${n}`),
      mask,
      seqlens: buffer('int32', [BATCH]),
      total: buffer('int32', []),
      embeds: buffer('float32', [BATCH, 1, WIDTH]),
      logits: buffer('float32', [BATCH, 1, LOGITS]),
    };
  };
  const writeLengths = (s: Store, total: number) => {
    device.queue.writeBuffer(s.seqlens.gpuBuffer as GPUBuffer, 0, new Int32Array(BATCH).fill(total - 1));
    device.queue.writeBuffer(s.total.gpuBuffer as GPUBuffer, 0, Int32Array.of(total));
  };
  const kvFeeds = (s: Store) => {
    const feeds: Record<string, Tensor> = {};
    s.kvNames.forEach((n, i) => (feeds[n] = s.kv[i]!));
    const fetches: Record<string, Tensor | null> = {};
    s.presentNames.forEach((n, i) => (fetches[n] = s.kv[i]!));
    return { feeds, fetches };
  };
  const inputsOf = () => Array.from({ length: STEPS + 1 }, () => Float32Array.from({ length: WIDTH }, () => (random() - 0.5) * 2));

  const split = { prefill: 0, steps: 0 };
  /** One frame: a 2-position prefill, then 14 single steps. `capture`: replay the recorded graph; `readback`: read each step's logits. */
  async function frame(session: Session, s: Store, rows: Float32Array[], capture: boolean, readback: boolean): Promise<Float32Array> {
    const frameStart = performance.now();
    const { feeds, fetches } = kvFeeds(s);
    writeLengths(s, 2);
    const pre = new Float32Array(BATCH * 2 * WIDTH);
    for (let b = 0; b < BATCH; b++) {
      pre.set(rows[0]!, b * 2 * WIDTH);
      pre.set(rows[1]!, b * 2 * WIDTH + WIDTH);
    }
    const prefill = await session.run(
      { attention_mask: s.mask, inputs_embeds: new ort.Tensor('float32', pre, [BATCH, 2, WIDTH]), [SEQLENS_INPUT]: s.seqlens, [TOTAL_LENGTH_INPUT]: s.total, ...feeds },
      { ...fetches, logits: null },
      capture ? { extra: { gpu_graph_id: '-1' } } : undefined,
    );
    let last: Float32Array = new Float32Array(0);
    split.prefill = performance.now() - frameStart;
    const stepsStart = performance.now();
    if (readback) last = Float32Array.from((await prefill.logits!.getData()) as Float32Array);
    if (prefill.logits!.location === 'gpu-buffer') prefill.logits!.dispose();
    for (let j = 0; j < STEPS - 1; j++) {
      writeLengths(s, 3 + j);
      for (let b = 0; b < BATCH; b++) device.queue.writeBuffer(s.embeds.gpuBuffer as GPUBuffer, b * WIDTH * 4, rows[2 + j]!);
      await session.run(
        { attention_mask: s.mask, inputs_embeds: s.embeds, [SEQLENS_INPUT]: s.seqlens, [TOTAL_LENGTH_INPUT]: s.total, ...feeds },
        { ...fetches, logits: s.logits },
        capture ? { extra: { gpu_graph_id: '0' } } : undefined,
      );
      if (readback) last = await download(s.logits);
    }
    if (!readback) await device.queue.onSubmittedWorkDone();
    split.steps = performance.now() - stepsStart;
    return last;
  }

  const sPlain = makeStore();
  const sCap = makeStore();
  let maxDiff = 0;
  for (let t = 0; t < 4; t++) {
    const rows = inputsOf();
    const a = await frame(plain, sPlain, rows, false, true);
    const b = await frame(captured, sCap, rows, true, true);
    let d = 0;
    for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i]! - b[i]!));
    log(`parity frame ${t}: last-step logits max |diff| ${d.toExponential(2)} (n ${a.length}, finite ${a.every(Number.isFinite)})`);
    maxDiff = Math.max(maxDiff, d);
  }

  const modes: [string, Session, Store, boolean, boolean][] = [
    ['uncaptured, readback each step', plain, sPlain, false, true],
    ['uncaptured, no readback', plain, sPlain, false, false],
    ['captured, readback each step', captured, sCap, true, true],
    ['captured, no readback', captured, sCap, true, false],
  ];
  const summary: Record<string, number> = {};
  for (const [name, session, store, capture, readback] of modes) {
    const times: number[] = [];
    const prefills: number[] = [];
    const stepTimes: number[] = [];
    for (let i = 0; i < FRAMES + WARMUP; i++) {
      const rows = inputsOf();
      const t = performance.now();
      await frame(session, store, rows, capture, readback);
      if (i >= WARMUP) {
        times.push(performance.now() - t);
        prefills.push(split.prefill);
        stepTimes.push(split.steps);
      }
    }
    summary[name] = +median(times).toFixed(1);
    log(`${name}: frame (prefill + steps) median ${summary[name]} ms, best ${Math.min(...times).toFixed(1)} ms; prefill ${median(prefills).toFixed(1)} ms, ${STEPS - 1} steps ${median(stepTimes).toFixed(1)} ms (${(median(stepTimes) / (STEPS - 1)).toFixed(2)} per step)`);
  }
  state.results = { captureCreated: true, maxDiff, frameMedianMs: summary };
}

run()
  .catch((err: unknown) => {
    state.error = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
    log(`error: ${state.error}`);
  })
  .finally(() => {
    state.done = true;
  });
