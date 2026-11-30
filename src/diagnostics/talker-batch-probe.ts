// Development check of the BATCHED Qwen3-TTS talker: B streams whose prompts have different lengths share one static
// KV store (each stream's prompt is prefilled alone, its cache copied into its slot), then decode together with one
// length per stream (GroupQueryAttention takes them as an input: staticAttentionInputs). Every stream's logits and
// hidden state must equal what the same stream gives alone, step by step; then the time per decode step.
//
//   /talker-batch-probe.html?batch=4[&steps=12][&lengths=40,55,70,90][&frames=20]
// Results in `window.__bench`.

import { getGpuAdapter, getGpuDevice } from '../device/gpu';
import { bytesSource, staticAttentionInputs, SEQLENS_INPUT, TOTAL_LENGTH_INPUT } from '../runtime/onnx/external-weights';
import { modelInput } from '../runtime/onnx/onnx-adapter';
import { loadOrt } from '../runtime/onnx/ort-env';

const params = new URLSearchParams(location.search);
const repo = params.get('model') ?? 'Qwen__Qwen3-TTS-12Hz-0.6B-Base';
const BATCH = Number(params.get('batch') ?? 4);
const STEPS = Number(params.get('steps') ?? 12);
const FRAMES = Number(params.get('frames') ?? 20);
const LAYERS = 28;
const KV_HEADS = 8;
const HEAD_DIM = 128;
const WIDTH = 1024;
const LOGITS = 3072;
const MAX_LENGTH = 192;
const STORAGE = 0x80;
const COPY_SRC = 0x4;
const COPY_DST = 0x8;
const lengths = (params.get('lengths') ?? '').split(',').filter(Boolean).map(Number);
const promptLengths = Array.from({ length: BATCH }, (_, b) => lengths[b] ?? 40 + b * 17);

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
let seed = 777;
const random = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;
const rows = (n: number) => Float32Array.from({ length: n * WIDTH }, () => (random() - 0.5) * 0.6);

async function run(): Promise<void> {
  const ort = await loadOrt();
  type Tensor = InstanceType<typeof ort.Tensor>;
  const device = await getGpuDevice();
  const adapter = await getGpuAdapter();
  if (adapter) ort.env.webgpu.adapter = adapter;
  const base = `/__models/${repo}/local/talker`;
  const [graphBytes, dataBytes] = await Promise.all([fetchBytes(`${base}/model.onnx`), fetchBytes(`${base}/model.onnx.data`)]);
  const input = modelInput(bytesSource(graphBytes), { 'model.onnx.data': bytesSource(dataBytes) });
  const read = (location: string, offset: number, length: number) => input.sources[location]?.read(offset, length) ?? null;
  const rewired = staticAttentionInputs(input.bytes, read);
  if (!rewired) throw new Error('staticAttentionInputs: not a static-cache graph');
  const session = await ort.InferenceSession.create(rewired.graph, {
    externalData: input.externalData,
    executionProviders: [{ name: 'webgpu', device, storageBufferCacheMode: 'lazyRelease', qiOptions: { maxNumPendingDispatches: '256' } }],
    preferredOutputLocation: 'gpu-buffer',
    graphOptimizationLevel: 'all',
    enableCpuMemArena: false,
  } as never);
  log(`talker session ready (${promptLengths.length} streams, prompt rows ${promptLengths.join(',')}, ${STEPS} decode steps)`);

  const buffer = (dataType: 'float32' | 'int64' | 'int32', dims: number[]) => {
    const bytes = dims.reduce((a, b) => a * b, 1) * (dataType === 'int64' ? 8 : 4);
    const gpuBuffer = device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage: STORAGE | COPY_SRC | COPY_DST });
    return ort.Tensor.fromGpuBuffer(gpuBuffer, { dataType, dims, dispose: () => gpuBuffer.destroy() });
  };
  const gpu = (t: Tensor) => t.gpuBuffer as GPUBuffer;
  const names = Array.from({ length: LAYERS }, (_, i) => [`${i}.key`, `${i}.value`]).flat();
  interface Store {
    b: number;
    kv: Tensor[];
    mask: Tensor;
    seqlens: Tensor;
    total: Tensor;
    embeds: Tensor;
    logits: Tensor;
    hidden: Tensor;
  }
  const makeStore = (b: number): Store => {
    const mask = buffer('int64', [b, MAX_LENGTH]);
    device.queue.writeBuffer(gpu(mask), 0, new BigInt64Array(b * MAX_LENGTH).fill(1n));
    return {
      b,
      kv: names.map(() => buffer('float32', [b, KV_HEADS, MAX_LENGTH, HEAD_DIM])),
      mask,
      seqlens: buffer('int32', [b]),
      total: buffer('int32', []),
      embeds: buffer('float32', [b, 1, WIDTH]),
      logits: buffer('float32', [b, 1, LOGITS]),
      hidden: buffer('float32', [b, 1, WIDTH]),
    };
  };
  const download = async (t: Tensor, count: number): Promise<Float32Array> => {
    const staging = device.createBuffer({ size: gpu(t).size, usage: 0x1 | COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(gpu(t), 0, staging, 0, gpu(t).size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(1);
    const data = new Float32Array(staging.getMappedRange().slice(0)).subarray(0, count);
    staging.destroy();
    return data;
  };
  const kvIo = (s: Store) => {
    const feeds: Record<string, Tensor> = {};
    const fetches: Record<string, Tensor | null> = {};
    names.forEach((n, i) => {
      feeds[`past_key_values.${n}`] = s.kv[i]!;
      fetches[`present.${n}`] = s.kv[i]!;
    });
    return { feeds, fetches };
  };
  const setLengths = (s: Store, totals: number[]) => {
    device.queue.writeBuffer(gpu(s.seqlens), 0, Int32Array.from(totals, (t) => t - 1));
    device.queue.writeBuffer(gpu(s.total), 0, Int32Array.of(Math.max(...totals)));
  };

  /** Prefill one prompt alone into `s` (a one-stream store); returns nothing (the cache is what matters). */
  async function prefill(s: Store, prompt: Float32Array, n: number): Promise<void> {
    const { feeds, fetches } = kvIo(s);
    setLengths(s, [n]);
    const res = await session.run(
      { attention_mask: s.mask, inputs_embeds: new ort.Tensor('float32', prompt, [1, n, WIDTH]), [SEQLENS_INPUT]: s.seqlens, [TOTAL_LENGTH_INPUT]: s.total, ...feeds },
      { ...fetches, logits: null, hidden_states: null },
    );
    res.logits!.dispose();
    res.hidden_states!.dispose();
  }
  /** One decode step for the store's streams (`totals` = each stream's length after this token); the outputs land in the store. */
  async function step(s: Store, inputRows: Float32Array, totals: number[]): Promise<void> {
    const { feeds, fetches } = kvIo(s);
    setLengths(s, totals);
    device.queue.writeBuffer(gpu(s.embeds), 0, inputRows);
    await session.run(
      { attention_mask: s.mask, inputs_embeds: s.embeds, [SEQLENS_INPUT]: s.seqlens, [TOTAL_LENGTH_INPUT]: s.total, ...feeds },
      { ...fetches, logits: s.logits, hidden_states: s.hidden },
    );
  }

  const prompts = promptLengths.map((n) => rows(n));
  const feed = promptLengths.map(() => Array.from({ length: STEPS }, () => rows(1)));

  // Alone: each stream through its own one-stream store; per-step logits and hidden states.
  const single = makeStore(1);
  const alone: { logits: Float32Array; hidden: Float32Array }[][] = [];
  for (let b = 0; b < BATCH; b++) {
    await prefill(single, prompts[b]!, promptLengths[b]!);
    const seq: { logits: Float32Array; hidden: Float32Array }[] = [];
    for (let j = 0; j < STEPS; j++) {
      await step(single, feed[b]![j]!, [promptLengths[b]! + j + 1]);
      seq.push({ logits: await download(single.logits, LOGITS), hidden: await download(single.hidden, WIDTH) });
    }
    alone.push(seq);
  }
  log(`one-stream references done`);

  // Together: prefill each prompt alone, copy its cache into the stream's slot, then decode all at once.
  const batch = makeStore(BATCH);
  const slotBytes = KV_HEADS * MAX_LENGTH * HEAD_DIM * 4;
  for (let b = 0; b < BATCH; b++) {
    await prefill(single, prompts[b]!, promptLengths[b]!);
    const encoder = device.createCommandEncoder();
    single.kv.forEach((t, i) => encoder.copyBufferToBuffer(gpu(t), 0, gpu(batch.kv[i]!), b * slotBytes, slotBytes));
    device.queue.submit([encoder.finish()]);
  }
  let maxLogits = 0;
  let maxHidden = 0;
  let worstStream = 0;
  for (let j = 0; j < STEPS; j++) {
    const inputRows = new Float32Array(BATCH * WIDTH);
    feed.forEach((f, b) => inputRows.set(f[j]!, b * WIDTH));
    await step(batch, inputRows, promptLengths.map((n) => n + j + 1));
    const logits = await download(batch.logits, BATCH * LOGITS);
    const hidden = await download(batch.hidden, BATCH * WIDTH);
    for (let b = 0; b < BATCH; b++) {
      let dl = 0;
      let dh = 0;
      for (let i = 0; i < LOGITS; i++) dl = Math.max(dl, Math.abs(logits[b * LOGITS + i]! - alone[b]![j]!.logits[i]!));
      for (let i = 0; i < WIDTH; i++) dh = Math.max(dh, Math.abs(hidden[b * WIDTH + i]! - alone[b]![j]!.hidden[i]!));
      if (dl > maxLogits) worstStream = b;
      maxLogits = Math.max(maxLogits, dl);
      maxHidden = Math.max(maxHidden, dh);
    }
    if (j === 0 || j === STEPS - 1) {
      const top = (v: Float32Array) => v.reduce((best, x, i) => (x > v[best]! ? i : best), 0);
      log(`step ${j}: argmax per stream (batch) ${Array.from({ length: BATCH }, (_, b) => top(logits.subarray(b * LOGITS, (b + 1) * LOGITS))).join(',')} (alone) ${alone.map((a) => top(a[j]!.logits)).join(',')}`);
    }
  }
  log(`${BATCH} streams, ${STEPS} steps: max |logits difference| ${maxLogits.toExponential(2)}, max |hidden difference| ${maxHidden.toExponential(2)} (worst stream ${worstStream})`);

  // Timing: one decode step for the batch against one stream, no readback, a fence at the end.
  const times: Record<string, number[]> = { one: [], batch: [] };
  const timeSteps = async (name: string, s: Store, totalsAt: (j: number) => number[], input: Float32Array) => {
    for (let r = 0; r < FRAMES + 3; r++) {
      const t = performance.now();
      for (let j = 0; j < 10; j++) await step(s, input, totalsAt(j));
      await device.queue.onSubmittedWorkDone();
      if (r >= 3) times[name]!.push((performance.now() - t) / 10);
    }
  };
  await timeSteps('one', single, (j) => [promptLengths[0]! + 20 + j], rows(1));
  await timeSteps('batch', batch, (j) => promptLengths.map((n) => n + 20 + j), rows(BATCH));
  const summary = { oneStepMs: +median(times.one!).toFixed(1), batchStepMs: +median(times.batch!).toFixed(1), batch: BATCH };
  state.results = { ...summary, maxLogits, maxHidden };
  log(`per decode step (median of ${FRAMES}): 1 stream ${summary.oneStepMs} ms; ${BATCH} streams ${summary.batchStepMs} ms (${(summary.batchStepMs / BATCH).toFixed(1)} per stream)`);
}

run()
  .catch((err: unknown) => {
    state.error = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
    log(`error: ${state.error}`);
  })
  .finally(() => {
    state.done = true;
  });
