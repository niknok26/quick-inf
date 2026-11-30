// The Qwen3-TTS talker for BATCHED generation: the builder's talker graph rewired for a static cache (every
// GroupQueryAttention takes its lengths from graph inputs: staticAttentionInputs) and run with ONE key/value store shared
// by past and present, with a slot per stream. A prompt is prefilled alone (one-stream scratch store) and its cache copied
// on the GPU into the stream's slot; then all streams decode together, each at its own length, so prompts of different
// sizes need no padding. Checked against one-stream runs in src/diagnostics/talker-batch-probe.ts.
// Float32 cache and activations (the 0.6B talker computes in float32).

import type { InferenceSession, Tensor } from 'onnxruntime-web/webgpu';
import { SEQLENS_INPUT, TOTAL_LENGTH_INPUT, staticAttentionInputs, type ByteSource } from '../onnx/external-weights';
import { modelInput } from '../onnx/onnx-adapter';
import { getOrt } from '../onnx/ort-env';

const BUFFER_STORAGE = 0x80;
const BUFFER_COPY_SRC = 0x4;
const BUFFER_COPY_DST = 0x8;
const BUFFER_MAP_READ = 0x1;

export interface StaticTalkerShape {
  layers: number;
  kvHeads: number;
  headDim: number;
  width: number;
  vocab: number;
}

export class StaticTalker {
  private store: Store | null = null;
  private scratch: Store | null = null;
  private lengths: number[] = [];
  private readonly staging: GPUBuffer[] = [];

  private constructor(
    private readonly session: InferenceSession,
    private readonly device: GPUDevice,
    private readonly shape: StaticTalkerShape,
  ) {}

  /** Builds the rewired session from the talker's graph and data files (they are only readable while the model loads). */
  static async create(device: GPUDevice, graph: ByteSource, data: Record<string, ByteSource>, shape: StaticTalkerShape): Promise<StaticTalker> {
    const ort = getOrt();
    const input = modelInput(graph, data);
    const read = (location: string, offset: number, length: number) => input.sources[location]?.read(offset, length) ?? null;
    const rewired = staticAttentionInputs(input.bytes, read);
    if (!rewired) throw new Error('The talker graph has no GroupQueryAttention to run on a static cache.');
    const session = await ort.InferenceSession.create(rewired.graph, {
      externalData: input.externalData,
      executionProviders: [{ name: 'webgpu', device, storageBufferCacheMode: 'lazyRelease' } as never],
      preferredOutputLocation: 'gpu-buffer',
      graphOptimizationLevel: 'all',
      enableCpuMemArena: false,
    });
    return new StaticTalker(session, device, shape);
  }

  /** Reserves `streams` slots of `maxLength` positions each (and a one-stream scratch store); the old stores go. */
  start(streams: number, maxLength: number): void {
    this.release();
    this.store = this.makeStore(streams, maxLength);
    this.scratch = this.makeStore(1, maxLength);
    this.lengths = Array<number>(streams).fill(0);
  }

  /** Positions a slot holds so far. */
  length(slot: number): number {
    return this.lengths[slot]!;
  }

  /**
   * Runs a stream's prompt rows alone and puts its cache into `slot`. Returns the last row's logits and hidden state.
   */
  async prefill(slot: number, rows: Float32Array[]): Promise<{ logits: Float32Array; hidden: Float32Array }> {
    const ort = getOrt();
    const { store, scratch } = this.requireStores();
    const { width, vocab } = this.shape;
    const n = rows.length;
    if (n === 0 || n > scratch.maxLength) throw new Error(`A prompt of ${n} rows does not fit the ${scratch.maxLength} positions of a slot.`);
    const embeds = new Float32Array(n * width);
    rows.forEach((r, i) => embeds.set(r, i * width));
    this.writeLengths(scratch, [n]);
    const res = await this.session.run(
      { attention_mask: scratch.mask, inputs_embeds: new ort.Tensor('float32', embeds, [1, n, width]), [SEQLENS_INPUT]: scratch.seqlens, [TOTAL_LENGTH_INPUT]: scratch.total, ...scratch.feeds },
      { ...scratch.fetches, logits: null, hidden_states: null },
    );
    // The output layer may compute only the last position (lastTokenLogits): take the last row of whatever came back.
    const logitsAll = (await res.logits!.getData()) as Float32Array;
    const hiddenAll = (await res.hidden_states!.getData()) as Float32Array;
    const logits = logitsAll.slice(logitsAll.length - vocab);
    const hidden = hiddenAll.slice(hiddenAll.length - width);
    res.logits!.dispose();
    res.hidden_states!.dispose();
    const encoder = this.device.createCommandEncoder();
    const slotBytes = store.slotBytes;
    scratch.kv.forEach((t, i) => encoder.copyBufferToBuffer(t.gpuBuffer as GPUBuffer, 0, store.kv[i]!.gpuBuffer as GPUBuffer, slot * slotBytes, slotBytes));
    this.device.queue.submit([encoder.finish()]);
    this.lengths[slot] = n;
    return { logits, hidden };
  }

  /**
   * One decode step. `rows[slot]` is the stream's next input row, or null for a slot that is done or unused (it is fed
   * zeros and does not advance). Returns every slot's logits [slots * vocab] and hidden state [slots * width].
   */
  async step(rows: (Float32Array | null)[]): Promise<{ logits: Float32Array; hidden: Float32Array }> {
    const { store } = this.requireStores();
    const { width, vocab } = this.shape;
    const streams = store.streams;
    const embeds = new Float32Array(streams * width);
    const totals = this.lengths.map((len, slot) => {
      const row = rows[slot];
      if (!row) return Math.max(len, 1);
      embeds.set(row, slot * width);
      if (len + 1 > store.maxLength) throw new Error('A stream is longer than its slot.');
      return len + 1;
    });
    this.writeLengths(store, totals);
    this.device.queue.writeBuffer(store.embeds.gpuBuffer as GPUBuffer, 0, embeds);
    await this.session.run(
      { attention_mask: store.mask, inputs_embeds: store.embeds, [SEQLENS_INPUT]: store.seqlens, [TOTAL_LENGTH_INPUT]: store.total, ...store.feeds },
      { ...store.fetches, logits: store.logits, hidden_states: store.hidden },
    );
    rows.forEach((row, slot) => {
      if (row) this.lengths[slot] = this.lengths[slot]! + 1;
    });
    return { logits: await this.download(store.logits, streams * vocab), hidden: await this.download(store.hidden, streams * width) };
  }

  release(): void {
    for (const store of [this.store, this.scratch]) {
      if (!store) continue;
      [...store.kv, store.mask, store.seqlens, store.total, store.embeds, store.logits, store.hidden].forEach((t) => t.dispose());
    }
    this.store = null;
    this.scratch = null;
    for (const b of this.staging.splice(0)) b.destroy();
  }

  async dispose(): Promise<void> {
    this.release();
    await this.session.release();
  }

  private requireStores(): { store: Store; scratch: Store } {
    if (!this.store || !this.scratch) throw new Error('The talker has no slots: call start() first.');
    return { store: this.store, scratch: this.scratch };
  }

  private makeStore(streams: number, maxLength: number): Store {
    const ort = getOrt();
    const { layers, kvHeads, headDim, width, vocab } = this.shape;
    const buffer = (dataType: 'float32' | 'int64' | 'int32', dims: number[]) => {
      const bytes = dims.reduce((a, b) => a * b, 1) * (dataType === 'int64' ? 8 : 4);
      const gpuBuffer = this.device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage: BUFFER_STORAGE | BUFFER_COPY_SRC | BUFFER_COPY_DST });
      return ort.Tensor.fromGpuBuffer(gpuBuffer, { dataType, dims, dispose: () => gpuBuffer.destroy() });
    };
    const names = Array.from({ length: layers }, (_, i) => [`${i}.key`, `${i}.value`]).flat();
    const kv = names.map(() => buffer('float32', [streams, kvHeads, maxLength, headDim]));
    const mask = buffer('int64', [streams, maxLength]);
    // All ones: attention reads its lengths from their own inputs here (see staticAttentionInputs).
    this.device.queue.writeBuffer(mask.gpuBuffer as GPUBuffer, 0, new BigInt64Array(streams * maxLength).fill(1n));
    const feeds: Record<string, Tensor> = {};
    const fetches: Record<string, Tensor> = {};
    names.forEach((n, i) => {
      feeds[`past_key_values.${n}`] = kv[i]!;
      fetches[`present.${n}`] = kv[i]!;
    });
    return {
      streams,
      maxLength,
      slotBytes: kvHeads * maxLength * headDim * 4,
      kv,
      feeds,
      fetches,
      mask,
      seqlens: buffer('int32', [streams]),
      total: buffer('int32', []),
      embeds: buffer('float32', [streams, 1, width]),
      logits: buffer('float32', [streams, 1, vocab]),
      hidden: buffer('float32', [streams, 1, width]),
    };
  }

  /** Each stream's length minus one, and the longest total (GroupQueryAttention's inputs; the new rows' positions follow from them). */
  private writeLengths(store: Store, totals: number[]): void {
    this.device.queue.writeBuffer(store.seqlens.gpuBuffer as GPUBuffer, 0, Int32Array.from(totals, (t) => t - 1));
    this.device.queue.writeBuffer(store.total.gpuBuffer as GPUBuffer, 0, Int32Array.of(Math.max(...totals)));
  }

  /** Reads a static GPU tensor (it has no downloader of its own) through a staging buffer. */
  private async download(tensor: Tensor, count: number): Promise<Float32Array> {
    const source = tensor.gpuBuffer as GPUBuffer;
    let staging = this.staging.find((b) => b.size === source.size);
    if (!staging) {
      staging = this.device.createBuffer({ size: source.size, usage: BUFFER_MAP_READ | BUFFER_COPY_DST });
      this.staging.push(staging);
    }
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, staging, 0, source.size);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(BUFFER_MAP_READ);
    const data = new Float32Array(staging.getMappedRange().slice(0)).subarray(0, count);
    staging.unmap();
    return data;
  }
}

interface Store {
  streams: number;
  maxLength: number;
  slotBytes: number;
  kv: Tensor[];
  feeds: Record<string, Tensor>;
  fetches: Record<string, Tensor>;
  mask: Tensor;
  seqlens: Tensor;
  total: Tensor;
  embeds: Tensor;
  logits: Tensor;
  hidden: Tensor;
}
