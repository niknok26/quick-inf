// Development tool: turns a reference clip into reference CODES (what the protected voice would ship instead of the clip):
// the codec encoder's codes as little-endian int16, codebook-major [16][frames]. Also checks the on-device route to the
// speaker x-vector without the clip: the codes are decoded back to audio and the speaker model run on that, against the
// x-vector of the original clip (cosine similarity).
//
//   /ref-codes.html?ref=ref13[&model=Qwen__Qwen3-TTS-12Hz-0.6B-Base]
// Results in `window.__bench`: codesBase64, frames, cosine, decodedWav (base64), sha256 of the codes.

import { getGpuDevice } from '../device/gpu';
import { bytesSource } from '../runtime/onnx/external-weights';
import { createGraphSession } from '../runtime/onnx/onnx-adapter';
import { loadOrt } from '../runtime/onnx/ort-env';
import { encodeWav } from '../ui/workspaces/speech/wav';

const params = new URLSearchParams(location.search);
const repo = params.get('model') ?? 'Qwen__Qwen3-TTS-12Hz-0.6B-Base';
const refName = params.get('ref') ?? 'ref13';
const FRAME_SAMPLES = 1920;

const state: { done: boolean; error?: string; log: string[]; results: Record<string, unknown> } = { done: false, log: [], results: {} };
(window as unknown as { __bench: typeof state }).__bench = state;
const out = document.getElementById('out')!;
const log = (line: string) => {
  state.log.push(line);
  out.textContent += line + '\n';
};
const base64 = (bytes: Uint8Array) => {
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
};

async function run(): Promise<void> {
  const ort = await loadOrt();
  const device = await getGpuDevice();
  const model = (name: string) => fetch(`/__models/${repo}/local/${name}`).then(async (r) => new Uint8Array(await r.arrayBuffer()));
  const session = async (name: string) => createGraphSession(bytesSource(await model(name)), device, {}, []);
  const [encoder, decoder, speaker] = await Promise.all([session('tok_encoder_q4.onnx'), session('tok_decoder_q4c8.onnx'), session('speaker_q4.onnx')]);
  const rate = (s: Awaited<ReturnType<typeof createGraphSession>>) => {
    const meta = s.inputMetadata.find((m) => m.name === 'audio');
    const dims = meta && 'shape' in meta ? meta.shape : undefined;
    const n = dims && typeof dims[1] === 'number' ? dims[1] : 0;
    return n >= 8000 && n <= 96000 ? n : 24000;
  };
  const [encoderRate, speakerRate] = [rate(encoder), rate(speaker)];
  if (encoderRate !== 24000 || speakerRate !== 24000) throw new Error(`unexpected input rates ${encoderRate}/${speakerRate} (this tool assumes 24 kHz)`);
  const url = `/__models/refs/local/${refName}`;
  const clip = (await new OfflineAudioContext(1, 1, 24000).decodeAudioData(await (await fetch(`${url}.wav`)).arrayBuffer())).getChannelData(0).slice();
  const frames = Math.ceil(clip.length / FRAME_SAMPLES);
  const padded = new Float32Array(frames * FRAME_SAMPLES);
  padded.set(clip);
  const xvector = async (audio: Float32Array) => {
    const res = await speaker.run({ audio: new ort.Tensor('float32', audio, [1, audio.length]) });
    const v = ((res.xvector ?? Object.values(res)[0]!).data as Float32Array).slice();
    for (const t of Object.values(res)) t.dispose();
    return v;
  };
  const xOriginal = await xvector(clip);
  const enc = await encoder.run({ audio: new ort.Tensor('float32', padded, [1, padded.length]) });
  const codesT = enc.codes ?? Object.values(enc)[0]!;
  const raw = Array.from(codesT.data as BigInt64Array, Number); // [16][frames]
  codesT.dispose();
  const int16 = new Int16Array(raw.length);
  raw.forEach((c, i) => {
    if (c < 0 || c > 32767) throw new Error(`code ${c} does not fit int16`);
    int16[i] = c;
  });
  const bytes = new Uint8Array(int16.buffer);
  const dec = await decoder.run({ codes: new ort.Tensor('int64', BigInt64Array.from(raw, BigInt), [1, 16, frames]) });
  const decoded = (dec.audio!.data as Float32Array).slice();
  dec.audio!.dispose();
  const xDecoded = await xvector(decoded);
  const dot = (a: Float32Array, b: Float32Array) => a.reduce((s, v, i) => s + v * b[i]!, 0);
  const cosine = dot(xOriginal, xDecoded) / Math.sqrt(dot(xOriginal, xOriginal) * dot(xDecoded, xDecoded));
  const sha = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), (b) => b.toString(16).padStart(2, '0')).join('');
  log(`${refName}: ${clip.length / 24000} s, ${frames} frames, ${bytes.length} bytes of codes (${bytes.length === 32 * frames}), x-vector length ${xOriginal.length}`);
  log(`x-vector from the original clip vs from the codes decoded to audio: cosine ${cosine.toFixed(4)}`);
  log(`codes sha256 ${sha}`);
  state.results = { frames, cosine, sha256: sha, bytes: bytes.length, codesBase64: base64(bytes), decodedWav: base64(new Uint8Array(await encodeWav([decoded], 24000).arrayBuffer())) };
}

run()
  .catch((err: unknown) => {
    state.error = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
    log(`error: ${state.error}`);
  })
  .finally(() => {
    state.done = true;
  });
