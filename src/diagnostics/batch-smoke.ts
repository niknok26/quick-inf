// Development smoke for batched Qwen3-TTS generation: loads the model for batching, speaks N deck lines in one batch with
// a cloned voice (per-stream partial audio and outcomes are logged), then the first line alone for comparison.
//
//   /batch-smoke.html?model=qwen3-tts-0.6b-base&ref=ref13&n=4[&single=0]
// Results in `window.__bench` (`clips`: one base64 WAV per stream, plus `alone`).

import { getRuntimeClient } from '../runtime/client';
import { encodeWav } from '../ui/workspaces/speech/wav';

const params = new URLSearchParams(location.search);
const MODEL_ID = params.get('model') ?? 'qwen3-tts-0.6b-base';
const refName = params.get('ref') ?? 'ref13';
const N = Number(params.get('n') ?? 4);
const SAMPLE_RATE = 24000;
const LINES = [
  'Welcome to this walkthrough. Today we are going to deploy a serverless application on AWS, step by step.',
  'AWS Lambda lets you run code without provisioning or managing servers.',
  'First, we create the function, and we attach a role that lets it read from a bucket.',
  'Next, we add an API Gateway trigger so the function can be called over HTTPS.',
  'Remember to delete the resources when you finish, so that you do not get an unexpected bill.',
  'That is all it takes. Thanks for watching, and see you in the next video.',
  'Amazon S3 stores objects in buckets, and every object has a unique key.',
  'CloudWatch collects logs and metrics from your function automatically.',
];

const state: { done: boolean; error?: string; log: string[]; results: Record<string, unknown> } = { done: false, log: [], results: {} };
(window as unknown as { __bench: typeof state }).__bench = state;
const out = document.getElementById('out')!;
const log = (line: string) => {
  state.log.push(line);
  out.textContent += line + '\n';
};
async function base64(blob: Blob): Promise<string> {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
async function referenceAudio(url: string): Promise<Float32Array> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return (await new OfflineAudioContext(1, 1, SAMPLE_RATE).decodeAudioData(await response.arrayBuffer())).getChannelData(0).slice();
}

async function run(): Promise<void> {
  const base = `/__models/refs/local/${refName}`;
  const refText = (await fetch(`${base}.txt`).then((r) => r.text())).trim();
  // ?codes=1: the voice as reference codes (see clone-smoke.ts), no clip.
  let reference: { audio?: Float32Array; codes?: { codecBuild: string; frames: number; data: Uint8Array }; text: string };
  if (params.get('codes') === '1') {
    const meta = (await fetch(`${base}.codes.json`).then((r) => r.json())) as { codecBuild: string; frames: number };
    reference = { codes: { ...meta, data: new Uint8Array(await (await fetch(`${base}.codes.bin`)).arrayBuffer()) }, text: refText };
  } else {
    reference = { audio: await referenceAudio(`${base}.wav`), text: refText };
  }
  const client = getRuntimeClient();
  const t0 = performance.now();
  const loaded = await client.load(MODEL_ID, { batch: true });
  log(`loaded on the ${loaded.processor} in ${Math.round(performance.now() - t0)} ms (batched: ${loaded.batched})`);
  const settings = { voice: 'clone', language: 'english' };
  const texts = Array.from({ length: N }, (_, i) => LINES[i % LINES.length]!);
  const pieces: Float32Array[][] = texts.map(() => []);
  const firstAt: number[] = [];
  const start = performance.now();
  const handle = client.generateSpeechBatch(
    texts.map((text) => ({ text, settings, reference })),
    (index, p) => {
      if (!firstAt[index]) firstAt[index] = performance.now() - start;
      pieces[index]!.push(p.audio);
      log(`  stream ${index}: +${(p.audio.length / SAMPLE_RATE).toFixed(2)} s at ${Math.round(performance.now() - start)} ms`);
    },
  );
  const outcomes = await handle.result;
  const totalMs = performance.now() - start;
  const clips: Record<string, unknown>[] = [];
  let totalAudio = 0;
  for (const o of outcomes) {
    const seconds = o.result ? o.result.samples / o.result.sampleRate : 0;
    totalAudio += seconds;
    log(`stream ${o.index}: ${o.error ? `ERROR ${o.error.code}: ${o.error.message}` : `${seconds.toFixed(2)} s, first audio ${Math.round(firstAt[o.index] ?? 0)} ms`}`);
    clips.push({ index: o.index, text: texts[o.index], audioS: +seconds.toFixed(2), error: o.error?.message, wav: pieces[o.index]!.length ? await base64(encodeWav(pieces[o.index]!, SAMPLE_RATE)) : undefined });
  }
  log(`batch of ${N}: ${totalAudio.toFixed(1)} s of audio in ${Math.round(totalMs)} ms (${(totalMs / 1000 / totalAudio).toFixed(2)} s per audio second; stages ${JSON.stringify(Object.fromEntries(Object.entries(outcomes[0]?.result?.timings.stages ?? {}).map(([k, v]) => [k, Math.round(v)])))})`);
  state.results = { clips, batchMs: Math.round(totalMs), totalAudioS: +totalAudio.toFixed(2) };
}

run()
  .catch((err: unknown) => {
    state.error = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
    log(`error: ${state.error}`);
  })
  .finally(() => {
    state.done = true;
  });
