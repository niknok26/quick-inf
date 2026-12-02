// Development harness for deck narration (src/narration): opens a small deck, narrates it in the first saved
// reference voice (made in a speech tab's Settings) or in a built-in voice, and shows each slide's state as it
// goes. Reload to see the cache make every slide ready at once. Buttons play a slide or make it again
// (Regenerate). `window.__narrator` is the Narrator (try `setCurrent(3)`); `window.__bench` has the log.
//
//   /deck-narration.html?model=qwen3-tts-0.6b-base[&current=0][&slides=<JSON [{"id","text"}]
//   /deck-narration.html?voice=af_heart      (Kokoro's own voice, no saved clip; model defaults to kokoro-82m)

import { getRuntimeClient } from '../runtime/client';
import { Narrator, type NarrationSlide } from '../narration/narrator';
import { listVoices, loadVoice } from '../store/voice-files';

const params = new URLSearchParams(location.search);
/** A built-in voice id (Kokoro's own voices, e.g. af_heart): no saved reference clip is used. */
const builtinVoice = params.get('voice');
const modelId = params.get('model') ?? (builtinVoice ? 'kokoro-82m' : 'qwen3-tts-0.6b-base');
const SLIDES: NarrationSlide[] = params.has('slides')
  ? (JSON.parse(params.get('slides')!) as NarrationSlide[])
  : [
      { id: 's1', text: 'Welcome to this walkthrough. Today we are going to deploy a serverless application on AWS, step by step.' },
      { id: 's2', text: 'AWS Lambda lets you run code without provisioning or managing servers, and you only pay for the compute time you use.' },
      { id: 's3', text: 'First, we create the function. Then we attach a role that lets it read from the bucket.' },
      { id: 's4', text: 'That is all it takes. Thanks for watching.' },
    ];

const state: { done: boolean; error?: string; log: string[]; results: Record<string, unknown> } = { done: false, log: [], results: {} };
const w = window as unknown as { __bench: typeof state; __narrator?: Narrator };
w.__bench = state;
const out = document.getElementById('out')!;
const t0 = performance.now();
const log = (line: string) => {
  const text = `${((performance.now() - t0) / 1000).toFixed(1)} s  ${line}`;
  state.log.push(text);
};

async function run(): Promise<void> {
  // A built-in voice (Kokoro's own, e.g. af_heart) needs no saved clip; otherwise the first saved reference voice.
  const voice = builtinVoice
    ? { id: builtinVoice }
    : await (async () => {
        const first = (await listVoices())[0];
        if (!first) throw new Error('No saved reference voice: add one in a speech tab\u2019s Settings first.');
        return loadVoice(first.id);
      })();
  log(`voice "${'name' in voice ? voice.name : voice.id}", ${SLIDES.length} slides, model ${modelId}`);
  const narrator = new Narrator({ client: getRuntimeClient(), modelId, voice });
  w.__narrator = narrator;
  const last = new Map<string, string>();
  const render = () => {
    const lines = SLIDES.map((s) => {
      const st = narrator.status(s.id);
      const text = st ? `${st.state}${st.piece ? ` (${st.piece.index}/${st.piece.of})` : ''}${st.seconds ? ` ${st.seconds.toFixed(1)} s` : ''}${st.error ? ` ${st.error}` : ''}` : '…';
      if (last.get(s.id) !== text) {
        last.set(s.id, text);
        log(`${s.id}: ${text}`);
      }
      return `${s.id}  ${text}`;
    });
    out.textContent = `${lines.join('\n')}\n\n${state.log.join('\n')}`;
  };
  narrator.subscribe(render);
  // Per slide: play it, or make it again (a new take; the old clip plays until the new one is ready).
  const controls = document.createElement('div');
  document.body.append(controls);
  for (const slide of SLIDES) {
    const row = document.createElement('p');
    for (const [label, act] of [
      [`Play ${slide.id}`, async () => void new Audio(URL.createObjectURL(await narrator.audio(slide.id))).play()],
      [`Regenerate ${slide.id}`, () => narrator.regenerate(slide.id)],
    ] as const) {
      const button = document.createElement('button');
      button.textContent = label;
      button.onclick = () => void act();
      row.append(button, ' ');
    }
    controls.append(row);
  }
  await narrator.start(SLIDES, Number(params.get('current') ?? 0));
  render();
  // When each slide became playable, from the moment narration started.
  const ready = new Map<string, number>();
  const noteReady = () => {
    for (const s of SLIDES) if (!ready.has(s.id) && narrator.status(s.id)?.state === 'cached') ready.set(s.id, performance.now() - t0);
  };
  narrator.subscribe(noteReady);
  noteReady();
  for (const s of SLIDES) await narrator.audio(s.id);
  // Playback that starts each slide as soon as it exists and moves on when the last one ends: the gap is how long
  // a slide had to wait for the one before it to finish.
  const gaps: Record<string, number> = {};
  let previousEnd = 0;
  for (const s of SLIDES) {
    const at = Math.max(previousEnd, ready.get(s.id) ?? previousEnd);
    gaps[s.id] = Math.round(at - previousEnd);
    previousEnd = at + (narrator.status(s.id)?.seconds ?? 0) * 1000;
  }
  state.results.gaps = gaps;
  log(`seam gaps ms: ${JSON.stringify(gaps)}`);
  state.results.statuses = Object.fromEntries(SLIDES.map((s) => [s.id, narrator.status(s.id)]));
  log('all slides ready');
  render();
  // Autoplay: start slide 1 as soon as it exists and move on when it ends, which is what the gaps above model.
  // The first play needs a user gesture on most browsers; the harness logs the refusal rather than hiding it.
  if (params.has('autoplay')) {
    // Browsers only allow sound after a gesture: a full-page button makes that explicit and testable.
    const gate = document.createElement('button');
    gate.textContent = 'Tap to play the deck';
    gate.style.cssText = 'position:fixed;inset:0;font:16px monospace;z-index:9';
    document.body.append(gate);
    await new Promise<void>((resolve) => {
      gate.onclick = () => {
        gate.remove();
        resolve();
      };
    });
    let ended = performance.now();
    const played: Record<string, number | string> = {};
    for (const [index, slide] of SLIDES.entries()) {
      const element = new Audio(URL.createObjectURL(await narrator.audio(slide.id)));
      const start = performance.now();
      try {
        await element.play();
      } catch (err) {
        played[slide.id] = `blocked: ${err instanceof Error ? err.message : String(err)}`;
        break;
      }
      if (index > 0) played[slide.id] = Math.round(start - ended);
      await new Promise<void>((resolve) => {
        element.onended = () => resolve();
        element.onerror = () => resolve();
      });
      ended = performance.now();
    }
    state.results.played = played;
    log(`autoplay gaps ms: ${JSON.stringify(played)}`);
    render();
  }
}

run()
  .catch((err: unknown) => {
    state.error = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
    log(`error: ${state.error}`);
    out.textContent = state.log.join('\n');
  })
  .finally(() => {
    state.done = true;
  });
