import { describe, expect, it } from 'vitest';
import { RuntimeError } from '../contract';
import { parseReferenceCodes, type QwenReferenceCodes } from './qwen-reference-codes';

const BUILD = 'qwen3-tts-tokenizer-12hz:test';
const make = (frames: number, value: (g: number, t: number) => number, build = BUILD): QwenReferenceCodes => {
  const data = new Uint8Array(frames * 32);
  const view = new DataView(data.buffer);
  for (let g = 0; g < 16; g++) for (let t = 0; t < frames; t++) view.setInt16((g * frames + t) * 2, value(g, t), true);
  return { codecBuild: build, frames, data };
};

describe('parseReferenceCodes', () => {
  it('reads codebook-major little-endian int16 codes', () => {
    const codes = parseReferenceCodes(make(3, (g, t) => g * 100 + t), BUILD, 16);
    expect(codes).toHaveLength(16);
    expect(codes[2]).toEqual([200, 201, 202]);
    expect(codes[15]![2]).toBe(1502);
  });

  it('refuses codes from another codec build or a model without one', () => {
    expect(() => parseReferenceCodes(make(2, () => 1, 'other'), BUILD, 16)).toThrow(RuntimeError);
    expect(() => parseReferenceCodes(make(2, () => 1), undefined, 16)).toThrow(/another codec build/);
  });

  it('refuses anything but exactly 32 bytes per frame (no extra data can ride along)', () => {
    const ok = make(4, () => 7);
    const padded = { ...ok, data: new Uint8Array([...ok.data, ...new Uint8Array(4096)]) };
    expect(() => parseReferenceCodes(padded, BUILD, 16)).toThrow(/not 16 x 4/);
    expect(() => parseReferenceCodes({ ...ok, frames: 3 }, BUILD, 16)).toThrow(/not 16 x 3/);
    expect(() => parseReferenceCodes({ ...ok, frames: 0, data: new Uint8Array(0) }, BUILD, 16)).toThrow(RuntimeError);
  });

  it('refuses values outside the codec’s 2048 entries', () => {
    expect(() => parseReferenceCodes(make(2, (g) => (g === 5 ? 2048 : 1)), BUILD, 16)).toThrow(/2048/);
    expect(() => parseReferenceCodes(make(2, (g) => (g === 5 ? -1 : 1)), BUILD, 16)).toThrow(/2048/);
  });
});
