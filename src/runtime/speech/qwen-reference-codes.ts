// Reference codes: a cloned voice as the codec codes of its reference clip instead of the clip (what the protected voice
// would ship). File form: little-endian int16, codebook-major [16][frames], exactly 32 bytes per frame and nothing else
// (no x-vector or other data can ride along: a file of any other size is refused); a transcript beside it.

import { RuntimeError } from '../contract';

/** A reference clip's codec codes. */
export interface QwenReferenceCodes {
  /** The codec build that made them (the catalogue's `codecBuild`); codes from another build are refused. */
  codecBuild: string;
  frames: number;
  /** Little-endian int16, codebook-major [16][frames]: exactly 32 bytes per frame and nothing else. */
  data: Uint8Array;
}

/** Codebook entries (the codec's vocabulary per codebook). */
const CODEBOOK_SIZE = 2048;

/** The codes of a reference voice from their file form; refuses another codec build or anything but exactly `groups` x frames int16 codes. */
export function parseReferenceCodes(codes: QwenReferenceCodes, codecBuild: string | undefined, groups: number): number[][] {
  if (!codecBuild || codes.codecBuild !== codecBuild) {
    throw new RuntimeError('generation-failed', `These reference codes were made with another codec build (${codes.codecBuild}); this model's is ${codecBuild ?? 'not set'}.`);
  }
  if (!Number.isInteger(codes.frames) || codes.frames < 1 || codes.data.byteLength !== codes.frames * groups * 2) {
    throw new RuntimeError('generation-failed', `The reference codes are not ${groups} x ${codes.frames} int16 values (${codes.data.byteLength} bytes).`);
  }
  const view = new DataView(codes.data.buffer, codes.data.byteOffset, codes.data.byteLength);
  const out = Array.from({ length: groups }, (_, g) => Array.from({ length: codes.frames }, (_, t) => view.getInt16((g * codes.frames + t) * 2, true)));
  if (out.some((g) => g.some((c) => c < 0 || c >= CODEBOOK_SIZE))) throw new RuntimeError('generation-failed', 'The reference codes hold a value outside the codec\u2019s 2048 entries.');
  return out;
}
