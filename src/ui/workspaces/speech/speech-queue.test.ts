import { describe, expect, it } from 'vitest';
import { nextPiece } from './speech-queue';

describe('nextPiece', () => {
  it('moves to the next piece while one is ready', () => {
    expect(nextPiece(0, 2, true)).toBe('advance');
    expect(nextPiece(0, 3, false)).toBe('advance');
  });

  it('waits when the last piece is still being made', () => {
    expect(nextPiece(1, 2, true)).toBe('wait');
    expect(nextPiece(2, 3, true)).toBe('wait');
  });

  it('is done once the queue ends and the clip is saved', () => {
    expect(nextPiece(1, 2, false)).toBe('drained');
    expect(nextPiece(0, 1, false)).toBe('drained');
  });
});
