// The piece player's state machine: what to do when the piece that is sounding ends.

/**
 * `advance` when another piece is ready, `wait` while the last piece is still being made, `drained` once the queue is
 * finished (the saved clip takes over from there).
 */
export function nextPiece(index: number, count: number, generating: boolean): 'advance' | 'wait' | 'drained' {
  if (index + 1 < count) return 'advance';
  return generating ? 'wait' : 'drained';
}
