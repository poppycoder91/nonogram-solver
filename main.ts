// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Original work, written for this bounty. Strategy: exact line solving by
// forward/backward dynamic programming over each line's block states, run to
// a fixed point with incremental dirty-line tracking, then depth-first search
// that probes the unknown cells of the most constrained line (a value that
// contradicts proves the other value) and branches on a single cell of that
// line, trying the majority value of its placements first. Fully deterministic: the
// search budget is counted in work units, never read from a clock, so two
// executions write the same bytes.
//
// I/O contract (kit RULES): reads /input/<id>/puzzle.txt for every id in
// /input, writes /output/<id>/solution.txt with one line per row, '#' for a
// filled cell and '.' for an empty cell. Node 22, standard library only.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (line) => {
    const t = line.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Line solving by DP over block states
// ---------------------------------------------------------------------------
//
// A line of length n with clues c[0..k-1] and known cells v[0..n-1] (0 =
// unknown, 1 = filled, 2 = empty). A state is (b, r): b blocks have been
// placed so far (b is the index of the block currently open, or k when all
// are placed) and r is the run length inside the open block (0 = in a gap).
// Forward reachability fwd[p] = states reachable after placing cells
// 0..p-1; backward reachability bwd[p] = states from which cells p..n-1 can
// be completed. A cell can be filled (resp. empty) iff some transition at
// that cell from a forward-reachable state lands in a backward-reachable
// state. Cells with only one possible value are forced.
//
// `scratch` holds reusable fwd/bwd buffers sized for the largest line, so
// the solver does not allocate on every call.

function lineStride(clues) {
  let maxRun = 0;
  for (const c of clues) if (c > maxRun) maxRun = c;
  return maxRun + 1;
}

function solveLine(clues, cells, scratch) {
  const n = cells.length;
  const k = clues.length;
  const stride = lineStride(clues);
  const nStates = (k + 1) * stride;
  const fwd = scratch.fwd;
  const bwd = scratch.bwd;
  const total = (n + 1) * nStates;
  fwd.fill(0, 0, total);
  bwd.fill(0, 0, total);

  fwd[0] = 1; // start: block 0 open, run 0 (in a gap)
  for (let p = 0; p < n; p++) {
    const v = cells[p];
    const base = p * nStates;
    const next = (p + 1) * nStates;
    for (let s = 0; s < nStates; s++) {
      if (!fwd[base + s]) continue;
      const b = (s / stride) | 0;
      const r = s % stride;
      if (r === 0) {
        if (v !== FILLED) fwd[next + s] = 1;
        if (b < k && v !== EMPTY) fwd[next + b * stride + 1] = 1;
      } else {
        if (v !== EMPTY && r + 1 <= clues[b]) fwd[next + b * stride + (r + 1)] = 1;
        if (v !== FILLED && r === clues[b]) fwd[next + (b + 1) * stride] = 1;
      }
    }
  }

  // Accepting states after the last cell: all blocks placed and in a gap,
  // or the last block ending exactly at the end.
  const acceptBase = n * nStates;
  let anyAccept = 0;
  for (let s = 0; s < nStates; s++) {
    const ok = (s === k * stride) || (k > 0 && s === (k - 1) * stride + clues[k - 1]);
    bwd[acceptBase + s] = ok ? 1 : 0;
    if (ok && fwd[acceptBase + s]) anyAccept = 1;
  }
  if (!anyAccept) return { status: 'contradiction', forced: null };

  for (let p = n - 1; p >= 0; p--) {
    const v = cells[p];
    const base = p * nStates;
    const next = (p + 1) * nStates;
    for (let s = 0; s < nStates; s++) {
      const b = (s / stride) | 0;
      const r = s % stride;
      let ok = 0;
      if (r === 0) {
        if (v !== FILLED && bwd[next + s]) ok = 1;
        if (b < k && v !== EMPTY && bwd[next + b * stride + 1]) ok = 1;
      } else {
        if (v !== EMPTY && r + 1 <= clues[b] && bwd[next + b * stride + (r + 1)]) ok = 1;
        if (v !== FILLED && r === clues[b] && bwd[next + (b + 1) * stride]) ok = 1;
      }
      bwd[base + s] = ok;
    }
  }

  const forced = scratch.forced;
  forced.fill(0, 0, n);
  for (let p = 0; p < n; p++) {
    const v = cells[p];
    if (v !== UNKNOWN) continue;
    const base = p * nStates;
    const next = (p + 1) * nStates;
    let canFill = 0;
    let canEmpty = 0;
    for (let s = 0; s < nStates; s++) {
      if (!fwd[base + s]) continue;
      const b = (s / stride) | 0;
      const r = s % stride;
      if (r === 0) {
        if (bwd[next + s]) canEmpty = 1;
        if (b < k && bwd[next + b * stride + 1]) canFill = 1;
      } else {
        if (r + 1 <= clues[b] && bwd[next + b * stride + (r + 1)]) canFill = 1;
        if (r === clues[b] && bwd[next + (b + 1) * stride]) canEmpty = 1;
      }
      if (canFill && canEmpty) break;
    }
    if (canFill && !canEmpty) forced[p] = FILLED;
    else if (canEmpty && !canFill) forced[p] = EMPTY;
  }
  return { status: 'ok', forced };
}

// Count the placements of a line consistent with its known cells, saturating
// at `cap`. Same state machine, counting assignments instead of reachability.
function countLinePlacements(clues, cells, cap, scratch) {
  const n = cells.length;
  const k = clues.length;
  const stride = lineStride(clues);
  const nStates = (k + 1) * stride;
  let cur = scratch.cntA;
  let nxt = scratch.cntB;
  cur.fill(0, 0, nStates);
  nxt.fill(0, 0, nStates);
  cur[0] = 1;
  for (let p = 0; p < n; p++) {
    const v = cells[p];
    nxt.fill(0, 0, nStates);
    for (let s = 0; s < nStates; s++) {
      const c = cur[s];
      if (c === 0) continue;
      const b = (s / stride) | 0;
      const r = s % stride;
      if (r === 0) {
        if (v !== FILLED) nxt[s] = Math.min(cap, nxt[s] + c);
        if (b < k && v !== EMPTY) {
          const t = b * stride + 1;
          nxt[t] = Math.min(cap, nxt[t] + c);
        }
      } else {
        if (v !== EMPTY && r + 1 <= clues[b]) {
          const t = b * stride + (r + 1);
          nxt[t] = Math.min(cap, nxt[t] + c);
        }
        if (v !== FILLED && r === clues[b]) {
          const t = (b + 1) * stride;
          nxt[t] = Math.min(cap, nxt[t] + c);
        }
      }
    }
    const tmp = cur; cur = nxt; nxt = tmp;
  }
  let total = cur[k * stride];
  if (k > 0) total = Math.min(cap, total + cur[(k - 1) * stride + clues[k - 1]]);
  return total;
}

// ---------------------------------------------------------------------------
// Grid propagation (incremental: only dirty lines are solved)
// ---------------------------------------------------------------------------

// Propagate line solving to a fixed point. Mutates `grid` and the dirty
// flags (a line is solved once, then only again when a cell on it changes).
// Returns 'solved' | 'stuck' | 'contradiction'. `work` counts line solves.
function propagate(puzzle, grid, rowDirty, colDirty, scratch, work) {
  const { width, height, rows, cols } = puzzle;
  const lineCells = scratch.line;
  for (;;) {
    let changed = 0;
    for (let y = 0; y < height; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < width; x++) lineCells[x] = grid[y * width + x];
      work.units++;
      const res = solveLine(rows[y], lineCells.subarray(0, width), scratch);
      if (res.status === 'contradiction') return 'contradiction';
      const forced = res.forced;
      for (let x = 0; x < width; x++) {
        if (forced[x] !== 0 && grid[y * width + x] !== forced[x]) {
          grid[y * width + x] = forced[x];
          colDirty[x] = 1;
          changed = 1;
        }
      }
    }
    for (let x = 0; x < width; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < height; y++) lineCells[y] = grid[y * width + x];
      work.units++;
      const res = solveLine(cols[x], lineCells.subarray(0, height), scratch);
      if (res.status === 'contradiction') return 'contradiction';
      const forced = res.forced;
      for (let y = 0; y < height; y++) {
        if (forced[y] !== 0 && grid[y * width + x] !== forced[y]) {
          grid[y * width + x] = forced[y];
          rowDirty[y] = 1;
          changed = 1;
        }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return 'solved';
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

// Depth-first search with propagation. After propagation stalls, branch on
// a single cell of the most constrained line (fewest unknown cells),
// trying the value that line's placements and the perpendicular line's
// placements favour first. `budget` is a work-unit cap shared across one
// puzzle's search; it is counted in line solves, so the run time is
// bounded by work, not by the clock, and two executions agree.
function search(puzzle, grid, rowDirty, colDirty, scratch, budget, work) {
  for (;;) {
    const status = propagate(puzzle, grid, rowDirty, colDirty, scratch, work);
    if (status === 'solved') return grid;
    if (status === 'contradiction') return null;
    if (work.units >= budget) return null;

    const { width, height, rows, cols } = puzzle;
    const lc = scratch.line;

    // Most constrained line (fewest unknown cells), rows and columns.
    let bestRow = -1, bestRowUnk = Infinity;
    for (let y = 0; y < height; y++) {
      let unk = 0;
      for (let x = 0; x < width; x++) if (grid[y * width + x] === UNKNOWN) unk++;
      if (unk > 0 && unk < bestRowUnk) { bestRowUnk = unk; bestRow = y; }
    }
    let bestCol = -1, bestColUnk = Infinity;
    for (let x = 0; x < width; x++) {
      let unk = 0;
      for (let y = 0; y < height; y++) if (grid[y * width + x] === UNKNOWN) unk++;
      if (unk > 0 && unk < bestColUnk) { bestColUnk = unk; bestCol = x; }
    }
    if (bestRow < 0 && bestCol < 0) return null;
    const useRow = bestCol < 0 || (bestRow >= 0 && bestRowUnk <= bestColUnk);
    const len = useRow ? width : height;
    for (let i = 0; i < len; i++) {
      lc[i] = useRow ? grid[bestRow * width + i] : grid[i * width + bestCol];
    }

    // Branch on the first unknown cell of the line, trying the value its
    // placements favour first.
    for (let i = 0; i < len; i++) {
      lc[i] = useRow ? grid[bestRow * width + i] : grid[i * width + bestCol];
    }
    let cell = -1;
    for (let i = 0; i < len; i++) if (lc[i] === UNKNOWN) { cell = i; break; }
    if (cell < 0) return null;
    const clues = useRow ? rows[bestRow] : cols[bestCol];
    const cx = useRow ? cell : bestCol;
    const cy = useRow ? bestRow : cell;
    lc[cell] = FILLED;
    work.units++;
    const fillCount = countLinePlacements(clues, lc.subarray(0, len), 100001, scratch);
    lc[cell] = EMPTY;
    work.units++;
    const emptyCount = countLinePlacements(clues, lc.subarray(0, len), 100001, scratch);
    // Also ask the perpendicular line through the cell: the value both
    // lines favour is tried first. (Two more counting passes.)
    const perpClues = useRow ? cols[cx] : rows[cy];
    const perpLen = useRow ? height : width;
    const lc2 = scratch.line2;
    for (let i = 0; i < perpLen; i++) {
      lc2[i] = useRow ? grid[i * width + cx] : grid[cy * width + i];
    }
    const perpCell = useRow ? cy : cx;
    lc2[perpCell] = FILLED;
    work.units++;
    const pFill = countLinePlacements(perpClues, lc2.subarray(0, perpLen), 100001, scratch);
    lc2[perpCell] = EMPTY;
    work.units++;
    const pEmpty = countLinePlacements(perpClues, lc2.subarray(0, perpLen), 100001, scratch);
    const fillScore = fillCount / (fillCount + emptyCount) + pFill / (pFill + pEmpty);
    const firstVal = fillScore >= 1 ? FILLED : EMPTY;
    const secondVal = firstVal === FILLED ? EMPTY : FILLED;
    for (const value of [firstVal, secondVal]) {
      if (work.units >= budget) return null;
      const next = grid.slice();
      const nextRowDirty = rowDirty.slice();
      const nextColDirty = colDirty.slice();
      next[cy * width + cx] = value;
      nextRowDirty[cy] = 1;
      nextColDirty[cx] = 1;
      const solved = search(puzzle, next, nextRowDirty, nextColDirty, scratch, budget, work);
      if (solved !== null) return solved;
    }
    return null;
  }
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function solvePuzzle(puzzle, budget) {
  const { width, height, rows, cols } = puzzle;
  // Scratch buffers sized for the largest line of this puzzle.
  let maxStates = 0;
  let maxLen = 0;
  const allClues = rows.concat(cols);
  for (const clues of allClues) {
    const stride = lineStride(clues);
    const nStates = (clues.length + 1) * stride;
    if (nStates > maxStates) maxStates = nStates;
  }
  maxLen = Math.max(width, height);
  const scratch = {
    fwd: new Uint8Array((maxLen + 1) * maxStates),
    bwd: new Uint8Array((maxLen + 1) * maxStates),
    forced: new Int8Array(maxLen),
    line: new Int8Array(maxLen),
    line2: new Int8Array(maxLen),
    cntA: new Float64Array(maxStates),
    cntB: new Float64Array(maxStates),
  };
  const grid = new Int8Array(width * height); // all UNKNOWN
  const rowDirty = new Uint8Array(height).fill(1);
  const colDirty = new Uint8Array(width).fill(1);
  const work = { units: 0 };
  const solved = search(puzzle, grid, rowDirty, colDirty, scratch, budget, work);
  return { grid: solved !== null ? solved : grid };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    // Work budget per puzzle, in line solves. The small puzzles solve in
    // a few hundred units; the big loose ones cannot be finished by this
    // search at any affordable budget, so the cap keeps the whole set
    // well inside the shared 60 s wall (about 2 s per unsolved puzzle
    // locally; the grading sandbox is slower). It is counted in work,
    // never time, so two executions agree.
    const budget = 20000;
    const { grid } = solvePuzzle(puzzle, budget);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

main();
