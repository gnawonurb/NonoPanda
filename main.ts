// NonoPanda v4 — an original nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Written from scratch for this entry (architecture: exact line solving, probing,
// backtracking, belief propagation + decimation, plus a cell-flip simulated-
// annealing stage for the puzzles the exact stages leave unsolved). No code
// copied from the kit baseline or any public solver.
//
// Method:
//  1. Exact line solver: for one row/column, forward/backward dynamic programming
//     over block placements, consistent with the cells already known; every cell
//     that all consistent placements agree on is fixed. Lines are iterated to a
//     fixed point with dirty-line tracking. Line results are cached by
//     (clue + known-cell pattern).
//  2. Probing (root only): try each unknown cell both ways with full propagation;
//     a side that contradicts rules the other value in, and cells both sides
//     agree on are fixed.
//  3. Depth-first search branching on whole-line placements, run on an explicit
//     heap stack (no recursion, no depth cap — v1's depth-80 cap stopped deep
//     searches). At each node the line with the fewest consistent placements is
//     branched on; placements are tried lazily, one at a time, each with full
//     propagation, and the search descends into the first placement that stalls
//     instead of enumerating all placements first. Before branching, every node
//     runs a bounded probe of its branch line's cells (a side that contradicts
//     rules the other value in), so lookahead happens at every node, not just
//     the root. v1's block-start fallback is gone: whole-line branching subsumes
//     it and the block path was too weak to ever reach a solution.
//  4. (v4) Belief propagation + decimation, only for puzzles stages 1-3 leave
//     unsolved. A proper loopy-BP (cavity messages in log-odds space, exact
//     per-cell marginals from a weighted forward-backward DP over each line)
//     estimates every unknown cell's fill probability; cells are then fixed in
//     batches in decreasing certainty order, with exact propagation after each
//     batch and backtracking over batch sizes when a batch contradicts. A
//     cell-branching DFS finisher closes the last few dozen unknowns BP leaves
//     behind. (The naive iterative-marginals BP tried first is a measured dead
//     end: it double-counts each cell's own belief and over-sharpens — its
//     full assignment violates 75-127 of ~130 lines, while cavity BP's violates
//     only 4-41 with energy 16-138. On the practice set BP + finisher solves
//     i005, i007, i009 and i010, which DFS and SA could not.)
//  5. (v3) Cell-flip simulated annealing, only for puzzles stages 1-4 leave
//     unsolved: state = the full grid, energy = row + column run-alignment
//     violations, move = flip one cell in a violated line, geometric cooling,
//     fixed-seed PRNG, fixed iteration budget. Falls back to the stage-1
//     partial grid when it does not reach energy 0.
//  6. Budgets are counted in work units (line solves), BP sweeps and iterations,
//     never wall-clock time, so two runs produce byte-identical output. A puzzle
//     that exhausts its budget is answered with the partial (line-solved)
//     grid, always well-formed.
//
// Input:  /input/<id>/puzzle.txt — "W H", then H row-clue lines, then W column
//         clue lines; a blank clue line means no blocks (all empty).
// Output: /output/<id>/solution.txt — one line per row, exactly W chars of '#'/'.'.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Scratch buffers for the line DP (single-threaded, never re-entrant).
const SCRATCH_L = 256;
const _emptyPref = new Int32Array(SCRATCH_L + 1);
const _filledPref = new Int32Array(SCRATCH_L + 1);
const _fwd = new Uint8Array((SCRATCH_L + 1) * (SCRATCH_L + 1));
const _bwd = new Uint8Array((SCRATCH_L + 1) * (SCRATCH_L + 2));
const _cnt = new Float64Array((SCRATCH_L + 1) * (SCRATCH_L + 1));
const _fillMark = new Int32Array(SCRATCH_L + 1);

// ---------------------------------------------------------------------------
// Exact line solver
// ---------------------------------------------------------------------------

// Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY per cell, `clue` the
// block lengths. Writes into `out` the value every consistent placement agrees
// on (UNKNOWN where placements disagree). Returns false when no placement fits.
export function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  // Prefix counts of EMPTY / FILLED cells, for O(1) range checks.
  const emptyPref = _emptyPref;
  const filledPref = _filledPref;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  // (noEmpty(a,b) is emptyPref[b]-emptyPref[a]===0, noFilled(a,b) is
  // filledPref[b]-filledPref[a]===0; inlined everywhere below — the closures
  // were the hot-path cost, called once per DP cell.)

  // fwd[j][i]: blocks 0..j-1 fit inside cells [0, i).
  const W1 = L + 1;
  const fwd = _fwd;
  for (let i = 0; i <= L; i++) fwd[i] = filledPref[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // no block fits in zero cells
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1] === 1) ok = 1;
      else {
        const s = i - len;
        if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
          if (j === 1) {
            if (fwd[s] === 1) ok = 1;
          } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) {
            ok = 1;
          }
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
  const W2 = L + 2;
  const bwd = _bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledPref[L] - filledPref[i] === 0 ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0; // blocks left, no cells left
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      else {
        const e = i + len;
        if (e <= L && emptyPref[e] - emptyPref[i] === 0) {
          if (j === k - 1) {
            if (bwd[k * W2 + e] === 1) ok = 1;
          } else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) {
            ok = 1;
          }
        }
      }
      bwd[base + i] = ok;
    }
  }

  // For each cell, whether some consistent placement fills it (via a difference
  // array over the valid starts of each block) and whether some placement
  // leaves it empty (via the forward/backward tables).
  const fillMark = _fillMark;
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
      const e = s + len;
      const left =
        j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let covering = 0;
  for (let c = 0; c < L; c++) {
    covering += fillMark[c];
    if (line[c] === FILLED) {
      out[c] = FILLED;
      continue;
    }
    let canEmpty = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty = 1;
        break;
      }
    }
    const canFill = line[c] !== EMPTY && covering > 0;
    if (!canEmpty && !canFill) return false;
    out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// Count consistent placements of a line, capped at `cap` (returns min(count, cap)).
export function countPlacements(line: Int8Array, clue: number[], cap: number): number {
  const L = line.length;
  const k = clue.length;
  const emptyPref = _emptyPref;
  const filledPref = _filledPref;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const W1 = L + 1;
  const cnt = _cnt;
  for (let i = 0; i <= L; i++) cnt[i] = filledPref[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) cnt[j * W1] = 0; // no block fits in zero cells
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += cnt[base + i - 1];
      const s = i - len;
      if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
      }
      cnt[base + i] = v > cap ? cap : v;
    }
  }
  return cnt[k * W1 + L];
}

// ---------------------------------------------------------------------------
// Puzzle state
// ---------------------------------------------------------------------------

export interface Puzzle {
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
}

interface Ctx {
  work: number; // line solves spent on this puzzle
  limit: number; // work budget currently in force
  cache: Map<string, Int8Array | null>; // line result cache: null = contradiction
  nodes: number; // search nodes visited
  maxDepth: number;
}

function budgetFor(W: number, H: number): number {
  const cells = W * H;
  if (cells <= 700) return 400_000;
  if (cells <= 1600) return 900_000;
  // The big puzzles do not solve within any budget that fits the wall limit;
  // cap their work so the whole set stays well inside it (they answer partial).
  // v3: cut from 250k — the DFS burns the budget in a few nodes with no
  // progress, and the freed time funds the stage-2 SA.
  return 120_000;
}

const CACHE_MAX = 400_000;

function solveLineCached(
  line: Int8Array,
  clue: number[],
  out: Int8Array,
  ctx: Ctx,
): boolean {
  // Build the cache key: clue + known-cell pattern.
  let key = '';
  for (let i = 0; i < clue.length; i++) key += clue[i] + ',';
  key += '|';
  for (let i = 0; i < line.length; i++) key += String.fromCharCode(48 + line[i]);
  const hit = ctx.cache.get(key);
  if (hit !== undefined) {
    if (hit === null) return false;
    out.set(hit);
    return true;
  }
  const ok = solveLine(line, clue, out);
  if (ctx.cache.size < CACHE_MAX) ctx.cache.set(key, ok ? out.slice() : null);
  return ok;
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'over';

// Line solving to a fixed point on `grid` (changed in place), solving only the
// lines flagged dirty. Returns 'over' when the work budget is exceeded.
function propagate(
  puz: Puzzle,
  grid: Int8Array,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
  ctx: Ctx,
): Status {
  const { W, H, rowClues, colClues } = puz;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let changed = true;
  while (changed) {
    changed = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++ctx.work > ctx.limit) return 'over';
      if (!solveLineCached(rowBuf, rowClues[y], rowOut, ctx)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== UNKNOWN && rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++ctx.work > ctx.limit) return 'over';
      if (!solveLineCached(colBuf, colClues[x], colOut, ctx)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== UNKNOWN && colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          changed = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(puz, grid) ? 'solved' : 'contradiction';
}

function lineMatches(line: Int8Array, clue: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

export function verifyGrid(puz: Puzzle, grid: Int8Array): boolean {
  const { W, H, rowClues, colClues } = puz;
  const buf = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
    if (!lineMatches(buf.subarray(0, W), rowClues[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    if (!lineMatches(buf.subarray(0, H), colClues[x])) return false;
  }
  return true;
}

function allDirty(puz: Puzzle): [Uint8Array, Uint8Array] {
  return [new Uint8Array(puz.H).fill(1), new Uint8Array(puz.W).fill(1)];
}

// Trial propagation on a copy of `grid` with one cell set, dirtying only that
// cell's row and column. Returns the trial grid and its status.
function trialCell(
  puz: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  ctx: Ctx,
): { grid: Int8Array; status: Status } {
  const g = grid.slice();
  g[cell] = value;
  const rowDirty = new Uint8Array(puz.H);
  const colDirty = new Uint8Array(puz.W);
  rowDirty[(cell / puz.W) | 0] = 1;
  colDirty[cell % puz.W] = 1;
  const status = propagate(puz, g, rowDirty, colDirty, ctx);
  return { grid: g, status };
}

// Probing on `grid` (changed in place): after propagation stalls, try every
// unknown cell both ways; a contradicting side rules the other value in, and
// cells both sides agree on are fixed. Stops when a full pass moves nothing or
// the probing work limit is reached. Returns the final status.
function probe(puz: Puzzle, grid: Int8Array, ctx: Ctx, probeLimit: number): Status {
  const savedLimit = ctx.limit;
  ctx.limit = probeLimit;
  try {
    for (;;) {
      const [dr, dc] = allDirty(puz);
      const s = propagate(puz, grid, dr, dc, ctx);
      if (s !== 'stuck') return s;
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = trialCell(puz, grid, cell, FILLED, ctx);
        if (a.status === 'over') return 'stuck';
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = trialCell(puz, grid, cell, EMPTY, ctx);
        if (b.status === 'over') return 'stuck';
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          moved = true;
          break;
        }
        if (b.status === 'contradiction') {
          grid.set(a.grid);
          moved = true;
          break;
        }
        // Both stalled: fix every cell the two trials agree on.
        let agreed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            agreed = true;
          }
        }
        if (agreed) {
          moved = true;
          break;
        }
      }
      if (!moved) return 'stuck';
    }
  } finally {
    ctx.limit = savedLimit;
  }
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

// Placement counts are capped here: the DP counts exactly up to the cap, so
// the branch choice can tell a 1,740-placement line from a 346,104 one.
const COUNT_CAP = 1e12;

// Trials a node probe may spend (each trial is one cell tried one way, i.e.
// one propagation). Probing is the lookahead that runs at every search node;
// the cap keeps it from eating the node's whole budget.
const NODE_PROBE_TRIALS = 16;

interface Branch {
  isRow: boolean;
  index: number;
  line: Int8Array;
  clue: number[];
  count: number;
}

// Pick the branch line: the row/column with the fewest consistent placements
// among the lines with the fewest unknown cells (candidates are scanned in
// fewest-unknown order, so ties keep rows-before-columns, lowest index).
// Returns null when no line has an unknown cell. Each placement count costs
// one work unit, so the budget bounds the real cost.
function chooseBranch(puz: Puzzle, grid: Int8Array, ctx: Ctx): Branch | null {
  const { W, H, rowClues, colClues } = puz;
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const cands: {
    isRow: boolean;
    index: number;
    line: Int8Array;
    clue: number[];
    unk: number;
  }[] = [];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    let unk = 0;
    for (let x = 0; x < W; x++) if (rowBuf[x] === UNKNOWN) unk++;
    if (unk > 0) cands.push({ isRow: true, index: y, line: rowBuf.slice(), clue: rowClues[y], unk });
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    let unk = 0;
    for (let y = 0; y < H; y++) if (colBuf[y] === UNKNOWN) unk++;
    if (unk > 0) cands.push({ isRow: false, index: x, line: colBuf.slice(), clue: colClues[x], unk });
  }
  // Fewest unknowns first; the sort is stable, so ties keep row-then-index
  // order. Every line is counted (not just the top few by unknowns): on the
  // big puzzles all lines tie on unknowns, and the globally-fewest-placement
  // line is often not among the first few — v2's first cut capped this at 8
  // and branched on a line whose placements mostly contradict, burning the
  // whole budget at depth 0 without ever descending.
  cands.sort((a, b) => a.unk - b.unk);
  let best: Branch | null = null;
  for (const c of cands) {
    if (++ctx.work > ctx.limit) return best;
    const count = countPlacements(c.line, c.clue, COUNT_CAP);
    if (best === null || count < best.count) {
      best = { isRow: c.isRow, index: c.index, line: c.line, clue: c.clue, count };
    }
  }
  return best;
}

// Apply a placement's marks to the branch line of a grid copy; returns the
// dirty lines (the branch line plus every perpendicular line whose cell changed).
function applyPlacement(
  puz: Puzzle,
  g: Int8Array,
  branch: Branch,
  marks: Int8Array,
): [Uint8Array, Uint8Array] {
  const rowDirty = new Uint8Array(puz.H);
  const colDirty = new Uint8Array(puz.W);
  if (branch.isRow) {
    const y = branch.index;
    rowDirty[y] = 1;
    for (let x = 0; x < puz.W; x++) {
      const v = marks[x] === FILLED ? FILLED : EMPTY;
      if (g[y * puz.W + x] !== v) {
        g[y * puz.W + x] = v;
        colDirty[x] = 1;
      }
    }
  } else {
    const x = branch.index;
    colDirty[x] = 1;
    for (let y = 0; y < puz.H; y++) {
      const v = marks[y] === FILLED ? FILLED : EMPTY;
      if (g[y * puz.W + x] !== v) {
        g[y * puz.W + x] = v;
        rowDirty[y] = 1;
      }
    }
  }
  return [rowDirty, colDirty];
}

// Lazily enumerate every consistent placement of a line (each as a
// FILLED-marks array; cells without a mark are empty in that placement), in
// lexicographic (leftmost-first) order. Lazy: the search takes one placement
// at a time and never pays to enumerate placements it will not try.
function* genPlacements(line: Int8Array, clue: number[]): Generator<Int8Array> {
  const L = line.length;
  const k = clue.length;
  const marks = new Int8Array(L);
  // suffix[j]: cells needed for blocks j..k-1 including the separators between them.
  const suffix = new Int32Array(k + 1);
  suffix[k] = 0;
  for (let j = k - 1; j >= 0; j--) {
    suffix[j] = clue[j] + (j === k - 1 ? 0 : 1 + suffix[j + 1]);
  }
  function* rec(j: number, start: number): Generator<Int8Array> {
    if (j > 0 && line[start - 1] === FILLED) return;
    if (j === k) {
      for (let t = start; t < L; t++) if (line[t] === FILLED) return;
      yield marks.slice();
      return;
    }
    const len = clue[j];
    const lastStart = L - suffix[j];
    for (let s = start; s <= lastStart; s++) {
      let ok = true;
      for (let t = start; t < s; t++) {
        if (line[t] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break; // a filled cell in [start, s) blocks every later s too
      for (let t = s; t < s + len; t++) {
        if (line[t] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      for (let t = s; t < s + len; t++) marks[t] = FILLED;
      yield* rec(j + 1, s + len + 1);
      for (let t = s; t < s + len; t++) marks[t] = UNKNOWN;
    }
  }
  yield* rec(0, 0);
}

// Bounded probe of one search node: try the branch line's unknown cells both
// ways (in line order, at most NODE_PROBE_TRIALS trials). A side that
// contradicts rules the other value in; cells both sides agree on are fixed.
// Returns 'solved' (grid holds the solution), 'contradiction', 'progress'
// (cells were fixed — the caller re-propagates and re-branches), or 'stuck'
// (no trial moved anything). Trials spend ctx.work, so the global budget
// bounds the total probing cost.
function probeNode(
  puz: Puzzle,
  grid: Int8Array,
  branch: Branch,
  ctx: Ctx,
): Status {
  let trials = 0;
  const cells: number[] = [];
  if (branch.isRow) {
    for (let x = 0; x < puz.W; x++) {
      if (grid[branch.index * puz.W + x] === UNKNOWN) cells.push(branch.index * puz.W + x);
    }
  } else {
    for (let y = 0; y < puz.H; y++) {
      if (grid[y * puz.W + branch.index] === UNKNOWN) cells.push(y * puz.W + branch.index);
    }
  }
  for (const cell of cells) {
    if (trials >= NODE_PROBE_TRIALS) return 'stuck';
    if (grid[cell] !== UNKNOWN) continue;
    trials++;
    const a = trialCell(puz, grid, cell, FILLED, ctx);
    if (a.status === 'over') return 'stuck';
    if (a.status === 'solved') {
      grid.set(a.grid);
      return 'solved';
    }
    trials++;
    const b = trialCell(puz, grid, cell, EMPTY, ctx);
    if (b.status === 'over') return 'stuck';
    if (b.status === 'solved' && a.status === 'contradiction') {
      grid.set(b.grid);
      return 'solved';
    }
    if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
    if (a.status === 'contradiction') {
      grid.set(b.grid);
      return 'progress';
    }
    if (b.status === 'contradiction') {
      grid.set(a.grid);
      return 'progress';
    }
    // Both stalled: fix every branch-line cell the two trials agree on.
    let agreed = false;
    for (const c of cells) {
      if (grid[c] === UNKNOWN && a.grid[c] !== UNKNOWN && a.grid[c] === b.grid[c]) {
        grid[c] = a.grid[c];
        agreed = true;
      }
    }
    if (agreed) return 'progress';
  }
  return 'stuck';
}

interface Frame {
  grid: Int8Array; // settled grid at this node (the parent's grid, unmodified)
  branch: Branch; // branch line chosen at this node
  gen: Generator<Int8Array>; // lazy placement iterator for the branch line
  depth: number;
}

// Depth-first search on an explicit heap stack — no recursion, so no depth
// cap and no call-stack overflow no matter how deep the search runs. `grid`
// is settled (at a fixed point) on entry, unsolved, with no contradiction;
// it holds the solution on success. Returns true on success.
function search(puz: Puzzle, grid: Int8Array, ctx: Ctx): boolean {
  const rootBranch = chooseBranch(puz, grid, ctx);
  if (rootBranch === null) return verifyGrid(puz, grid);
  const stack: Frame[] = [
    { grid, branch: rootBranch, gen: genPlacements(rootBranch.line, rootBranch.clue), depth: 0 },
  ];
  ctx.nodes = 1;
  let maxDepth = 0;
  while (stack.length > 0) {
    if (ctx.work > ctx.limit) return false;
    const fr = stack[stack.length - 1];
    const nxt = fr.gen.next();
    if (nxt.done) {
      stack.pop();
      continue;
    }
    // Try this placement with full propagation.
    const g = fr.grid.slice();
    const [rd, cd] = applyPlacement(puz, g, fr.branch, nxt.value);
    let st = propagate(puz, g, rd, cd, ctx);
    if (st === 'contradiction' || st === 'over') continue;
    if (st === 'solved') {
      if (verifyGrid(puz, g)) {
        grid.set(g);
        return true;
      }
      continue;
    }
    // Stalled: probe this node, then descend.
    let br = chooseBranch(puz, g, ctx);
    if (br === null) continue;
    const ps = probeNode(puz, g, br, ctx);
    if (ps === 'solved') {
      grid.set(g);
      return true;
    }
    if (ps === 'contradiction') continue;
    if (ps === 'progress') {
      const [dr2, dc2] = allDirty(puz);
      st = propagate(puz, g, dr2, dc2, ctx);
      if (st === 'contradiction' || st === 'over') continue;
      if (st === 'solved') {
        if (verifyGrid(puz, g)) {
          grid.set(g);
          return true;
        }
        continue;
      }
      const br2 = chooseBranch(puz, g, ctx);
      if (br2 === null) continue;
      br = br2;
    }
    const depth = fr.depth + 1;
    if (depth > maxDepth) {
      maxDepth = depth;
      ctx.maxDepth = depth;
    }
    ctx.nodes++;
    stack.push({ grid: g, branch: br, gen: genPlacements(br.line, br.clue), depth });
  }
  return false;
}

// ---------------------------------------------------------------------------
// Stage 1b — belief propagation + decimation (v4)
// ---------------------------------------------------------------------------
// Proper loopy belief propagation on the row/column factor graph, with
// cavity messages in log-odds space. For each line, an exact weighted
// forward-backward DP over block placements gives per-cell marginals
// P(filled) given the other cells' cavity priors; messages are damped and
// iterated to a fixed point. Decimation then fixes unknown cells in batches
// in decreasing certainty order, with exact propagation after each batch and
// backtracking over batch sizes when a batch contradicts. A cell-branching
// DFS finisher closes the last few dozen unknowns BP leaves behind.
//
// Why cavity BP and not the naive iterative marginals: the naive version
// feeds each cell's own belief back into its row and column marginals and
// then combines them, double-counting the prior — beliefs run away to
// 0.999 within ~10 sweeps whether or not the evidence supports it, and the
// resulting full assignment violates 75-127 of ~130 lines. Cavity BP
// divides each factor's own message out before forming the cavity prior, so
// beliefs stay calibrated: its full assignment violates only 4-41 lines
// (energy 16-138), and decimation + finisher solves i005, i007, i009, i010
// on the practice set. All budgets are fixed counts (sweeps, rounds, work
// units) — never wall-clock — so two runs are byte-identical.
// ---------------------------------------------------------------------------

const BP_DAMP = 0.8;
const BP_SWEEPS_MAX = 30;
const BP_TOL = 1e-3;
const BP_BATCH_CAP = 400;
const BP_BATCH_CERT = 0.49; // batch cells with |p - 0.5| >= this (p >= 0.99)
const BP_MIN_CERT = 0.25; // stop decimating when the best cell is less certain
const BP_MAX_RUNS = 40; // BP runs (rounds) per puzzle
const BP_MAX_ROUNDS = 250;
const BP_WORK_LIMIT = 1_000_000; // line solves for BP-stage propagation

// Scratch buffers for the BP line DP (single-threaded, never re-entrant).
// Sized for lines up to 256 cells (puzzles are <= 70 a side).
const BP_SCRATCH_L = 256;
const _bpFwd = new Float64Array((BP_SCRATCH_L + 1) * (BP_SCRATCH_L + 1));
const _bpBwd = new Float64Array((BP_SCRATCH_L + 1) * (BP_SCRATCH_L + 2));
const _bpPq = new Float64Array(BP_SCRATCH_L + 1);
const _bpZc = new Int32Array(BP_SCRATCH_L + 1);
const _bpMarg = new Float64Array(BP_SCRATCH_L);
const _bpQ = new Float64Array(BP_SCRATCH_L);

function bpSigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

function bpLogit(p: number): number {
  const c = p < 1e-9 ? 1e-9 : p > 1 - 1e-9 ? 1 - 1e-9 : p;
  return Math.log(c / (1 - c));
}

function bpClampLO(x: number): number {
  return x < -20 ? -20 : x > 20 ? 20 : x;
}

// Exact per-cell marginals P(filled) for one line, given per-cell priors q
// (known cells 0/1, unknown cells in (0,1)). Writes into `out` (length L).
// Returns false when no placement has positive weight (contradiction).
// Weighted forward-backward DP: fwd[j][i] / bwd[j][i] are the total weights
// of placing blocks 0..j-1 in [0,i) / blocks j..k-1 in [i,L); a cell's
// marginal sums the weights of all placements covering it, divided by the
// total weight Z. Uses module scratch buffers; not re-entrant.
function lineMarginals(clue: number[], q: Float64Array, out: Float64Array): boolean {
  const L = q.length;
  const k = clue.length;
  const pq = _bpPq;
  const zc = _bpZc;
  pq[0] = 1;
  zc[0] = 0;
  for (let i = 0; i < L; i++) {
    pq[i + 1] = pq[i] * (q[i] === 0 ? 1 : q[i]);
    zc[i + 1] = zc[i] + (q[i] === 0 ? 1 : 0);
  }
  const W1 = L + 1;
  const fwd = _bpFwd;
  for (let i = 0; i <= L; i++) fwd[i] = i === 0 ? 1 : fwd[i - 1] * (1 - q[i - 1]);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0; // no block fits in zero cells
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1] * (1 - q[i - 1]);
      const s = i - len;
      if (s >= 0) {
        let left = 0;
        if (j === 1) left = fwd[s];
        else if (s >= 1) left = fwd[prev + s - 1] * (1 - q[s - 1]);
        if (left > 0) {
          const bw = zc[i] - zc[s] > 0 ? 0 : pq[i] / pq[s];
          v += left * bw;
        }
      }
      fwd[base + i] = v;
    }
  }
  const Z = fwd[k * W1 + L];
  if (Z <= 0) return false;
  const W2 = L + 2;
  const bwd = _bpBwd;
  for (let i = L; i >= 0; i--) bwd[k * W2 + i] = i === L ? 1 : bwd[k * W2 + i + 1] * (1 - q[i]);
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0; // blocks left, no cells left
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[base + i + 1] * (1 - q[i]);
      const e = i + len;
      if (e <= L) {
        let right = 0;
        if (j === k - 1) right = bwd[k * W2 + e];
        else if (e < L) right = bwd[next + e + 1] * (1 - q[e]);
        if (right > 0) {
          const bw = zc[e] - zc[i] > 0 ? 0 : pq[e] / pq[i];
          v += bw * right;
        }
      }
      bwd[base + i] = v;
    }
  }
  for (let c = 0; c < L; c++) out[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      const bw = zc[e] - zc[s] > 0 ? 0 : pq[e] / pq[s];
      if (bw === 0) continue;
      let left = 0;
      if (j === 0) left = fwd[s];
      else if (s >= 1) left = fwd[j * W1 + s - 1] * (1 - q[s - 1]);
      if (left === 0) continue;
      let right = 0;
      if (j === k - 1) right = bwd[k * W2 + e];
      else if (e < L) right = bwd[(j + 1) * W2 + e + 1] * (1 - q[e]);
      if (right === 0) continue;
      const w = (left * bw * right) / Z;
      for (let c = s; c < e; c++) out[c] += w;
    }
  }
  return true;
}

// One cavity-BP sweep over all rows then all columns. `mr`/`mc` are the
// log-odds messages (row->cell, column->cell), mutated in place; `lp` is the
// prior log-odds (density); `beliefs` is updated in place. Returns the max
// |belief change|, or -1 when some line has no consistent placement.
function bpSweep(
  puz: Puzzle,
  grid: Int8Array,
  mr: Float64Array,
  mc: Float64Array,
  lp: Float64Array,
  beliefs: Float64Array,
): number {
  const { W, H, rowClues, colClues } = puz;
  const q = _bpQ;
  const m = _bpMarg;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      q[x] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : bpSigmoid(bpClampLO(lp[i] + mc[i]));
    }
    if (!lineMarginals(rowClues[y], q.subarray(0, W), m)) return -1;
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (grid[i] !== UNKNOWN) continue;
      mr[i] = BP_DAMP * bpClampLO(bpLogit(m[x]) - bpLogit(q[x])) + (1 - BP_DAMP) * mr[i];
    }
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      const i = y * W + x;
      q[y] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : bpSigmoid(bpClampLO(lp[i] + mr[i]));
    }
    if (!lineMarginals(colClues[x], q.subarray(0, H), m)) return -1;
    for (let y = 0; y < H; y++) {
      const i = y * W + x;
      if (grid[i] !== UNKNOWN) continue;
      mc[i] = BP_DAMP * bpClampLO(bpLogit(m[y]) - bpLogit(q[y])) + (1 - BP_DAMP) * mc[i];
    }
  }
  let maxDelta = 0;
  for (let i = 0; i < W * H; i++) {
    if (grid[i] !== UNKNOWN) {
      beliefs[i] = grid[i] === FILLED ? 1 : 0;
      continue;
    }
    const nb = bpSigmoid(bpClampLO(lp[i] + mr[i] + mc[i]));
    const d = Math.abs(nb - beliefs[i]);
    if (d > maxDelta) maxDelta = d;
    beliefs[i] = nb;
  }
  return maxDelta;
}

interface BpStats {
  solved: boolean;
  rounds: number;
  runs: number;
  backtracks: number;
  maxDepth: number;
  sweeps: number;
}

// BP decimation. `grid` is the settled partial grid (stuck) from stage 1.
// Works on copies; on success writes the full solution into `grid` and
// returns solved=true. On failure writes the deepest partial grid reached
// back into `grid` (fewer unknowns than the input — the finisher runs on it)
// and returns solved=false. All decisions are fixed-count budgets, so the
// result is deterministic.
function bpDecimate(puz: Puzzle, grid: Int8Array, ctx: Ctx): BpStats {
  const { W, H } = puz;
  const cells = W * H;
  let total = 0;
  for (const c of puz.rowClues) for (const n of c) total += n;
  const dens = total / cells;
  const lp = new Float64Array(cells).fill(bpLogit(dens));
  const beliefs = new Float64Array(cells);
  let runs = 0;
  let rounds = 0;
  let backtracks = 0;
  let maxDepth = 0;
  let sweeps = 0;

  // BP-stage propagation uses its own work budget but shares the line cache.
  const bpCtx: Ctx = { work: 0, limit: BP_WORK_LIMIT, cache: ctx.cache, nodes: 0, maxDepth: 0 };

  const runBP = (g: Int8Array, mr: Float64Array, mc: Float64Array): Float64Array | null => {
    runs++;
    for (let i = 0; i < cells; i++) {
      beliefs[i] = g[i] === FILLED ? 1 : g[i] === EMPTY ? 0 : bpSigmoid(bpClampLO(lp[i] + mr[i] + mc[i]));
    }
    for (let s = 0; s < BP_SWEEPS_MAX; s++) {
      sweeps++;
      const d = bpSweep(puz, g, mr, mc, lp, beliefs);
      if (d < 0) return null;
      if (d < BP_TOL) break;
    }
    return beliefs;
  };

  interface BpFrame {
    grid: Int8Array;
    cands: [number, number, number][] | null;
    size: number;
    flipped: boolean;
    mr: Float64Array;
    mc: Float64Array;
  }
  const stack: BpFrame[] = [
    { grid: grid.slice(), cands: null, size: 0, flipped: false, mr: new Float64Array(cells), mc: new Float64Array(cells) },
  ];
  const finish = (solved: boolean): BpStats => {
    const top = stack[stack.length - 1];
    if (top) grid.set(top.grid);
    return { solved, rounds, runs, backtracks, maxDepth, sweeps };
  };
  while (stack.length > 0 && rounds < BP_MAX_ROUNDS && runs < BP_MAX_RUNS) {
    rounds++;
    if (stack.length > maxDepth) maxDepth = stack.length;
    const fr = stack[stack.length - 1];
    if (fr.cands === null) {
      const b = runBP(fr.grid, fr.mr, fr.mc);
      if (b === null) {
        stack.pop();
        backtracks++;
        if (stack.length > 0) stack[stack.length - 1].size >>= 1;
        continue;
      }
      const cands: [number, number, number][] = [];
      for (let i = 0; i < cells; i++) {
        if (fr.grid[i] !== UNKNOWN) continue;
        cands.push([Math.abs(b[i] - 0.5), i, b[i] >= 0.5 ? FILLED : EMPTY]);
      }
      cands.sort((x, y) => y[0] - x[0] || x[1] - y[1]);
      if (cands.length === 0) return finish(true);
      if (cands[0][0] < BP_MIN_CERT) return finish(false);
      let size = 0;
      for (const c of cands) if (c[0] >= BP_BATCH_CERT) size++;
      if (size === 0) size = 1;
      if (size > BP_BATCH_CAP) size = BP_BATCH_CAP;
      fr.cands = cands;
      fr.size = size;
      fr.flipped = false;
    }
    if (fr.size <= 0) {
      stack.pop();
      backtracks++;
      if (stack.length > 0) stack[stack.length - 1].size >>= 1;
      continue;
    }
    const g = fr.grid.slice();
    for (let k = 0; k < fr.size; k++) g[fr.cands[k][1]] = fr.cands[k][2];
    const [dr, dc] = allDirty(puz);
    const st = propagate(puz, g, dr, dc, bpCtx);
    if (st === 'solved') {
      grid.set(g);
      return { solved: true, rounds, runs, backtracks, maxDepth, sweeps };
    }
    if (st === 'stuck') {
      stack.push({ grid: g, cands: null, size: 0, flipped: false, mr: fr.mr.slice(), mc: fr.mc.slice() });
      continue;
    }
    if (st === 'over') return finish(false);
    // Contradiction: at size 1, try the opposite value once.
    if (fr.size === 1 && !fr.flipped) {
      fr.flipped = true;
      const g2 = fr.grid.slice();
      const c = fr.cands[0];
      g2[c[1]] = c[2] === FILLED ? EMPTY : FILLED;
      const [dr2, dc2] = allDirty(puz);
      const st2 = propagate(puz, g2, dr2, dc2, bpCtx);
      if (st2 === 'solved') {
        grid.set(g2);
        return { solved: true, rounds, runs, backtracks, maxDepth, sweeps };
      }
      if (st2 === 'stuck') {
        stack.push({ grid: g2, cands: null, size: 0, flipped: false, mr: fr.mr.slice(), mc: fr.mc.slice() });
        continue;
      }
      if (st2 === 'over') return finish(false);
    }
    fr.size >>= 1;
    backtracks++;
  }
  return finish(false);
}

// Cell-branching DFS finisher: for a nearly-solved grid (few unknowns left
// after BP), branch on the first unknown cell (FILLED first), propagating
// after each guess. Deterministic; bounded by nodeCap and the ctx work limit.
// Returns true and writes the solution into `grid` on success.
function dfsFinish(puz: Puzzle, grid: Int8Array, ctx: Ctx, nodeCap: number): boolean {
  let nodes = 0;
  const rec = (g: Int8Array): boolean => {
    if (++nodes > nodeCap) return false;
    const [dr, dc] = allDirty(puz);
    const st = propagate(puz, g, dr, dc, ctx);
    if (st === 'solved') {
      grid.set(g);
      return true;
    }
    if (st !== 'stuck') return false;
    let cell = -1;
    for (let i = 0; i < g.length; i++) {
      if (g[i] === UNKNOWN) {
        cell = i;
        break;
      }
    }
    if (cell < 0) return false;
    for (const v of [FILLED, EMPTY]) {
      const g2 = g.slice();
      g2[cell] = v;
      if (rec(g2)) return true;
      if (nodes > nodeCap) return false;
    }
    return false;
  };
  return rec(grid.slice());
}

// ---------------------------------------------------------------------------
// Stage 2 — cell-flip simulated annealing (v3)
// ---------------------------------------------------------------------------
// The row-placement SA first tried for v3 (state = one placement per row,
// energy = column violations only, moves = block shifts) is a measured dead
// end: it stalls at energy 24 on i001 (22x17) after 800k iterations — a
// block shift changes two cells at once, and near a solution every such
// move breaks a satisfied column. The cell-flip SA below is the working
// variant of the same annealing idea: state = the full grid, energy = row
// violations + column violations (greedy run-alignment cost per line, 0 iff
// the line matches its clue), move = flip one cell in a violated line.
// It solves i001 in ~90k iterations and reaches the lowest energies on the
// big puzzles. It does NOT crack the 60-70 puzzles on the practice set
// either: they are i.i.d. Bernoulli(~0.5) planted grids (see the kit
// generator) whose solution space is fragmented, and local search plateaus
// (bestE ~90-400 after millions of iterations; more iterations barely help,
// and the exact min-flips energy stalls the same way, 8x slower). It runs
// only on puzzles stage 1 leaves unsolved, with a FIXED iteration budget
// (never wall-clock), a fixed-seed PRNG, and falls back to stage 1's
// partial grid when it does not reach energy 0 — so v3 is never worse
// than v2, and it is a live chance on the final set (a fresh draw).
// ---------------------------------------------------------------------------

function mulberry32(a: number): () => number {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Scratch for run lengths in the SA line cost (single-threaded).
const _saRuns = new Int32Array(256);

// Greedy run-alignment cost of one line (0 iff the line matches its clue).
// `get` reads cell i of the line.
function saLineCost(get: (i: number) => number, L: number, clue: number[]): number {
  const runs = _saRuns;
  let m = 0;
  let i = 0;
  while (i < L) {
    if (get(i) === 1) {
      let j = i;
      while (j < L && get(j) === 1) j++;
      runs[m++] = j - i;
      i = j;
    } else i++;
  }
  const k = clue.length;
  let ri = 0;
  let ci = 0;
  let cost = 0;
  while (ri < m && ci < k) {
    const d = Math.abs(runs[ri] - clue[ci]);
    const skipRun = runs[ri];
    const skipBlk = clue[ci];
    if (d <= skipRun && d <= skipBlk) {
      cost += d;
      ri++;
      ci++;
    } else if (skipRun <= skipBlk) {
      cost += skipRun;
      ri++;
    } else {
      cost += skipBlk;
      ci++;
    }
  }
  while (ri < m) {
    cost += runs[ri];
    ri++;
  }
  while (ci < k) {
    cost += clue[ci];
    ci++;
  }
  return cost;
}

function saRowCost(grid: Int8Array, W: number, y: number, clue: number[]): number {
  const base = y * W;
  return saLineCost((i) => grid[base + i], W, clue);
}

function saColCost(grid: Int8Array, W: number, H: number, x: number, clue: number[]): number {
  return saLineCost((i) => grid[i * W + x], H, clue);
}

const SA_T0 = 2.0;
const SA_T1 = 0.05;
const SA_RESTARTS = 2;

function saItersFor(cells: number): number {
  const n = Math.floor(cells * 65);
  return n < 150_000 ? 150_000 : n > 300_000 ? 300_000 : n;
}

function saSolve(puz: Puzzle): {
  solved: boolean;
  grid: Int8Array | null;
  bestE: number;
  iters: number;
} {
  const { W, H, rowClues, colClues } = puz;
  const cells = W * H;
  const totalIters = saItersFor(cells);
  const itersPerRun = Math.floor(totalIters / SA_RESTARTS);
  const grid = new Int8Array(cells);
  const rowE = new Int32Array(H);
  const colE = new Int32Array(W);
  const viol = new Int32Array(H + W);
  const violPos = new Int32Array(H + W).fill(-1);
  let nViol = 0;
  let E = 0;
  const violAdd = (v: number) => {
    if (violPos[v] >= 0) return;
    violPos[v] = nViol;
    viol[nViol++] = v;
  };
  const violRemove = (v: number) => {
    const p = violPos[v];
    if (p < 0) return;
    const last = viol[--nViol];
    viol[p] = last;
    violPos[last] = p;
    violPos[v] = -1;
  };
  const setRowE = (y: number, v: number) => {
    const old = rowE[y];
    if (old === v) return;
    rowE[y] = v;
    E += v - old;
    if (old === 0 && v > 0) violAdd(y);
    else if (old > 0 && v === 0) violRemove(y);
  };
  const setColE = (x: number, v: number) => {
    const old = colE[x];
    if (old === v) return;
    colE[x] = v;
    E += v - old;
    if (old === 0 && v > 0) violAdd(H + x);
    else if (old > 0 && v === 0) violRemove(H + x);
  };
  let bestE = Infinity;
  let doneIters = 0;
  for (let restart = 0; restart < SA_RESTARTS; restart++) {
    const rng = mulberry32((0x1234567 + restart * 7919 + cells) >>> 0);
    for (let i = 0; i < cells; i++) grid[i] = rng() < 0.5 ? 1 : 0;
    E = 0;
    nViol = 0;
    violPos.fill(-1);
    for (let y = 0; y < H; y++) {
      const e = saRowCost(grid, W, y, rowClues[y]);
      rowE[y] = e;
      E += e;
      if (e > 0) violAdd(y);
    }
    for (let x = 0; x < W; x++) {
      const e = saColCost(grid, W, H, x, colClues[x]);
      colE[x] = e;
      E += e;
      if (e > 0) violAdd(H + x);
    }
    if (E < bestE) bestE = E;
    if (E === 0) return { solved: true, grid: grid.slice(), bestE: 0, iters: doneIters };
    const cool = Math.pow(SA_T1 / SA_T0, 1 / itersPerRun);
    let T = SA_T0;
    for (let it = 0; it < itersPerRun; it++) {
      doneIters++;
      T *= cool;
      if (nViol === 0) return { solved: true, grid: grid.slice(), bestE: 0, iters: doneIters };
      const v = viol[Math.floor(rng() * nViol)];
      let x: number;
      let y: number;
      if (v < H) {
        y = v;
        x = Math.floor(rng() * W);
      } else {
        x = v - H;
        y = Math.floor(rng() * H);
      }
      const cell = y * W + x;
      const oldVal = grid[cell];
      grid[cell] = 1 - oldVal;
      const nrE = saRowCost(grid, W, y, rowClues[y]);
      const ncE = saColCost(grid, W, H, x, colClues[x]);
      const dE = nrE - rowE[y] + (ncE - colE[x]);
      const accept = dE <= 0 || rng() < Math.exp(-dE / T);
      if (accept) {
        setRowE(y, nrE);
        setColE(x, ncE);
        if (E < bestE) bestE = E;
        if (E === 0) return { solved: true, grid: grid.slice(), bestE: 0, iters: doneIters };
      } else {
        grid[cell] = oldVal;
      }
    }
  }
  return { solved: false, grid: null, bestE, iters: doneIters };
}

// ---------------------------------------------------------------------------
// Puzzle I/O
// ---------------------------------------------------------------------------

export function readPuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  while (lines.length > 0 && lines[lines.length - 1].trim() === '') lines.pop();
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const parseClue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    // The generator writes an empty clue as "0"; a blank line means the same.
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  for (let y = 0; y < H; y++) rowClues.push(parseClue(lines[1 + y]));
  const colClues: number[][] = [];
  for (let x = 0; x < W; x++) colClues.push(parseClue(lines[1 + H + x]));
  return { W, H, rowClues, colClues };
}

export function solvePuzzle(puz: Puzzle): {
  grid: Int8Array;
  solved: boolean;
  work: number;
  nodes: number;
  maxDepth: number;
  saBestE: number;
  saIters: number;
  bpSolved: boolean;
  bpRounds: number;
  bpRuns: number;
  bpBacktracks: number;
  bpSweeps: number;
  finSolved: boolean;
} {
  const grid = new Int8Array(puz.W * puz.H);
  const budget = budgetFor(puz.W, puz.H);
  const ctx: Ctx = { work: 0, limit: budget, cache: new Map(), nodes: 0, maxDepth: 0 };
  const [dr, dc] = allDirty(puz);
  const st = propagate(puz, grid, dr, dc, ctx);
  let solved = false;
  let saBestE = -1;
  let saIters = 0;
  let bpSolved = false;
  let bpRounds = 0;
  let bpRuns = 0;
  let bpBacktracks = 0;
  let bpSweeps = 0;
  let finSolved = false;
  if (st === 'solved') {
    solved = true;
  } else if (st === 'stuck') {
    const probeLimit = Math.floor(budget * 0.3);
    const ps = probe(puz, grid, ctx, probeLimit);
    if (ps === 'solved') {
      solved = true;
    } else if (ps === 'stuck') {
      solved = search(puz, grid, ctx);
      if (!solved) {
        // Stage 1b: belief propagation + decimation, then the DFS finisher
        // on the reduced grid. Falls through to SA when it does not solve.
        const bp = bpDecimate(puz, grid, ctx);
        bpSolved = bp.solved;
        bpRounds = bp.rounds;
        bpRuns = bp.runs;
        bpBacktracks = bp.backtracks;
        bpSweeps = bp.sweeps;
        if (bp.solved) {
          solved = true;
        } else {
          const finCtx: Ctx = { work: 0, limit: BP_WORK_LIMIT, cache: ctx.cache, nodes: 0, maxDepth: 0 };
          finSolved = dfsFinish(puz, grid, finCtx, 5000);
          if (finSolved) solved = true;
        }
      }
      if (!solved) {
        // Stage 2: cell-flip SA. Falls back to stage 1's partial grid on failure.
        const sa = saSolve(puz);
        saBestE = sa.bestE;
        saIters = sa.iters;
        if (sa.solved && sa.grid !== null) {
          const g2 = new Int8Array(grid.length);
          for (let i = 0; i < grid.length; i++) g2[i] = sa.grid[i] === 1 ? FILLED : EMPTY;
          if (verifyGrid(puz, g2)) {
            grid.set(g2);
            solved = true;
          }
        }
      }
    }
  }
  return { grid, solved, work: ctx.work, nodes: ctx.nodes, maxDepth: ctx.maxDepth, saBestE, saIters, bpSolved, bpRounds, bpRuns, bpBacktracks, bpSweeps, finSolved };
}

function gridText(puz: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < puz.H; y++) {
    let s = '';
    for (let x = 0; x < puz.W; x++) s += grid[y * puz.W + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puz = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const { grid, solved, work, nodes, maxDepth, saBestE, saIters, bpSolved, bpRounds, bpRuns, bpBacktracks, bpSweeps, finSolved } = solvePuzzle(puz);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puz, grid));
  console.error(
    `${id}: ${puz.W}x${puz.H} ${solved ? 'solved' : 'PARTIAL'} work=${work} nodes=${nodes} maxDepth=${maxDepth}` +
      (bpRuns > 0 ? ` bp=${bpSolved ? 'solved' : 'no'} rounds=${bpRounds} runs=${bpRuns} back=${bpBacktracks} sweeps=${bpSweeps} fin=${finSolved ? 'solved' : 'no'}` : '') +
      (saBestE >= 0 ? ` saBestE=${saBestE} saIters=${saIters}` : ''),
  );
}
