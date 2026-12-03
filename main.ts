// Nonogram solver.
//
// Method: exact line DP (a prefix/suffix automaton computes, for every
// cell of a line, whether it can be FILLED / can be EMPTY in some
// completion consistent with the known cells) -> fixpoint propagation ->
// probing (tentatively assign frontier cells, propagate, fix refuted
// values) -> DFS branching on the most informative probed cell, or on the
// most balanced cell of the line with the fewest placements.
//
// Determinism: no clock, no randomness, no environment input. All search
// is bounded by work counters (propagate calls) drawn from one shared
// pool apportioned by puzzle area, so two runs on the same input write
// byte-identical output regardless of machine speed.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = -1;

// ---------------------------------------------------------------------------
// Line solving.
//
//   P[j][i]  - blocks 0..j-1 placed inside cells [0,i), block j-1 ending
//              exactly at position i.
//   PE[j][i] - like P but trailing gap cells up to i are allowed.
//   S[j][i]  - blocks j..k-1 placed inside cells [i,n), block j starting
//              exactly at position i.
//   SE[j][i] - like S but leading gap cells from i are allowed.
// A placement of block j at [s, s+b) belongs to a full arrangement iff its
// start is reachable (startOk) and its end can finish the line (endOk).
// Cell c can be EMPTY iff for some j, PE[j][c] and SE[j][c+1] both hold.
// ---------------------------------------------------------------------------

const MAXN = 72; // max line length (puzzles are at most 70 a side)
const MAXK = 40; // max blocks in one line
const STRIDE = MAXN + 1;

const P = new Uint8Array((MAXK + 1) * STRIDE);
const PE = new Uint8Array((MAXK + 1) * STRIDE);
const S = new Uint8Array((MAXK + 1) * STRIDE);
const SE = new Uint8Array((MAXK + 1) * STRIDE);
const fillPre = new Int32Array(MAXN + 1);
const empPre = new Int32Array(MAXN + 1);
const lineCells = new Int8Array(MAXN);
const canFill = new Uint8Array(MAXN);
const canEmpty = new Uint8Array(MAXN);
// Set by solveLineArr: how many valid block placements the line had.
let lastPlacements = 0;

// Solve one line in place. Returns 1 on contradiction, else 0; forced cells
// are written back into `cells`, their indices appended to `changed`.
function solveLineArr(cells: Int8Array, n: number, blocks: number[], changed: number[]): number {
  const k = blocks.length;
  fillPre[0] = 0;
  empPre[0] = 0;
  for (let i = 0; i < n; i++) {
    fillPre[i + 1] = fillPre[i] + (cells[i] === FILLED ? 1 : 0);
    empPre[i + 1] = empPre[i] + (cells[i] === EMPTY ? 1 : 0);
  }

  // Forward pass: P, then PE per block row.
  P.fill(0, 0, (k + 1) * STRIDE);
  PE.fill(0, 0, (k + 1) * STRIDE);
  P[0] = 1; // P[0][0]
  for (let j = 0; j <= k; j++) {
    const base = j * STRIDE;
    PE[base] = P[base];
    for (let i = 1; i <= n; i++) {
      PE[base + i] = P[base + i] === 1 || (PE[base + i - 1] === 1 && cells[i - 1] !== FILLED) ? 1 : 0;
    }
    if (j === k) break;
    const b = blocks[j]!;
    const nbase = (j + 1) * STRIDE;
    for (let s = 0; s + b <= n; s++) {
      const startOk = j === 0 ? fillPre[s] === 0 : s >= 1 && cells[s - 1] !== FILLED && PE[base + s - 1] === 1;
      if (startOk && empPre[s + b] - empPre[s] === 0) P[nbase + s + b] = 1;
    }
  }

  // Backward pass: S, then SE per block row.
  S.fill(0, 0, (k + 1) * STRIDE);
  SE.fill(0, 0, (k + 1) * STRIDE);
  S[k * STRIDE + n] = 1; // S[k][n]
  for (let j = k; j >= 0; j--) {
    const base = j * STRIDE;
    SE[base + n] = S[base + n];
    for (let i = n - 1; i >= 0; i--) {
      SE[base + i] = S[base + i] === 1 || (cells[i] !== FILLED && SE[base + i + 1] === 1) ? 1 : 0;
    }
    if (j === 0) break;
    const bj = j - 1;
    const b = blocks[bj]!;
    for (let s = 0; s + b <= n; s++) {
      const e = s + b;
      const endOk = bj === k - 1 ? fillPre[n] - fillPre[e] === 0 : e < n && cells[e] !== FILLED && SE[base + e + 1] === 1;
      if (empPre[e] - empPre[s] === 0 && endOk) S[base - STRIDE + s] = 1;
    }
  }

  if (PE[k * STRIDE + n] !== 1) return 1; // no completion exists at all

  canFill.fill(0, 0, n);
  lastPlacements = 0;
  for (let j = 0; j < k; j++) {
    const b = blocks[j]!;
    const base = j * STRIDE;
    for (let s = 0; s + b <= n; s++) {
      const e = s + b;
      const startOk = j === 0 ? fillPre[s] === 0 : s >= 1 && cells[s - 1] !== FILLED && PE[base + s - 1] === 1;
      if (!startOk || empPre[e] - empPre[s] !== 0) continue;
      const endOk = j === k - 1 ? fillPre[n] - fillPre[e] === 0 : e < n && cells[e] !== FILLED && SE[(j + 1) * STRIDE + e + 1] === 1;
      if (endOk) {
        lastPlacements++;
        for (let c = s; c < e; c++) canFill[c] = 1;
      }
    }
  }
  for (let c = 0; c < n; c++) {
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (PE[j * STRIDE + c] === 1 && SE[j * STRIDE + c + 1] === 1) {
        e = 1;
        break;
      }
    }
    canEmpty[c] = e;
  }

  for (let c = 0; c < n; c++) {
    const v = cells[c]!;
    const f = canFill[c] === 1;
    const e = canEmpty[c] === 1;
    if (v === FILLED) {
      if (!f) return 1;
    } else if (v === EMPTY) {
      if (!e) return 1;
    } else {
      if (f && !e) {
        cells[c] = FILLED;
        changed.push(c);
      } else if (e && !f) {
        cells[c] = EMPTY;
        changed.push(c);
      } else if (!f && !e) {
        return 1;
      }
    }
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Completion counting for one line: the same automaton, but counting the
// arrangements (capped) instead of marking reachability. Used to pick the
// branch cell inside a chosen line: the cell whose filled-count is nearest
// half the line total splits the line's completions most evenly.
// ---------------------------------------------------------------------------

const CAP = 1e250;
const cP = new Float64Array((MAXK + 1) * STRIDE);
const cPE = new Float64Array((MAXK + 1) * STRIDE);
const cS = new Float64Array((MAXK + 1) * STRIDE);
const cSE = new Float64Array((MAXK + 1) * STRIDE);
const fillCount = new Float64Array(MAXN);

// Returns the (capped) number of completions of the line; if `wantCells`
// is set, also fills fillCount[c] = completions where cell c is FILLED.
function countLine(cells: Int8Array, n: number, blocks: number[], wantCells: boolean): number {
  const k = blocks.length;
  fillPre[0] = 0;
  empPre[0] = 0;
  for (let i = 0; i < n; i++) {
    fillPre[i + 1] = fillPre[i] + (cells[i] === FILLED ? 1 : 0);
    empPre[i + 1] = empPre[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  cP.fill(0, 0, (k + 1) * STRIDE);
  cPE.fill(0, 0, (k + 1) * STRIDE);
  cP[0] = 1;
  for (let j = 0; j <= k; j++) {
    const base = j * STRIDE;
    cPE[base] = cP[base];
    for (let i = 1; i <= n; i++) {
      cPE[base + i] = Math.min(CAP, cP[base + i] + (cells[i - 1] !== FILLED ? cPE[base + i - 1] : 0));
    }
    if (j === k) break;
    const b = blocks[j]!;
    const nbase = (j + 1) * STRIDE;
    for (let s = 0; s + b <= n; s++) {
      const startCnt = j === 0 ? (fillPre[s] === 0 ? 1 : 0) : s >= 1 && cells[s - 1] !== FILLED ? cPE[base + s - 1] : 0;
      if (startCnt > 0 && empPre[s + b] - empPre[s] === 0) {
        cP[nbase + s + b] = Math.min(CAP, cP[nbase + s + b] + startCnt);
      }
    }
  }
  const total = cPE[k * STRIDE + n];
  if (!wantCells) return total;

  cS.fill(0, 0, (k + 1) * STRIDE);
  cSE.fill(0, 0, (k + 1) * STRIDE);
  cS[k * STRIDE + n] = 1;
  for (let j = k; j >= 0; j--) {
    const base = j * STRIDE;
    cSE[base + n] = cS[base + n];
    for (let i = n - 1; i >= 0; i--) {
      cSE[base + i] = Math.min(CAP, cS[base + i] + (cells[i] !== FILLED ? cSE[base + i + 1] : 0));
    }
    if (j === 0) break;
    const bj = j - 1;
    const b = blocks[bj]!;
    for (let s = 0; s + b <= n; s++) {
      const e = s + b;
      const endCnt = bj === k - 1 ? (fillPre[n] - fillPre[e] === 0 ? 1 : 0) : e < n && cells[e] !== FILLED ? cSE[base + e + 1] : 0;
      if (endCnt > 0 && empPre[e] - empPre[s] === 0) {
        cS[base - STRIDE + s] = Math.min(CAP, cS[base - STRIDE + s] + endCnt);
      }
    }
  }
  fillCount.fill(0, 0, n);
  for (let j = 0; j < k; j++) {
    const b = blocks[j]!;
    const base = j * STRIDE;
    for (let s = 0; s + b <= n; s++) {
      const e = s + b;
      const startCnt = j === 0 ? (fillPre[s] === 0 ? 1 : 0) : s >= 1 && cells[s - 1] !== FILLED ? cPE[base + s - 1] : 0;
      if (startCnt === 0 || empPre[e] - empPre[s] !== 0) continue;
      const endCnt = j === k - 1 ? (fillPre[n] - fillPre[e] === 0 ? 1 : 0) : e < n && cells[e] !== FILLED ? cSE[(j + 1) * STRIDE + e + 1] : 0;
      if (endCnt === 0) continue;
      const wgt = Math.min(CAP, startCnt * endCnt);
      for (let c = s; c < e; c++) fillCount[c] = Math.min(CAP, fillCount[c]! + wgt);
    }
  }
  return total;
}

// ---------------------------------------------------------------------------
// Whole-puzzle propagation: solve lines to a fixpoint with a dirty queue.
// Lines are numbered 0..H-1 (rows) and H..H+W-1 (columns). `seeds` lists
// the initially dirty lines; null means every line (the root call).
// `lineCap`, when given, aborts propagation early after that many line
// solves (used to bound probe cost; the aborted state is only ever a
// throwaway copy, and only real contradictions found are acted on).
// Per-line stats (valid placements, remaining unknowns) are recorded in
// `scores`; entries are exact for every line whose cells have not changed
// since it was last solved, which the queue discipline maintains.
// ---------------------------------------------------------------------------

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

interface LineScores {
  placements: Int32Array;
  unknowns: Int32Array;
}

const changedBuf: number[] = [];

function propagate(
  pz: Puzzle,
  grid: Int8Array,
  seeds: number[] | null,
  scores: LineScores,
  lineCap?: { n: number },
): { contra: boolean; unknowns: number } {
  const { w, h } = pz;
  const nLines = h + w;
  const inQueue = new Uint8Array(nLines);
  const stack: number[] = [];
  if (seeds === null) {
    for (let l = nLines - 1; l >= 0; l--) {
      stack.push(l);
      inQueue[l] = 1;
    }
  } else {
    for (const l of seeds) {
      if (!inQueue[l]) {
        stack.push(l);
        inQueue[l] = 1;
      }
    }
  }
  while (stack.length > 0) {
    if (lineCap !== undefined) {
      if (lineCap.n <= 0) {
        let u = 0;
        for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
        return { contra: false, unknowns: u };
      }
      lineCap.n--;
    }
    const line = stack.pop()!;
    inQueue[line] = 0;
    changedBuf.length = 0;
    let contra: number;
    if (line < h) {
      const y = line;
      for (let x = 0; x < w; x++) lineCells[x] = grid[y * w + x]!;
      contra = solveLineArr(lineCells, w, pz.rows[y]!, changedBuf);
      if (!contra) {
        scores.placements[line] = lastPlacements;
        let u = 0;
        for (let x = 0; x < w; x++) if (lineCells[x] === UNKNOWN) u++;
        scores.unknowns[line] = u;
        for (const x of changedBuf) {
          grid[y * w + x] = lineCells[x]!;
          const colLine = h + x;
          if (!inQueue[colLine]) {
            stack.push(colLine);
            inQueue[colLine] = 1;
          }
        }
      }
    } else {
      const x = line - h;
      for (let y = 0; y < h; y++) lineCells[y] = grid[y * w + x]!;
      contra = solveLineArr(lineCells, h, pz.cols[x]!, changedBuf);
      if (!contra) {
        scores.placements[line] = lastPlacements;
        let u = 0;
        for (let yy = 0; yy < h; yy++) if (lineCells[yy] === UNKNOWN) u++;
        scores.unknowns[line] = u;
        for (const y of changedBuf) {
          grid[y * w + x] = lineCells[y]!;
          if (!inQueue[y]) {
            stack.push(y);
            inQueue[y] = 1;
          }
        }
      }
    }
    if (contra) return { contra: true, unknowns: -1 };
  }
  let unknowns = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;
  return { contra: false, unknowns };
}

// ---------------------------------------------------------------------------
// Search: DFS over propagated states with probing. The only budget is
// `budget.nodes`, a counter of propagate calls (search nodes and probes),
// so results are identical on every run regardless of machine speed.
// ---------------------------------------------------------------------------

interface Budget {
  nodes: number;
}

interface SolveResult {
  solved: boolean;
  grid: Int8Array;
}

// Branch fallback when probing found nothing: the line with the fewest
// valid placements; inside it, the unknown cell whose filled-count is
// nearest half the line's completion total; majority value first.
function pickBranch(pz: Puzzle, grid: Int8Array, scores: LineScores): { cell: number; first: number } {
  const { w, h } = pz;
  let bestLine = -1;
  let bestPlacements = Infinity;
  let bestUnknowns = Infinity;
  for (let l = 0; l < h + w; l++) {
    const u = scores.unknowns[l]!;
    if (u === 0) continue;
    const p = scores.placements[l]!;
    if (p < bestPlacements || (p === bestPlacements && u < bestUnknowns)) {
      bestPlacements = p;
      bestUnknowns = u;
      bestLine = l;
    }
  }
  if (bestLine < 0) return { cell: -1, first: FILLED };
  const isRow = bestLine < h;
  let n: number;
  let blocks: number[];
  if (isRow) {
    const y = bestLine;
    n = w;
    blocks = pz.rows[y]!;
    for (let x = 0; x < w; x++) lineCells[x] = grid[y * w + x]!;
  } else {
    const x = bestLine - h;
    n = h;
    blocks = pz.cols[x]!;
    for (let y = 0; y < h; y++) lineCells[y] = grid[y * w + x]!;
  }
  const total = countLine(lineCells, n, blocks, true);
  let bestIdx = -1;
  let bestDiff = Infinity;
  for (let c = 0; c < n; c++) {
    if (lineCells[c] !== UNKNOWN) continue;
    const diff = Math.abs(2 * fillCount[c]! - total);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestIdx = c;
    }
  }
  if (bestIdx < 0) return { cell: -1, first: FILLED };
  const cell = isRow ? bestLine * w + bestIdx : bestIdx * w + (bestLine - h);
  const first = fillCount[bestIdx]! * 2 >= total ? FILLED : EMPTY;
  return { cell, first };
}

// Unknown cells next to a known cell (the frontier), ordered by the
// placement counts of their row and column; if the frontier is smaller
// than the probe allowance, it is topped up with the unknown cells of the
// most constrained line so probing still has candidates in a fresh grid.
function frontierCells(pz: Puzzle, grid: Int8Array, scores: LineScores, maxProbes: number): number[] {
  const { w, h } = pz;
  const out: number[] = [];
  const seen = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (grid[i] !== UNKNOWN) continue;
      let frontier = false;
      if (x > 0 && grid[i - 1] !== UNKNOWN) frontier = true;
      else if (x + 1 < w && grid[i + 1] !== UNKNOWN) frontier = true;
      else if (y > 0 && grid[i - w] !== UNKNOWN) frontier = true;
      else if (y + 1 < h && grid[i + w] !== UNKNOWN) frontier = true;
      if (frontier) {
        out.push(i);
        seen[i] = 1;
      }
    }
  }
  if (out.length < maxProbes) {
    let bestLine = -1;
    let bestPlacements = Infinity;
    for (let l = 0; l < h + w; l++) {
      if (scores.unknowns[l] === 0) continue;
      if (scores.placements[l]! < bestPlacements) {
        bestPlacements = scores.placements[l]!;
        bestLine = l;
      }
    }
    if (bestLine >= 0) {
      if (bestLine < h) {
        const y = bestLine;
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          if (grid[i] === UNKNOWN && !seen[i]) {
            out.push(i);
            seen[i] = 1;
          }
        }
      } else {
        const x = bestLine - h;
        for (let y = 0; y < h; y++) {
          const i = y * w + x;
          if (grid[i] === UNKNOWN && !seen[i]) {
            out.push(i);
            seen[i] = 1;
          }
        }
      }
    }
  }
  out.sort((a, b) => {
    const sa = scores.placements[(a / w) | 0]! + scores.placements[h + (a % w)]!;
    const sb = scores.placements[(b / w) | 0]! + scores.placements[h + (b % w)]!;
    return sa - sb || a - b;
  });
  return out;
}

// One probing round over up to maxProbes candidate cells: tentatively set
// each value and propagate (bounded); a contradiction refutes the value,
// so the opposite is forced into the real grid. Returns contra, or a
// branch suggestion (cell = -2 means a value was forced; probe again).
function probeRound(
  pz: Puzzle,
  grid: Int8Array,
  scores: LineScores,
  budget: Budget,
  maxProbes: number,
): { contra: boolean; cell: number; first: number } {
  const { w, h } = pz;
  const cells = frontierCells(pz, grid, scores, maxProbes);
  let bestCell = -1;
  let bestFirst = FILLED;
  let bestScore = -1;
  let probed = 0;
  for (const cell of cells) {
    if (probed >= maxProbes || budget.nodes <= 0) break;
    if (grid[cell] !== UNKNOWN) continue;
    probed++;
    const cx = cell % w;
    const cy = (cell / w) | 0;
    const seeds = [cy, h + cx];
    let detF = -1;
    let detE = -1;
    for (const v of [FILLED, EMPTY]) {
      const copy = grid.slice();
      copy[cell] = v;
      const cs: LineScores = { placements: scores.placements.slice(), unknowns: scores.unknowns.slice() };
      budget.nodes--;
      const cap = { n: 500 };
      const r = propagate(pz, copy, seeds, cs, cap);
      if (r.contra) {
        grid[cell] = -v;
        const rr = propagate(pz, grid, seeds, scores);
        if (rr.contra) return { contra: true, cell: -1, first: FILLED };
        return { contra: false, cell: -2, first: FILLED };
      }
      const det = pz.w * pz.h - r.unknowns;
      if (v === FILLED) detF = det;
      else detE = det;
    }
    const sc = Math.min(detF, detE);
    if (sc > bestScore) {
      bestScore = sc;
      bestCell = cell;
      bestFirst = detF >= detE ? FILLED : EMPTY;
    }
  }
  return { contra: false, cell: bestCell, first: bestFirst };
}

function dfs(
  pz: Puzzle,
  grid: Int8Array,
  seeds: number[] | null,
  scores: LineScores,
  budget: Budget,
  best: { grid: Int8Array; known: number },
  maxProbes: number,
): Int8Array | null {
  if (budget.nodes <= 0) return null;
  budget.nodes--;
  let r = propagate(pz, grid, seeds, scores);
  if (r.contra) return null;
  // Probing rounds until one makes no refutation progress.
  let branch = { cell: -1, first: FILLED };
  for (let round = 0; round < 40 && r.unknowns > 0 && budget.nodes > 0; round++) {
    const pr = probeRound(pz, grid, scores, budget, maxProbes);
    if (pr.contra) return null;
    if (pr.cell === -2) {
      let u = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
      r = { contra: false, unknowns: u };
      branch = { cell: -1, first: FILLED };
      continue;
    }
    branch = { cell: pr.cell, first: pr.first };
    break;
  }
  const known = grid.length - r.unknowns;
  if (known > best.known) {
    best.known = known;
    best.grid.set(grid);
  }
  if (r.unknowns === 0) return grid;
  if (budget.nodes <= 0) return null;
  let cell = branch.cell;
  let first = branch.first;
  if (cell < 0 || grid[cell] !== UNKNOWN) {
    const pb = pickBranch(pz, grid, scores);
    cell = pb.cell;
    first = pb.first;
  }
  if (cell < 0) return null;
  const cx = cell % pz.w;
  const cy = (cell / pz.w) | 0;
  const childSeeds = [cy, pz.h + cx];
  for (const v of [first, -first]) {
    const child = grid.slice();
    child[cell] = v;
    const childScores: LineScores = { placements: scores.placements.slice(), unknowns: scores.unknowns.slice() };
    const out = dfs(pz, child, childSeeds, childScores, budget, best, maxProbes);
    if (out) return out;
    if (budget.nodes <= 0) return null;
  }
  return null;
}

// Direct check that a complete grid satisfies every clue (paranoia: the
// search already guarantees it, but a wrong "solution" must never be
// written when a best-effort grid would do no worse).
function verify(pz: Puzzle, grid: Int8Array): boolean {
  const { w, h } = pz;
  const check = (cells: Int8Array, n: number, clue: number[]): boolean => {
    let j = 0;
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) {
        if (j >= clue.length || clue[j] !== run) return false;
        j++;
        run = 0;
      }
    }
    if (run > 0) {
      if (j >= clue.length || clue[j] !== run) return false;
      j++;
    }
    return j === clue.length;
  };
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) lineCells[x] = grid[y * w + x]!;
    if (!check(lineCells, w, pz.rows[y]!)) return false;
  }
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) lineCells[y] = grid[y * w + x]!;
    if (!check(lineCells, h, pz.cols[x]!)) return false;
  }
  return true;
}

function solvePuzzle(pz: Puzzle, budget: Budget): SolveResult {
  const grid = new Int8Array(pz.w * pz.h);
  const best = { grid: new Int8Array(pz.w * pz.h), known: -1 };
  const scores: LineScores = { placements: new Int32Array(pz.h + pz.w), unknowns: new Int32Array(pz.h + pz.w) };
  const maxProbes = pz.w * pz.h <= 2500 ? 40 : 20;
  const out = dfs(pz, grid, null, scores, budget, best, maxProbes);
  if (out && verify(pz, out)) return { solved: true, grid: out };
  // Best effort: the most-determined consistent state seen, unknowns empty.
  const g = best.known >= 0 ? best.grid : grid;
  const filled = new Int8Array(g.length);
  for (let i = 0; i < g.length; i++) filled[i] = g[i] === FILLED ? FILLED : EMPTY;
  return { solved: false, grid: filled };
}

// ---------------------------------------------------------------------------
// Driver. One shared work pool for the whole set: each instance may spend
// at most an area-scaled cap, and never more than the pool holds, so the
// small instances (which need almost nothing) leave their share to the
// large ones. All figures are work counters, never time.
// ---------------------------------------------------------------------------

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    w,
    h,
    rows: lines.slice(1, 1 + h).map(clue),
    cols: lines.slice(1 + h, 1 + h + w).map(clue),
  };
}

function render(pz: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < pz.h; y++) {
    let row = '';
    for (let x = 0; x < pz.w; x++) row += grid[y * pz.w + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const pool: Budget = { nodes: 52000 };

for (const id of readdirSync(I).sort()) {
  let pz: Puzzle | null = null;
  try {
    pz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const area = pz.w * pz.h;
    const cap = 6000 + area * 6;
    const budget: Budget = { nodes: Math.min(cap, pool.nodes) };
    const before = budget.nodes;
    const res = solvePuzzle(pz, budget);
    pool.nodes -= before - budget.nodes;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), render(pz, res.grid));
  } catch {
    // Never leave an instance unanswered: emit a format-valid empty grid.
    if (pz) {
      try {
        mkdirSync(join(O, id), { recursive: true });
        writeFileSync(join(O, id, 'solution.txt'), render(pz, new Int8Array(pz.w * pz.h).fill(EMPTY)));
      } catch {
        /* nothing more we can do */
      }
    }
  }
}
