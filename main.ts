// Nonogram solver: exact line solving by dynamic programming over block
// placements, constraint propagation to a fixed point, then deterministic
// depth-first search that branches on the most constrained unknown cell.
// No clock, no randomness: the same input always yields the same bytes.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", row clues, column clues)
// Output: /output/<id>/solution.txt ('#' filled, '.' empty, one line per row)
// Env overrides (local runs only): MAKEFUN_INPUT_DIR, MAKEFUN_OUTPUT_DIR.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clues = [];
  for (let i = 1; i < lines.length; i++) {
    const t = lines[i].trim();
    if (t === '') continue;
    if (t === '0') {
      clues.push([]);
    } else {
      clues.push(t.split(/\s+/).map(Number));
    }
  }
  const rows = clues.slice(0, height);
  const cols = clues.slice(height, height + width);
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Line solver: exact DP over placements.
// line: Int8Array of length n, values UNKNOWN/EMPTY/FILLED (mutated in place).
// clue: array of block lengths.
// Returns -1 contradiction, 0 no change, 1 changed.
// scratch: { pref, suff, bad, diff, canFill } reusable buffers.
// ---------------------------------------------------------------------------
function solveLine(clue, line, n, s) {
  const k = clue.length;
  const W = k + 1; // stride of the DP tables
  const { pref, suff, bad, diff, canFill } = s;

  // bad[i] = number of cells among line[0..i-1] that cannot be filled.
  bad[0] = 0;
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (line[i] === EMPTY ? 1 : 0);
  const fillable = (a, b) => bad[b] - bad[a] === 0; // cells a..b-1 all fillable

  if (k === 0) {
    // No blocks: every cell must be empty.
    let changed = 0;
    for (let i = 0; i < n; i++) {
      if (line[i] === FILLED) return -1;
      if (line[i] === UNKNOWN) {
        line[i] = EMPTY;
        changed = 1;
      }
    }
    return changed;
  }

  // pref[i][j]: first j blocks fit inside the first i cells.
  for (let j = 0; j <= k; j++) pref[j] = j === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    pref[i * W] = pref[(i - 1) * W] && line[i - 1] !== FILLED ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && pref[(i - 1) * W + j]) ok = 1;
      const b = clue[j - 1];
      if (!ok && i >= b && fillable(i - b, i)) {
        // Block j-1 ends at cell i-1. The cells before it must hold the
        // first j-1 blocks with the separator cell empty; a block that
        // starts at cell 0 needs no earlier blocks at all.
        const before =
          i - b === 0
            ? j - 1 === 0
            : line[i - b - 1] !== FILLED && pref[(i - b - 1) * W + j - 1];
        if (before) ok = 1;
      }
      pref[i * W + j] = ok;
    }
  }
  if (!pref[n * W + k]) return -1;

  // suff[i][j]: blocks j..k-1 fit inside cells i..n-1.
  for (let j = 0; j <= k; j++) suff[n * W + j] = j === k ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    suff[i * W + k] = suff[(i + 1) * W + k] && line[i] !== FILLED ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      let ok = 0;
      if (line[i] !== FILLED && suff[(i + 1) * W + j]) ok = 1;
      const b = clue[j];
      if (!ok && i + b <= n && fillable(i, i + b)) {
        if (i + b === n || line[i + b] !== FILLED) {
          const nxt = i + b + 1;
          if (nxt > n ? j + 1 === k : suff[nxt * W + j + 1]) ok = 1;
        }
      }
      suff[i * W + j] = ok;
    }
  }

  // canFill[p]: some valid placement fills cell p. Mark ranges with a
  // difference array: for each block j and each valid start s, cells
  // s..s+b-1 can be filled.
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    for (let st = 0; st + b <= n; st++) {
      if (st > 0 && line[st - 1] === FILLED) continue;
      if (!fillable(st, st + b)) continue;
      if (st + b < n && line[st + b] === FILLED) continue;
      const before = st === 0 ? (j === 0 ? 1 : 0) : pref[(st - 1) * W + j];
      if (!before) continue;
      const nxt = st + b + 1;
      const after = nxt > n ? (j + 1 === k ? 1 : 0) : suff[nxt * W + j + 1];
      if (!after) continue;
      diff[st] += 1;
      diff[st + b] -= 1;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    canFill[p] = run > 0 ? 1 : 0;
  }

  // Apply deductions.
  let changed = 0;
  for (let p = 0; p < n; p++) {
    let canEmpty = 0;
    for (let j = 0; j <= k; j++) {
      if (pref[p * W + j] && suff[(p + 1) * W + j]) {
        canEmpty = 1;
        break;
      }
    }
    const v = line[p];
    if (v === FILLED) {
      if (!canFill[p]) return -1;
    } else if (v === EMPTY) {
      if (!canEmpty) return -1;
    } else {
      if (canFill[p] && !canEmpty) {
        line[p] = FILLED;
        changed = 1;
      } else if (canEmpty && !canFill[p]) {
        line[p] = EMPTY;
        changed = 1;
      } else if (!canFill[p] && !canEmpty) {
        return -1;
      }
    }
  }
  return changed;
}

// ---------------------------------------------------------------------------
// Solver state: one puzzle, propagation queue, search.
// ---------------------------------------------------------------------------
function makeScratch(maxN, maxK) {
  const W = maxK + 1;
  return {
    pref: new Uint8Array((maxN + 1) * W),
    suff: new Uint8Array((maxN + 1) * W),
    bad: new Int32Array(maxN + 1),
    diff: new Int32Array(maxN + 1),
    canFill: new Uint8Array(maxN),
    line: new Int8Array(maxN),
  };
}

// Propagate to a fixed point. grid mutated. Returns false on contradiction.
function propagate(puzzle, grid, scratch) {
  const { width: W, height: H, rows, cols } = puzzle;
  const total = H + W;
  const queue = [];
  const inQueue = new Uint8Array(total);
  let qh = 0;
  const push = (idx) => {
    if (!inQueue[idx]) {
      inQueue[idx] = 1;
      queue.push(idx);
    }
  };
  for (let i = 0; i < total; i++) push(i);

  while (qh < queue.length) {
    const idx = queue[qh++];
    inQueue[idx] = 0;
    let res;
    if (idx < H) {
      // Row idx.
      const r = idx;
      const base = r * W;
      for (let c = 0; c < W; c++) scratch.line[c] = grid[base + c];
      res = solveLine(rows[r], scratch.line, W, scratch);
      if (res === -1) return false;
      if (res === 1) {
        for (let c = 0; c < W; c++) {
          if (grid[base + c] !== scratch.line[c]) {
            grid[base + c] = scratch.line[c];
            push(H + c);
          }
        }
      }
    } else {
      // Column idx - H.
      const c = idx - H;
      for (let r = 0; r < H; r++) scratch.line[r] = grid[r * W + c];
      res = solveLine(cols[c], scratch.line, H, scratch);
      if (res === -1) return false;
      if (res === 1) {
        for (let r = 0; r < H; r++) {
          if (grid[r * W + c] !== scratch.line[r]) {
            grid[r * W + c] = scratch.line[r];
            push(r);
          }
        }
      }
    }
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Pick the unknown cell whose row and column together hold the fewest
// unknown cells (most constrained first). Deterministic: lowest index wins.
function pickBranchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === UNKNOWN) {
        rowU[r]++;
        colU[c]++;
      }
    }
  }
  let best = -1;
  let bestScore = Infinity;
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === UNKNOWN) {
        const score = rowU[r] + colU[c];
        if (score < bestScore) {
          bestScore = score;
          best = r * W + c;
        }
      }
    }
  }
  return best;
}

// Enumerate the placements of one line that agree with its known cells.
// Each placement is a full line pattern (EMPTY/FILLED). Stops and returns
// null once more than `cap` placements exist (the line is a poor branch
// candidate then). Deterministic order: block starts increasing.
function enumeratePlacements(clue, line, n, cap) {
  const k = clue.length;
  const placements = [];
  const cur = new Int8Array(n).fill(EMPTY);
  // Minimum cells blocks j..k-1 need, separators included.
  const minLen = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) {
    minLen[j] = minLen[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  }
  const rec = (j, pos) => {
    if (placements.length > cap) return;
    // The cell just before pos is the separator after the previous block:
    // it must not be filled, or the two blocks would merge into one.
    if (j > 0 && line[pos - 1] === FILLED) return;
    if (j === k) {
      for (let i = pos; i < n; i++) if (line[i] === FILLED) return;
      placements.push(cur.slice());
      return;
    }
    const b = clue[j];
    for (let st = pos; st + b <= n; st++) {
      if (st + minLen[j] > n) break;
      let ok = true;
      for (let i = pos; i < st; i++) {
        if (line[i] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break; // a forced fill before st blocks every later start
      for (let i = st; i < st + b; i++) {
        if (line[i] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      for (let i = st; i < st + b; i++) cur[i] = FILLED;
      rec(j + 1, st + b + 1);
      for (let i = st; i < st + b; i++) cur[i] = EMPTY;
      if (placements.length > cap) return;
    }
  };
  rec(0, 0);
  return placements.length > cap ? null : placements;
}

// Depth-first search branching on whole line placements. At each node,
// propagate, then pick the row or column with the fewest remaining
// placements (>1) and try each placement in deterministic order.
// Node budget is work only, never the clock.
function search(puzzle, grid, scratch, budget) {
  const { width: W, height: H, rows, cols } = puzzle;
  const stack = [grid];
  let nodes = 0;
  while (stack.length > 0) {
    const g = stack.pop();
    nodes++;
    if (nodes > budget.count) return { solved: null, nodes };
    if (!propagate(puzzle, g, scratch)) continue;
    if (countUnknown(g) === 0) return { solved: g, nodes };
    // Find the line with the fewest placements.
    let bestKind = -1; // 0 row, 1 column
    let bestIdx = -1;
    let bestPlacements = null;
    const tmp = scratch.line;
    const consider = (kind, idx, clue, vals, len) => {
      if (bestPlacements !== null && bestPlacements.length === 2) return;
      const pls = enumeratePlacements(clue, vals, len, 256);
      if (pls === null || pls.length <= 1) return;
      if (bestPlacements === null || pls.length < bestPlacements.length) {
        bestKind = kind;
        bestIdx = idx;
        bestPlacements = pls;
      }
    };
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) tmp[c] = g[r * W + c];
      consider(0, r, rows[r], tmp, W);
      if (bestPlacements !== null && bestPlacements.length === 2) break;
    }
    if (bestPlacements === null || bestPlacements.length > 2) {
      for (let c = 0; c < W; c++) {
        for (let r = 0; r < H; r++) tmp[r] = g[r * W + c];
        consider(1, c, cols[c], tmp, H);
        if (bestPlacements !== null && bestPlacements.length === 2) break;
      }
    }
    if (bestPlacements === null) {
      // Every line is solved or has too many placements: fall back to
      // branching on the most constrained unknown cell.
      const cell = pickBranchCell(puzzle, g);
      if (cell < 0) return { solved: null, nodes };
      const gEmpty = g.slice();
      gEmpty[cell] = EMPTY;
      stack.push(gEmpty);
      const gFilled = g.slice();
      gFilled[cell] = FILLED;
      stack.push(gFilled);
      continue;
    }
    // Push placements in reverse so the first is tried first.
    for (let i = bestPlacements.length - 1; i >= 0; i--) {
      const ng = g.slice();
      const pl = bestPlacements[i];
      if (bestKind === 0) {
        const base = bestIdx * W;
        for (let c = 0; c < W; c++) ng[base + c] = pl[c];
      } else {
        for (let r = 0; r < H; r++) ng[r * W + bestIdx] = pl[r];
      }
      stack.push(ng);
    }
  }
  return { solved: null, nodes };
}

// ---------------------------------------------------------------------------
// Local search (min-conflicts) for puzzles where propagation leaves far too
// many unknowns for exact search. Cost of a line = the fewest cells that
// must flip for the line to satisfy its clue (DP over block placements).
// Flipping a cell toward its line's best placement drops that line's cost
// by exactly one and moves the crossing line's cost by at most one, so the
// total cost never rises on such a move. Deterministic: fixed-seed PRNG,
// fixed step budget, no clock.
// ---------------------------------------------------------------------------
function makeLocalScratch(maxN, maxK) {
  const W = maxK + 1;
  return {
    f: new Int32Array((maxN + 1) * W),
    preF: new Int32Array(maxN + 1),
    preE: new Int32Array(maxN + 1),
    placement: new Int8Array(maxN),
    line: new Int8Array(maxN),
  };
}

// Fewest flips for `line` to satisfy `clue`, plus one closest placement
// (written into ls.placement). Returns the cost.
function lineBestPlacement(clue, line, n, ls) {
  const k = clue.length;
  const W = k + 1;
  const { f, preF, preE, placement } = ls;
  const INF = 1e9;
  preF[0] = 0;
  preE[0] = 0;
  for (let i = 0; i < n; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  for (let j = 0; j <= k; j++) f[j] = j === 0 ? 0 : INF;
  for (let i = 1; i <= n; i++) {
    f[i * W] = f[(i - 1) * W] + (line[i - 1] === FILLED ? 1 : 0);
    for (let j = 1; j <= k; j++) {
      let best = f[(i - 1) * W + j] + (line[i - 1] === FILLED ? 1 : 0);
      const b = clue[j - 1];
      if (i >= b) {
        const fillCost = preE[i] - preE[i - b];
        const sepCost = i - b === 0 ? 0 : line[i - b - 1] === FILLED ? 1 : 0;
        const prev =
          i - b === 0 ? (j - 1 === 0 ? 0 : INF) : f[(i - b - 1) * W + j - 1];
        if (prev < INF) {
          const cand = prev + fillCost + sepCost;
          if (cand < best) best = cand;
        }
      }
      f[i * W + j] = best;
    }
  }
  const cost = f[n * W + k];
  // Trace back one closest placement.
  placement.fill(0, 0, n);
  let i = n;
  let j = k;
  while (i > 0) {
    if (j > 0) {
      const b = clue[j - 1];
      let blockCost = INF;
      if (i >= b) {
        const fillCost = preE[i] - preE[i - b];
        const sepCost = i - b === 0 ? 0 : line[i - b - 1] === FILLED ? 1 : 0;
        const prev =
          i - b === 0 ? (j - 1 === 0 ? 0 : INF) : f[(i - b - 1) * W + j - 1];
        if (prev < INF) blockCost = prev + fillCost + sepCost;
      }
      const emptyCost = f[(i - 1) * W + j] + (line[i - 1] === FILLED ? 1 : 0);
      if (blockCost <= emptyCost) {
        for (let t = i - b; t < i; t++) placement[t] = FILLED;
        i = i - b - 1;
        j = j - 1;
        continue;
      }
    }
    i--;
  }
  return cost;
}

// Deterministic PRNG (xorshift32). Same seed -> same stream, every run.
function makeRng(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    s >>>= 0;
    return s / 4294967296;
  };
}

function localSearch(puzzle, startGrid, ls, maxSteps) {
  const { width: W, height: H, rows, cols } = puzzle;
  const area = W * H;
  // Seed from the puzzle itself, so the same puzzle always searches the
  // same way and two runs agree byte for byte.
  let seed = 0x9e3779b9 ^ (W * 131 + H * 17);
  for (const cl of [...rows, ...cols]) {
    for (const v of cl) seed = (seed * 31 + v) >>> 0;
  }
  const rnd = makeRng(seed);
  const fixed = new Uint8Array(area);
  const grid = startGrid.slice();
  for (let i = 0; i < area; i++) {
    if (grid[i] === UNKNOWN) {
      grid[i] = rnd() < 0.5 ? FILLED : EMPTY;
    } else {
      fixed[i] = 1;
    }
  }
  const tmp = ls.line;
  const rowCost = new Int32Array(H);
  const colCost = new Int32Array(W);
  const costOfRow = (r) => {
    for (let c = 0; c < W; c++) tmp[c] = grid[r * W + c];
    return lineBestPlacement(rows[r], tmp, W, ls);
  };
  const costOfCol = (c) => {
    for (let r = 0; r < H; r++) tmp[r] = grid[r * W + c];
    return lineBestPlacement(cols[c], tmp, H, ls);
  };
  let total = 0;
  for (let r = 0; r < H; r++) {
    rowCost[r] = costOfRow(r);
    total += rowCost[r];
  }
  for (let c = 0; c < W; c++) {
    colCost[c] = costOfCol(c);
    total += colCost[c];
  }
  if (total === 0) return grid;

  const recomputeAll = () => {
    total = 0;
    for (let r = 0; r < H; r++) {
      rowCost[r] = costOfRow(r);
      total += rowCost[r];
    }
    for (let c = 0; c < W; c++) {
      colCost[c] = costOfCol(c);
      total += colCost[c];
    }
  };

  // One whole-line move: set the line to its best placement if the total
  // cost drops. Returns true when the line was applied.
  const tryLine = (isRow, idx) => {
    const lineCost = isRow ? rowCost[idx] : colCost[idx];
    if (lineCost === 0) return false;
    let n;
    if (isRow) {
      for (let c = 0; c < W; c++) tmp[c] = grid[idx * W + c];
      lineBestPlacement(rows[idx], tmp, W, ls);
      n = W;
    } else {
      for (let r = 0; r < H; r++) tmp[r] = grid[r * W + idx];
      lineBestPlacement(cols[idx], tmp, H, ls);
      n = H;
    }
    const placement = ls.placement.slice(0, n);
    // Cells that would flip (never fixed ones: a best placement always
    // agrees with the propagated fixed cells).
    const flips = [];
    for (let i = 0; i < n; i++) {
      const cell = isRow ? idx * W + i : i * W + idx;
      if (grid[cell] !== placement[i]) flips.push(cell);
    }
    if (flips.length === 0) return false;
    // Net change: this line's cost falls to zero; each flipped cell moves
    // its crossing line's cost by the measured amount.
    let net = -lineCost;
    const deltas = new Int32Array(flips.length);
    for (let k = 0; k < flips.length; k++) {
      const cell = flips[k];
      const r = Math.floor(cell / W);
      const c = cell % W;
      grid[cell] = grid[cell] === FILLED ? EMPTY : FILLED;
      const after = isRow ? costOfCol(c) : costOfRow(r);
      const before = isRow ? colCost[c] : rowCost[r];
      deltas[k] = after - before;
      net += deltas[k];
      grid[cell] = grid[cell] === FILLED ? EMPTY : FILLED;
    }
    if (net >= 0) return false;
    // Apply.
    for (let k = 0; k < flips.length; k++) {
      const cell = flips[k];
      const r = Math.floor(cell / W);
      const c = cell % W;
      grid[cell] = grid[cell] === FILLED ? EMPTY : FILLED;
      if (isRow) colCost[c] += deltas[k];
      else rowCost[r] += deltas[k];
    }
    if (isRow) rowCost[idx] = 0;
    else colCost[idx] = 0;
    total += net;
    return true;
  };

  let best = total;
  let bestGrid = grid.slice();
  let stalls = 0;
  // Work budget in whole-line attempts; each attempt is a few DPs.
  for (let step = 0; step < maxSteps; step++) {
    let improved = false;
    // Sweep rows then columns, each in a fresh random order.
    const rowOrder = [...Array(H).keys()];
    for (let i = H - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [rowOrder[i], rowOrder[j]] = [rowOrder[j], rowOrder[i]];
    }
    for (const r of rowOrder) {
      if (tryLine(true, r)) {
        improved = true;
        if (total === 0) return grid;
      }
    }
    const colOrder = [...Array(W).keys()];
    for (let i = W - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [colOrder[i], colOrder[j]] = [colOrder[j], colOrder[i]];
    }
    for (const c of colOrder) {
      if (tryLine(false, c)) {
        improved = true;
        if (total === 0) return grid;
      }
    }
    if (total < best) {
      best = total;
      bestGrid = grid.slice();
    }
    if (!improved) {
      stalls++;
      if (stalls % 5 === 4) {
        // Full fresh restart.
        for (let i = 0; i < area; i++) {
          if (!fixed[i]) grid[i] = rnd() < 0.5 ? FILLED : EMPTY;
        }
      } else {
        // Iterated local search: restart from the best grid, then kick.
        grid.set(bestGrid);
        const kicks = Math.max(10, Math.floor(area / 50));
        for (let k = 0; k < kicks; k++) {
          const cell = Math.floor(rnd() * area);
          if (!fixed[cell]) grid[cell] = grid[cell] === FILLED ? EMPTY : FILLED;
        }
      }
      recomputeAll();
      if (total === 0) return grid;
      best = total;
      bestGrid = grid.slice();
    }
  }
  return null;
}

function solvePuzzle(puzzle) {
  const { width: W, height: H } = puzzle;
  const maxN = Math.max(W, H);
  let maxK = 0;
  for (const cl of [...puzzle.rows, ...puzzle.cols]) {
    if (cl.length > maxK) maxK = cl.length;
  }
  const scratch = makeScratch(maxN, maxK);
  const area = W * H;
  const grid = new Int8Array(area).fill(UNKNOWN);
  propagate(puzzle, grid, scratch);
  const unknown = countUnknown(grid);
  if (unknown === 0) return { grid, solved: true, nodes: 0 };
  if (unknown <= 40) {
    // Small residual: exact search finishes it. The node budget is kept
    // tight on purpose: a thrashing exact search must not eat the wall
    // clock, because the local search below is the fallback.
    const budget = { count: 3000 };
    const { solved, nodes } = search(puzzle, grid, scratch, budget);
    if (solved) return { grid: solved, solved: true, nodes };
  }
  // Large residual: min-conflicts local search (whole-line moves).
  // maxSteps counts full row+column sweeps here, not single flips.
  const ls = makeLocalScratch(maxN, maxK);
  const maxSteps = 80;
  const found = localSearch(puzzle, grid, ls, maxSteps);
  if (found) return { grid: found, solved: true, nodes: maxSteps };
  // Fallback: propagated cells, unknowns as empty. Format-valid, scores 0.
  const fallback = grid.slice();
  for (let i = 0; i < area; i++) if (fallback[i] === UNKNOWN) fallback[i] = EMPTY;
  return { grid: fallback, solved: false, nodes: maxSteps };
}

function gridToText(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const out = [];
  for (let r = 0; r < H; r++) {
    let line = '';
    for (let c = 0; c < W; c++) line += grid[r * W + c] === FILLED ? '#' : '.';
    out.push(line);
  }
  return out.join('\n') + '\n';
}

function main() {
  const ids = readdirSync(INPUT_DIR).sort();
  // Smallest puzzles first, so the big ones keep the remaining budget.
  const parsed = ids.map((id) => {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    return { id, puzzle, area: puzzle.width * puzzle.height };
  });
  parsed.sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));
  for (const { id, puzzle } of parsed) {
    const { grid } = solvePuzzle(puzzle);
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridToText(puzzle, grid));
  }
}

main();
