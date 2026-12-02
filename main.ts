// Nonogram solver — make.fun nonogram-solver-01-run-20261202.
//
// One file, plain JavaScript in a .ts file (Node 22 strips types; no TS-only
// syntax). Only node:fs / node:path. No clock, no randomness, no network:
// the same input always produces byte-identical output. Work is budgeted by
// counting line-solve calls, never by wall time.
//
// Algorithm (written fresh, from first principles):
//   1. Exact line solver: forward/backward DP over block placements,
//      consistent with the cells already known. It yields every forced cell
//      (filled in all consistent placements / empty in all of them), the
//      placement count (capped), and per-cell fill counts.
//   2. Propagation: a queue of rows/columns, solved to a fixpoint.
//   3. Probing: try each unknown cell both ways with propagation; a value
//      that contradicts forces the other. Full passes to a fixpoint —
//      forces can be sparse yet cascade once found.
//   4. Search: iterative DFS. Branch on the line with the fewest consistent
//      placements: enumerate its placements when there are few, else branch
//      on its most balanced unknown cell. Deterministic order throughout.
//   5. A deterministic work budget (line-solve calls) per puzzle, by tier,
//      with rollover to later puzzles; a puzzle that exhausts its budget is
//      left at its propagation result (unknowns written as '.').
// Every instance always gets a well-formed grid, so the `passed` gate holds.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// __LINE_SOLVER_BEGIN__
// Placement counts are capped; a count at the cap means "many".
const COUNT_CAP = 4096;
// Enumerate a line's placements when it has at most this many.
const ENUM_LIMIT = 48;
// Puzzles are at most 70 a side; a line holds at most 35 blocks.
const MAX_N = 70;
const MAX_K = 36;
const STRIDE = MAX_K + 1;

// Scratch for the line DP (reused; solveLine is never re-entrant).
const F = new Float64Array((MAX_N + 1) * STRIDE);
const G = new Float64Array((MAX_N + 1) * STRIDE);
const BADF = new Int32Array(MAX_N + 1); // prefix counts of cells that cannot be filled
const DIFFC = new Float64Array(MAX_N + 1);
const CANE = new Uint8Array(MAX_N);
const CANF = new Uint8Array(MAX_N);

// Exact line solver.
//   clues: block lengths; known: Int8Array length n (UNKNOWN/FILLED/EMPTY);
//   forced: Int8Array length n, written with FILLED/EMPTY where the cell is
//     the same in every consistent placement, else UNKNOWN;
//   fillCount: Float64Array length n or null; when given, written with the
//     (capped) number of consistent placements in which each cell is filled.
// Returns the (capped) number of placements consistent with `known`,
// or 0 when there is none (contradiction).
function solveLine(clues, known, n, forced, fillCount) {
  workSpent++;
  const k = clues.length;
  const S = STRIDE;
  BADF[0] = 0;
  for (let i = 0; i < n; i++) BADF[i + 1] = BADF[i] + (known[i] === EMPTY ? 1 : 0);

  // F[i][j]: ways to place the first j blocks in the first i cells, trailing
  // cells inside the prefix empty. F[i][j] counts placements where the j
  // blocks sit in cells [0..i) with any cells after the last block empty.
  F[0] = 1;
  for (let j = 1; j <= k; j++) F[j] = 0;
  for (let i = 1; i <= n; i++) {
    F[i * S] = known[i - 1] !== FILLED ? F[(i - 1) * S] : 0;
    for (let j = 1; j <= k; j++) {
      let v = known[i - 1] !== FILLED ? F[(i - 1) * S + j] : 0;
      const b = clues[j - 1];
      if (i >= b && BADF[i] - BADF[i - b] === 0) {
        let pre;
        if (i - b === 0) pre = j === 1 ? 1 : 0;
        else pre = known[i - b - 1] !== FILLED ? F[(i - b - 1) * S + (j - 1)] : 0;
        v += pre;
      }
      F[i * S + j] = v > COUNT_CAP ? COUNT_CAP : v;
    }
  }
  // G[i][j]: ways to place blocks j..k-1 in cells [i..n), leading cells empty.
  for (let j = 0; j < k; j++) G[n * S + j] = 0;
  G[n * S + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    G[i * S + k] = known[i] !== FILLED ? G[(i + 1) * S + k] : 0;
    for (let j = k - 1; j >= 0; j--) {
      let v = known[i] !== FILLED ? G[(i + 1) * S + j] : 0;
      const b = clues[j];
      if (i + b <= n && BADF[i + b] - BADF[i] === 0) {
        let suf;
        if (i + b === n) suf = j + 1 === k ? 1 : 0;
        else suf = known[i + b] !== FILLED ? G[(i + b + 1) * S + (j + 1)] : 0;
        v += suf;
      }
      G[i * S + j] = v > COUNT_CAP ? COUNT_CAP : v;
    }
  }
  const total = F[n * S + k];
  if (total === 0) return 0;

  // canEmpty[i]: some placement leaves cell i empty.
  for (let i = 0; i < n; i++) {
    CANE[i] = 0;
    if (known[i] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (F[i * S + j] > 0 && G[(i + 1) * S + j] > 0) {
          CANE[i] = 1;
          break;
        }
      }
    }
  }
  // canFill[i] / fill counts: for every block j and start s that can occur,
  // every cell of that block is filled in pre*suf placements.
  DIFFC.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const b = clues[j];
    for (let s = 0; s + b <= n; s++) {
      let pre;
      if (s === 0) pre = j === 0 ? 1 : 0;
      else pre = known[s - 1] !== FILLED ? F[(s - 1) * S + j] : 0;
      if (pre === 0) continue;
      if (BADF[s + b] - BADF[s] !== 0) continue;
      let suf;
      if (s + b === n) suf = j + 1 === k ? 1 : 0;
      else suf = known[s + b] !== FILLED ? G[(s + b + 1) * S + (j + 1)] : 0;
      if (suf === 0) continue;
      let c = pre * suf;
      if (c > COUNT_CAP) c = COUNT_CAP;
      DIFFC[s] += c;
      DIFFC[s + b] -= c;
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += DIFFC[i];
    const fc = run > COUNT_CAP ? COUNT_CAP : run;
    if (fillCount) fillCount[i] = fc;
    CANF[i] = fc > 0 ? 1 : 0;
  }
  for (let i = 0; i < n; i++) {
    if (CANF[i] && !CANE[i]) forced[i] = FILLED;
    else if (!CANF[i] && CANE[i]) forced[i] = EMPTY;
    else forced[i] = UNKNOWN;
  }
  return total;
}

// Enumerate a line's consistent placements (block starts), in deterministic
// order (starts ascending), at most `limit` entries. Each entry is an
// Int32Array of length clues.length.
function enumPlacements(clues, known, n, limit) {
  const k = clues.length;
  const out = [];
  const starts = new Int32Array(k);
  // minLen[j]: cells needed from block j onward, separators included.
  const minLen = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) minLen[j] = minLen[j + 1] + clues[j] + (j < k - 1 ? 1 : 0);
  const rec = (j, free) => {
    if (out.length >= limit) return;
    if (j === k) {
      // Cells from `free` on must be empty-able; `free` is the cell right
      // after the previous block, i.e. its separator is included here.
      for (let i = free; i < n; i++) if (known[i] === FILLED) return;
      out.push(Int32Array.from(starts));
      return;
    }
    const b = clues[j];
    const last = n - minLen[j];
    // After a block, the next block needs at least one separator cell.
    const first = j === 0 ? free : free + 1;
    for (let s = first; s <= last; s++) {
      let ok = true;
      for (let i = free; i < s; i++) {
        if (known[i] === FILLED) {
          ok = false;
          break;
        }
      }
      // A filled cell in the gap kills this start and every later one.
      if (!ok) break;
      for (let i = s; i < s + b; i++) {
        if (known[i] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      starts[j] = s;
      rec(j + 1, s + b);
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
  return out;
}
// __LINE_SOLVER_END__

// ---- work budget (deterministic: counted in line-solve calls) ----
let workSpent = 0;

// Per-puzzle caps by tier (max side). Calibrated in solver/RESULTS.md.
// Measured throughput on this VM is ~26k line-solve units/s on the practice
// set (longer lines cost more per unit), so the caps below put the worst
// case at ~16 s of local wall; the small/medium puzzles solve far below
// their caps, so a realistic run is ~11 s. A timeout scores 0 on every
// instance, so the budget stays conservative even though the large puzzles
// would use more if they could have it.
function tierCap(puz) {
  const m = puz.w > puz.h ? puz.w : puz.h;
  if (m <= 30) return 10000;
  if (m <= 50) return 90000;
  return 50000;
}

// ---- puzzle state ----
const KNOWN = new Int8Array(MAX_N);
const FORCED = new Int8Array(MAX_N);
const FILLCOUNT = new Float64Array(MAX_N);
const LINEFILL = new Uint8Array(MAX_N);

function parsePuzzle(text) {
  const lines = text.split('\n');
  const first = lines[0].trim().split(/\s+/);
  const w = Number(first[0]);
  const h = Number(first[1]);
  const clue = (l) => {
    const t = (l ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

function makePuzzle(id, p) {
  const q = p.w + p.h;
  return {
    id,
    w: p.w,
    h: p.h,
    rows: p.rows,
    cols: p.cols,
    queue: new Int32Array(p.w * p.h + q + 1),
    inQueue: new Uint8Array(q),
  };
}

function makeState(puz) {
  return {
    g: new Int8Array(puz.w * puz.h),
    ru: new Int32Array(puz.h).fill(puz.w),
    cu: new Int32Array(puz.w).fill(puz.h),
    u: puz.w * puz.h,
    // Per-state placement counts: a count belongs to the state it was
    // solved in. (A shared per-puzzle cache goes stale across branches:
    // a failed propagation leaves counts from its own state behind.)
    lineCount: new Float64Array(puz.w + puz.h),
  };
}

function cloneState(s) {
  return { g: s.g.slice(), ru: s.ru.slice(), cu: s.cu.slice(), u: s.u, lineCount: s.lineCount.slice() };
}

// Direct consistency check for a fully known line: do its cells' runs
// match the clues exactly? O(n); cheaper than the DP and closes the hole
// where a line filled in by crossing forces contradicts its own clues.
function lineConsistent(clues, known, n) {
  let j = 0;
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (known[i] === FILLED) run++;
    else if (run > 0) {
      if (j >= clues.length || clues[j] !== run) return false;
      j++;
      run = 0;
    }
  }
  if (run > 0) {
    if (j >= clues.length || clues[j] !== run) return false;
    j++;
  }
  return j === clues.length;
}

function gatherLine(puz, s, l, out) {
  const w = puz.w;
  if (l < puz.h) {
    const base = l * w;
    for (let x = 0; x < w; x++) out[x] = s.g[base + x];
  } else {
    const x = l - puz.h;
    for (let y = 0; y < puz.h; y++) out[y] = s.g[y * w + x];
  }
}

// Propagate queued lines to a fixpoint. Returns 'solved' | 'stalled' |
// 'contradiction' | 'budget'. Mutates s. s.lineCount holds each line's
// placement count from its most recent solve (current at a fixpoint).
function propagate(puz, s, seeds, deadline) {
  const q = puz.queue;
  const inQ = puz.inQueue;
  inQ.fill(0);
  let qh = 0;
  let qt = 0;
  const push = (l) => {
    if (!inQ[l]) {
      inQ[l] = 1;
      q[qt++] = l;
    }
  };
  for (const l of seeds) push(l);
  while (qh < qt) {
    if (workSpent >= deadline) return 'budget';
    const l = q[qh++];
    inQ[l] = 0;
    const isRow = l < puz.h;
    const idx = isRow ? l : l - puz.h;
    const n = isRow ? puz.w : puz.h;
    const unk = isRow ? s.ru[idx] : s.cu[idx];
    const clues = isRow ? puz.rows[idx] : puz.cols[idx];
    gatherLine(puz, s, l, KNOWN);
    if (unk === 0) {
      // Fully known: verify it against its own clues (cells may have been
      // set by crossing forces) instead of assuming it is consistent.
      if (!lineConsistent(clues, KNOWN, n)) return 'contradiction';
      s.lineCount[l] = 1;
      continue;
    }
    const total = solveLine(clues, KNOWN, n, FORCED, null);
    s.lineCount[l] = total;
    if (total === 0) return 'contradiction';
    for (let i = 0; i < n; i++) {
      const f = FORCED[i];
      if (f === 0) continue;
      const x = isRow ? i : idx;
      const y = isRow ? idx : i;
      const gi = y * puz.w + x;
      const cur = s.g[gi];
      if (cur === UNKNOWN) {
        s.g[gi] = f;
        s.ru[y]--;
        s.cu[x]--;
        s.u--;
        push(isRow ? puz.h + x : y);
      } else if (cur !== f) {
        return 'contradiction';
      }
    }
  }
  return s.u === 0 ? 'solved' : 'stalled';
}

// Pick the branch line: fewest consistent placements among lines that
// still have unknown cells. Returns null when nothing can branch.
function chooseBranch(puz, s) {
  let best = -1;
  let bestCount = Infinity;
  for (let l = 0; l < puz.h + puz.w; l++) {
    const unk = l < puz.h ? s.ru[l] : s.cu[l - puz.h];
    if (unk === 0) continue;
    const c = s.lineCount[l];
    if (c < bestCount) {
      bestCount = c;
      best = l;
    }
  }
  if (best < 0 || bestCount <= 1) return null;
  const isRow = best < puz.h;
  const idx = isRow ? best : best - puz.h;
  const clues = isRow ? puz.rows[idx] : puz.cols[idx];
  const n = isRow ? puz.w : puz.h;
  gatherLine(puz, s, best, KNOWN);
  if (bestCount <= ENUM_LIMIT) {
    return { kind: 'placements', lineId: best, clues, known: Int8Array.from(KNOWN.subarray(0, n)), n };
  }
  const total = solveLine(clues, KNOWN, n, FORCED, FILLCOUNT);
  let cell = -1;
  let bestDiff = Infinity;
  for (let i = 0; i < n; i++) {
    if (KNOWN[i] !== UNKNOWN) continue;
    const d = Math.abs(FILLCOUNT[i] * 2 - total);
    if (d < bestDiff) {
      bestDiff = d;
      cell = i;
    }
  }
  if (cell < 0) return null;
  const order = FILLCOUNT[cell] * 2 >= total ? [FILLED, EMPTY] : [EMPTY, FILLED];
  return { kind: 'cell', lineId: best, cell, order };
}

// Apply a placement (block starts) to a line of state s. Returns the
// crossing lines to re-solve, or null on conflict (cannot happen for a
// placement consistent with the line's known cells).
function applyPlacement(puz, s, lineId, starts) {
  const isRow = lineId < puz.h;
  const idx = isRow ? lineId : lineId - puz.h;
  const clues = isRow ? puz.rows[idx] : puz.cols[idx];
  const n = isRow ? puz.w : puz.h;
  LINEFILL.fill(0, 0, n);
  for (let j = 0; j < clues.length; j++) {
    for (let x = starts[j]; x < starts[j] + clues[j]; x++) LINEFILL[x] = 1;
  }
  const seeds = [];
  for (let i = 0; i < n; i++) {
    const x = isRow ? i : idx;
    const y = isRow ? idx : i;
    const gi = y * puz.w + x;
    const cur = s.g[gi];
    const v = LINEFILL[i] ? FILLED : EMPTY;
    if (cur === UNKNOWN) {
      s.g[gi] = v;
      s.ru[y]--;
      s.cu[x]--;
      s.u--;
      seeds.push(isRow ? puz.h + x : y);
    } else if (cur !== v) {
      return null;
    }
  }
  // The line itself is fully set now; seed it too so its own consistency
  // is verified (and its cached count refreshed) in the child.
  seeds.push(lineId);
  return seeds;
}

function applyCell(puz, s, lineId, i, v) {
  const isRow = lineId < puz.h;
  const idx = isRow ? lineId : lineId - puz.h;
  const x = isRow ? i : idx;
  const y = isRow ? idx : i;
  const gi = y * puz.w + x;
  const cur = s.g[gi];
  // Defensive: never overwrite a known cell or double-count it. A call on
  // an already-set cell is a no-op (or a conflict, reported as null).
  if (cur !== UNKNOWN) return cur === v ? [isRow ? puz.h + x : y, lineId] : null;
  s.g[gi] = v;
  s.ru[y]--;
  s.cu[x]--;
  s.u--;
  // Seed the crossing line AND the line itself: the line's own cells just
  // changed, so its cached placement count is stale until it is re-solved.
  return [isRow ? puz.h + x : y, lineId];
}

// Probing: for each unknown cell (row-major order), try both values with
// propagation on a clone; if one value contradicts, force the other in s
// and propagate. Repeat passes until a pass forces nothing. A single probe
// is cheap (its propagation usually stalls after two line solves), while a
// force often cascades through the whole grid, so this cracks puzzles that
// plain propagation leaves almost untouched. Full passes matter: forces can
// be sparse (hundreds of probes apart) yet cascade once found, so passes
// are not cut short — the caller's probe allowance bounds the total cost.
// Returns 'solved' | 'stalled' | 'contradiction' | 'budget'. Mutates s.
function probe(puz, s, deadline) {
  let forcedAny = true;
  while (forcedAny) {
    forcedAny = false;
    for (let y = 0; y < puz.h; y++) {
      for (let x = 0; x < puz.w; x++) {
        const gi = y * puz.w + x;
        if (s.g[gi] !== UNKNOWN) continue;
        if (workSpent >= deadline) return 'budget';
        const t1 = cloneState(s);
        applyCell(puz, t1, y, x, FILLED);
        const r1 = propagate(puz, t1, [y, puz.h + x], deadline);
        if (r1 === 'budget') return 'budget';
        if (r1 === 'contradiction') {
          applyCell(puz, s, y, x, EMPTY);
          const r = propagate(puz, s, [y, puz.h + x], deadline);
          if (r === 'solved') return 'solved';
          if (r === 'contradiction') return 'contradiction';
          if (r === 'budget') return 'budget';
          forcedAny = true;
          continue;
        }
        if (workSpent >= deadline) return 'budget';
        const t2 = cloneState(s);
        applyCell(puz, t2, y, x, EMPTY);
        const r2 = propagate(puz, t2, [y, puz.h + x], deadline);
        if (r2 === 'budget') return 'budget';
        if (r2 === 'contradiction') {
          applyCell(puz, s, y, x, FILLED);
          const r = propagate(puz, s, [y, puz.h + x], deadline);
          if (r === 'solved') return 'solved';
          if (r === 'contradiction') return 'contradiction';
          if (r === 'budget') return 'budget';
          forcedAny = true;
          continue;
        }
      }
    }
  }
  return s.u === 0 ? 'solved' : 'stalled';
}

// Solve one puzzle within `deadline` work units. Returns {grid, solved,
// nodes, budgetHit}. `grid` is always a full-size assignment (unknowns are
// UNKNOWN); the caller renders unknowns as '.'.
function solvePuzzle(puz, deadline) {
  const state = makeState(puz);
  const allLines = [];
  for (let l = 0; l < puz.h + puz.w; l++) allLines.push(l);
  const capLeft = deadline - workSpent;
  const st0 = propagate(puz, state, allLines, deadline);
  if (st0 === 'solved') return { grid: state.g, solved: true, nodes: 0, budgetHit: false };
  if (st0 === 'contradiction' || st0 === 'budget') {
    return { grid: state.g, solved: false, nodes: 0, budgetHit: st0 === 'budget' };
  }
  // Probe before searching: it gets three quarters of the remaining budget,
  // the rest stays for the DFS. Probing is usually far cheaper than its
  // allowance, but on puzzles where it is the workhorse (a full probing
  // pass can cost >100k units yet collapse the puzzle), a small allowance
  // would cut it short and leave the DFS to thrash.
  const probeDeadline = Math.min(deadline, workSpent + Math.floor((capLeft * 3) / 4));
  const stp = probe(puz, state, probeDeadline);
  if (stp === 'solved') return { grid: state.g, solved: true, nodes: 0, budgetHit: false };
  if (stp === 'contradiction') return { grid: state.g, solved: false, nodes: 0, budgetHit: false };
  // stp 'budget' just means probing ran out of its allowance; continue to DFS.
  const fallback = state.g;
  let nodes = 0;
  const stack = [{ s: state, seeds: [] }];
  while (stack.length > 0) {
    const task = stack.pop();
    nodes++;
    const st = propagate(puz, task.s, task.seeds, deadline);
    if (st === 'solved') return { grid: task.s.g, solved: true, nodes, budgetHit: false };
    if (st === 'contradiction') continue;
    if (st === 'budget') return { grid: fallback, solved: false, nodes, budgetHit: true };
    const choice = chooseBranch(puz, task.s);
    if (choice === null) return { grid: fallback, solved: false, nodes, budgetHit: false };
    if (choice.kind === 'placements') {
      const pls = enumPlacements(choice.clues, choice.known, choice.n, ENUM_LIMIT + 1);
      for (let pi = pls.length - 1; pi >= 0; pi--) {
        const ns = cloneState(task.s);
        const seeds = applyPlacement(puz, ns, choice.lineId, pls[pi]);
        if (seeds !== null) stack.push({ s: ns, seeds });
      }
    } else {
      for (let k = choice.order.length - 1; k >= 0; k--) {
        const ns = cloneState(task.s);
        const seeds = applyCell(puz, ns, choice.lineId, choice.cell, choice.order[k]);
        stack.push({ s: ns, seeds });
      }
    }
    if (workSpent >= deadline) return { grid: fallback, solved: false, nodes, budgetHit: true };
  }
  return { grid: fallback, solved: false, nodes, budgetHit: false };
}

function gridText(grid, w, h) {
  const lines = [];
  for (let y = 0; y < h; y++) {
    let row = '';
    for (let x = 0; x < w; x++) row += grid[y * w + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort().filter((d) => /^i\d{3}$/.test(d));
  const puzzles = ids.map((id) => makePuzzle(id, parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'))));
  // Global ceiling: sum of tier caps. Later puzzles may borrow unspent
  // budget: each puzzle may use up to 2x its tier cap, but only while at
  // least half of the later puzzles' caps remain reserved for them; the
  // last puzzle may use everything that is left.
  const caps = puzzles.map((p) => tierCap(p));
  const totalCap = caps.reduce((a, b) => a + b, 0);
  for (let pi = 0; pi < puzzles.length; pi++) {
    const puz = puzzles[pi];
    const spentBefore = workSpent;
    let laterReserve = 0;
    for (let pj = pi + 1; pj < puzzles.length; pj++) laterReserve += caps[pj];
    let cap;
    if (pi === puzzles.length - 1) {
      cap = totalCap - workSpent;
    } else {
      cap = Math.min(2 * caps[pi], Math.max(0, totalCap - workSpent - Math.floor(laterReserve / 2)));
    }
    if (cap < 0) cap = 0;
    const deadline = workSpent + cap;
    let res;
    try {
      res = solvePuzzle(puz, deadline);
    } catch (e) {
      // Never leave an instance unanswered: fall back to an empty grid.
      console.error(puz.id + ' error: ' + (e && e.message ? e.message : String(e)));
      res = { grid: new Int8Array(puz.w * puz.h), solved: false, nodes: 0, budgetHit: false };
    }
    console.error(
      puz.id + ' ' + puz.w + 'x' + puz.h + ' solved=' + (res.solved ? 1 : 0) +
      ' units=' + (workSpent - spentBefore) + ' nodes=' + res.nodes +
      ' budgetHit=' + (res.budgetHit ? 1 : 0),
    );
    mkdirSync(join(O, puz.id), { recursive: true });
    writeFileSync(join(O, puz.id, 'solution.txt'), gridText(res.grid, puz.w, puz.h));
  }
  console.error('total units=' + workSpent + ' totalCap=' + totalCap);
}

main();
