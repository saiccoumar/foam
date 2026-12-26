// Stage 3: a parallel medial sphere tree.
//
// Bradshaw & O'Sullivan's construction (medial balls -> expand to cover -> refit -> recurse per child) rebuilt so that every
// step is a wide batch, with the medial axis found by Protosphere's prototypes (Teuber et al.) instead of a Voronoi diagram:
//   medial()    grid-confined prototypes converge to medial balls together. Refinement seeds a prototype at every badly
//               covered surface point at once, where Bradshaw inserts one Voronoi site per iteration.
//   expand()    his EXPAND grows all medial balls by a stand-off and greedily covers the surface, searching the stand-off
//               serially, one tree node at a time. Here 32 stand-offs x all nodes of a level run together (be.cover).
//   refit()     a batched pattern search on his error metric replaces the per-sphere simplex. Several different covers of each node
//               are refitted side by side and the best is kept.
//   seal()      sample points alone do not guarantee coverage, so whole triangles are checked and spheres grown to fit.
// Works in a frame where the mesh's longest side is 1.
import { miniball } from "./geom.js";
import { LANES, NONE } from "./cpu.js";

export async function sphereTree(cover, box, o, be) {
  const { P, N } = cover, nP = P.length / 3, all = Uint32Array.from({ length: nP }, (_, i) => i);
  const root = miniball(P), levels = [[root]];
  if (o.branch <= 1) { for (let l = 1; l <= o.depth; l++) levels.push([root]); return { levels, medial: 0 }; }
  const balls = await medial(P, N, box, o, be);
  let nodes = [{ ball: root, idx: all }];
  for (let l = 1; l <= o.depth; l++) {
    const err = await evaluate(nodes.map((n) => n.ball), be), open = nodes.filter((n, i) => { n.kids = null; return err[i] > 1e-4 && n.idx.length > 1; });
    // nodes are independent, so wide levels run in batches that stay within WebGPU's buffer and dispatch limits
    const batch = Math.max(1, Math.min(Math.floor(36000 / (o.restarts * o.branch)), Math.floor(1e6 / (o.restarts * 769))));
    for (let i = 0; i < open.length; i += batch) {
      const some = open.slice(i, i + batch), trials = await expand(some, P, balls, o, be);
      await refit(some, trials, P, o, be);
    }
    const next = [];
    for (const n of nodes) {
      if (!n.kids) { next.push(n); continue; } // already exact: carry the sphere down
      const kids = n.kids.map((ball) => ({ ball, idx: [] }));
      for (const i of n.idx) kids[nearestBall(P, i, n.kids)].idx.push(i);
      next.push(...kids.filter((k) => k.idx.length));
    }
    nodes = next;
    levels.push(nodes.map((n) => n.ball));
  }
  return { levels, medial: balls.length / 4 };
}

const nearestBall = (P, i, B) => {
  let b = Infinity, bi = 0;
  for (let j = 0; j < B.length; j++) { const d = Math.hypot(P[i * 3] - B[j][0], P[i * 3 + 1] - B[j][1], P[i * 3 + 2] - B[j][2]) - B[j][3]; if (d < b) { b = d; bi = j; } }
  return bi;
};

/** Error of each sphere: how far it sticks out of the mesh, by spheretree's sphere-sample test. */
export async function evaluate(B, be) {
  const r = await be.cpu.fit(Float32Array.from(B.flat()), new Uint32Array(B.length).fill(NONE), new Float32Array(4), new Uint32Array(2));
  return B.map((_, i) => r[i * 2 + 1]);
}

// ---------------------------------------------------------------- medial balls
async function medial(P, N, { lo, hi }, o, be) {
  const h = Math.max(...lo.map((l, k) => hi[k] - l)) / o.grid, S = [];
  const n = lo.map((l, k) => Math.max(1, Math.ceil((hi[k] - l) / h)));
  for (let x = 0; x < n[0]; x++) for (let y = 0; y < n[1]; y++) for (let z = 0; z < n[2]; z++)
    S.push(...[x, y, z].map((c, k) => (lo[k] + hi[k]) / 2 + (c + 0.5 - n[k] / 2) * h), h / 2);
  // starting just inside the surface finds the medial ball touching that point, however thin the part is there
  const seed = (i) => [P[i * 3] - 2e-3 * N[i * 3], P[i * 3 + 1] - 2e-3 * N[i * 3 + 1], P[i * 3 + 2] - 2e-3 * N[i * 3 + 2], 0];
  const nP = P.length / 3, step = Math.max(1, Math.floor(nP / o.seeds));
  for (let i = 0; i < nP; i += step) S.push(...seed(i));
  let balls = thin([], await be.converge(S, o.converge));
  for (let r = 0; r < o.refine; r++) {
    const gap = gaps(P, balls), bad = []; for (let i = 0; i < nP; i++) if (gap[i] > 5e-3) bad.push(i);
    if (!bad.length) break;
    bad.sort((a, b) => gap[b] - gap[a] || a - b);
    const next = thin(balls, await be.converge(bad.slice(0, o.seeds).flatMap(seed), o.converge));
    if (next.length === balls.length) break;
    balls = next;
  }
  if (!balls.length) balls = Float32Array.from(miniball(P)); // degenerate input: no interior was found
  return balls;
}

/** How far each point lies outside its best ball. */
function gaps(P, B) {
  const g = new Float32Array(P.length / 3).fill(Infinity);
  for (let j = 0; j < B.length; j += 4) for (let i = 0; i < g.length; i++) {
    const x = P[i * 3] - B[j], y = P[i * 3 + 1] - B[j + 1], z = P[i * 3 + 2] - B[j + 2], r = g[i] + B[j + 3];
    const d = x * x + y * y + z * z; if (r > 0 && d < r * r) g[i] = Math.sqrt(d) - B[j + 3];
  }
  return g;
}

/** Merge new balls into the set, largest first, skipping ones a kept ball already represents. */
function thin(old, extra) {
  const B = [];
  for (const A of [old, extra]) for (let i = 0; i < A.length; i += 4) if (A[i + 3] > 1e-4) B.push([A[i], A[i + 1], A[i + 2], A[i + 3]]);
  B.sort((a, b) => b[3] - a[3]);
  const keep = [];
  for (const b of B) {
    if (keep.length >= 1500) break;
    if (!keep.some((k) => { const d = Math.hypot(b[0] - k[0], b[1] - k[1], b[2] - k[2]); return d < 0.1 * k[3] || d + b[3] < 1.02 * k[3]; })) keep.push(b);
  }
  return Float32Array.from(keep.flat());
}

const withGroup = (P, idx, group) => {
  const n = idx ? idx.length : P.length / 3, A = new Float32Array(n * 4), U = new Uint32Array(A.buffer);
  for (let i = 0; i < n; i++) { const s = (idx ? idx[i] : i) * 3; A[i * 4] = P[s]; A[i * 4 + 1] = P[s + 1]; A[i * 4 + 2] = P[s + 2]; U[i * 4 + 3] = group ? group[i] : 0; }
  return A;
};

// ---------------------------------------------------------------- expand
/** Cover each node `restarts` times, each time from a different part of the medial balls. Returns the distinct covers. */
async function expand(nodes, P, balls, { branch: K, restarts }, be) {
  const idx = [], group = [], jobs = [], info = [], cand = [], range = [];
  nodes.forEach((n, i) => {
    const b = miniball(P, n.idx), near = [];
    for (let j = 0; j < balls.length; j += 4) if (Math.hypot(balls[j] - b[0], balls[j + 1] - b[1], balls[j + 2] - b[2]) < b[3] + balls[j + 3]) near.push(j);
    for (let r = 0; r < restarts; r++) {
      const own = [], step = Math.max(1, near.length / 768), p = idx.length;
      for (let j = 0; j < near.length; j += step) { const s = near[Math.floor(j)]; if (!r || hash(s * 31 + r) < 0.5) own.push(balls[s], balls[s + 1], balls[s + 2], balls[s + 3]); }
      own.push(b[0], b[1], b[2], 0); // always a feasible single-sphere answer
      for (const q of n.idx) { idx.push(q); group.push(jobs.length); }
      info.push(p, n.idx.length, cand.length / 4, own.length / 4);
      for (const v of own) cand.push(v);
      range.push(0, (2.02 * b[3] + 1e-6) / LANES);
      jobs.push({ node: i, best: null });
    }
  });
  const Q = withGroup(P, idx, group), C = Float32Array.from(cand), I = Uint32Array.from(info);
  for (let round = 0; round < 3; round++) { // each round narrows the stand-off interval 32-fold
    const { chosen, unc } = await be.cover(Q, I, C, Float32Array.from(range), K);
    jobs.forEach((n, i) => {
      let left = 0; for (let p = I[i * 4], e = p + I[i * 4 + 1]; p < e; p++) left |= unc[p];
      const t = [...Array(LANES).keys()].find((l) => !((left >>> l) & 1)), step = range[i * 2 + 1];
      if (t !== undefined) {
        const e = range[i * 2] + (t + 1) * step;
        n.best = [];
        for (let k = 0; k < K; k++) { const c = chosen[(i * LANES + t) * K + k]; if (!c) break; n.best.push([C[c * 4 - 4], C[c * 4 - 3], C[c * 4 - 2], C[c * 4 - 1] + e]); }
        range[i * 2] = e - step;
      } else range[i * 2] += 31 * step; // greedy cover is not monotonic; keep the last success and look just below it
      range[i * 2 + 1] = step / LANES;
    });
  }
  return jobs;
}
const hash = (x) => { x = Math.imul(x ^ (x >>> 15), 0x2c1b3c6d); x = Math.imul(x ^ (x >>> 12), 0x297a2d39); return ((x ^ (x >>> 15)) >>> 0) / 4294967296; };

// ---------------------------------------------------------------- refit
async function refit(nodes, jobs, P, o, be) {
  const idx = [], group = [], info = [], balls = [];
  jobs.forEach((j, i) => { const n = nodes[j.node]; info.push(idx.length, n.idx.length, balls.length / 4, j.best.length); for (const p of n.idx) { idx.push(p); group.push(i); } balls.push(...j.best.flat()); });
  const nB = balls.length / 4, R = await be.refit(withGroup(P, idx, group), Uint32Array.from(info), Float32Array.from(balls), o.refit, o.search);
  for (const n of nodes) n.score = [Infinity, Infinity];
  for (let it = 0; it < o.refit; it++) jobs.forEach((j, i) => {
    const n = nodes[j.node], set = [], s = [0, 0];
    for (let b = info[i * 4 + 2], e = b + info[i * 4 + 3]; b < e; b++) { const q = (it * nB + b) * 8; if (R[q + 5]) { set.push([R[q], R[q + 1], R[q + 2], R[q + 3] * (1 + 1e-6)]); s[0] = Math.max(s[0], R[q + 4]); s[1] += R[q + 4]; } }
    if (s[0] < n.score[0] - 1e-6 || (s[0] < n.score[0] + 1e-6 && s[1] < n.score[1])) { n.score = s; n.kids = set; }
  });
  for (const n of nodes) n.kids = dropRedundant(n.kids, n.idx, P);
}

/** RELargest: greedily keep the spheres that cover most, dropping any that end up covering nothing new. */
function dropRedundant(B, idx, P) {
  let left = Array.from(idx); const keep = [], rest = new Set(B);
  while (left.length && rest.size) {
    let best = null, un = left;
    for (const b of rest) { const u = left.filter((i) => Math.hypot(P[i * 3] - b[0], P[i * 3 + 1] - b[1], P[i * 3 + 2] - b[2]) > b[3] * (1 + 1e-5)); if (u.length < un.length) { un = u; best = b; } }
    if (!best) break;
    keep.push(best); rest.delete(best); left = un;
  }
  return left.length ? B : keep;
}

// ---------------------------------------------------------------- seal
/** Grow spheres until every triangle of the soup lies inside their union: each piece ends up whole inside one sphere. */
export function seal(B, soup, tol) {
  let last = 0;
  const inside = (b, T) => { for (let k = 0; k < 9; k += 3) { const x = T[k] - b[0], y = T[k + 1] - b[1], z = T[k + 2] - b[2]; if (x * x + y * y + z * z > b[3] * b[3]) return false; } return true; };
  const open = [], visit = (T, grow) => {
    if (inside(B[last], T)) return;
    for (let j = 0; j < B.length; j++) if (inside(B[j], T)) { last = j; return; }
    const e = Math.max(Math.hypot(T[0] - T[3], T[1] - T[4], T[2] - T[5]), Math.hypot(T[3] - T[6], T[4] - T[7], T[5] - T[8]), Math.hypot(T[6] - T[0], T[7] - T[1], T[8] - T[2]));
    if (e < tol) {
      if (!grow) { open.push(T); return; }
      let b = Infinity, bi = 0, br = 0;
      B.forEach((s, j) => { let r = 0; for (let k = 0; k < 9; k += 3) r = Math.max(r, Math.hypot(T[k] - s[0], T[k + 1] - s[1], T[k + 2] - s[2])); if (r - s[3] < b) { b = r - s[3]; bi = j; br = r; } });
      B[bi][3] = br * (1 + 1e-9); last = bi; return;
    }
    const a = T.slice(0, 3), b = T.slice(3, 6), c = T.slice(6, 9), m = (p, q) => [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2], ab = m(a, b), bc = m(b, c), ca = m(c, a);
    visit([...a, ...ab, ...ca], grow); visit([...b, ...bc, ...ab], grow); visit([...c, ...ca, ...bc], grow); visit([...ab, ...bc, ...ca], grow);
  };
  for (let t = 0; t < soup.length; t += 9) visit(Array.from(soup.subarray(t, t + 9)), false);
  for (const T of open) visit(T, true);
  return open.length;
}
