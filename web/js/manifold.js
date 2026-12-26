// Stage 1: watertight remeshing, a port of foam's manifold_old (Huang et al., "Robust Watertight Manifold Surface
// Generation"). Voxelize to at least `leaves` occupied cells, flood-fill the outside, extract the cells' outer faces,
// split the non-manifold corners, then pull the surface back onto the input.
// The octree is stored as a flat list of occupied cells per level; triangle/box tests and closest points run on `be`.
import { toSoup, bounds, isClosed } from "./geom.js";
import { NONE } from "./cpu.js";

const ITER = 20;

export async function manifold(mesh, leaves, be, project = true) {
  const soup = toSoup(mesh), grid = await voxelize(mesh, soup, leaves, be);
  const m = splitGrid(grid, extract(grid));
  if (project) await pull(m, soup, be);
  // one round of neighbour averaging, as in Process_Manifold
  const S = new Float64Array(m.V.length), w = new Float64Array(m.V.length / 3), { V, F } = m;
  for (let t = 0; t < F.length; t += 3) for (let k = 0; k < 3; k++) {
    const a = F[t + k], b = F[t + (k + 1) % 3];
    for (let j = 0; j < 3; j++) { S[a * 3 + j] += V[b * 3 + j]; S[b * 3 + j] += V[a * 3 + j]; }
    w[a]++; w[b]++;
  }
  for (let i = 0; i < V.length; i++) if (w[(i / 3) | 0]) V[i] = S[i] / w[(i / 3) | 0];
  const out = { V: Float64Array.from(V), F: Uint32Array.from(F) };
  if (!isClosed(out)) throw new Error("remeshing did not produce a closed surface");
  return out;
}

async function voxelize({ V, F }, soup, leaves, be) {
  const { lo, hi } = bounds(V), pad = lo.map((l, k) => (hi[k] - l) * 0.2), len = Math.max(...lo.map((l, k) => (hi[k] - l) * 1.4));
  const size = len + 0.01, org = lo.map((l, k) => l - pad[k] - (len - (hi[k] - l) * 1.4) / 2 - 0.005);
  let L = 0, cells = [[0, 0, 0]], faces = [Uint32Array.from({ length: F.length / 3 }, (_, i) => i)];
  while (cells.length < leaves && L < 8) {
    const n = cells.length, h = size / 2 ** (L + 1), boxes = new Float32Array(n * 32), kids = new Array(n * 8);
    let total = 0; for (const f of faces) total += f.length * 8;
    const pairs = new Uint32Array(total * 2);
    let at = 0;
    for (let c = 0; c < n; c++) for (let i = 0; i < 8; i++) {
      const id = kids[c * 8 + i] = [cells[c][0] * 2 + (i >> 2), cells[c][1] * 2 + ((i >> 1) & 1), cells[c][2] * 2 + (i & 1)];
      boxes.set([org[0] + (id[0] + 0.5) * h, org[1] + (id[1] + 0.5) * h, org[2] + (id[2] + 0.5) * h, h / 2], (c * 8 + i) * 4);
      for (const f of faces[c]) { pairs[at++] = f; pairs[at++] = c * 8 + i; }
    }
    const hit = await be.triBox(soup, boxes, pairs);
    const next = [], nf = [];
    for (let p = 0; p < total;) {
      const c = pairs[p * 2 + 1], list = [];
      for (; p < total && pairs[p * 2 + 1] === c; p++) if (hit[p]) list.push(pairs[p * 2]);
      if (list.length) { next.push(kids[c]); nf.push(list); }
    }
    cells = next; faces = nf; L++;
  }
  // flood fill the empty space from the boundary
  const D = 2 ** L, state = new Uint8Array(D * D * D), id = (x, y, z) => (x * D + y) * D + z; // 1 occupied, 2 outside
  for (const [x, y, z] of cells) state[id(x, y, z)] = 1;
  const st = [];
  const visit = (i) => { if (!state[i]) { state[i] = 2; st.push(i); } };
  for (let a = 0; a < D; a++) for (let b = 0; b < D; b++) for (const e of [0, D - 1]) { visit(id(e, a, b)); visit(id(a, e, b)); visit(id(a, b, e)); }
  while (st.length) {
    const i = st.pop(), z = i % D, y = ((i / D) | 0) % D, x = (i / D / D) | 0;
    if (x) visit(i - D * D); if (x < D - 1) visit(i + D * D);
    if (y) visit(i - D); if (y < D - 1) visit(i + D);
    if (z) visit(i - 1); if (z < D - 1) visit(i + 1);
  }
  const h = size / D;
  const exterior = (p) => {
    const c = [0, 1, 2].map((k) => (p[k] - org[k]) / h);
    if (c.some((x) => x < 0 || x > D)) return true;
    return state[id(...c.map((x) => Math.max(0, Math.ceil(x) - 1)))] === 2;
  };
  return { cells, faces, D, h, org, exterior, outside: (x, y, z) => x < 0 || y < 0 || z < 0 || x >= D || y >= D || z >= D || state[id(x, y, z)] === 2 };
}

const SIDES = [
  [[1, 0, 0], [[1, 0, 0], [1, 0, 1], [1, 1, 1], [1, 1, 0]]], [[0, 1, 0], [[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]]],
  [[0, 0, 1], [[0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 1]]], [[-1, 0, 0], [[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]]],
  [[0, -1, 0], [[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0]]], [[0, 0, -1], [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]]];
const B = 2 ** 11, gkey = (g) => ((g[0] + 4) * B + g[1] + 4) * B + g[2] + 4;

/** ConstructFace: quads between occupied and outside cells. Grid ids are doubled so edge midpoints have odd ids. */
function extract({ cells, faces, h, org, outside }) {
  const ids = new Map(), pos = [], info = [], near = [], quads = [];
  cells.forEach((c, i) => {
    for (const [d, corners] of SIDES) {
      if (!outside(c[0] + d[0], c[1] + d[1], c[2] + d[2])) continue;
      quads.push(corners.map((o) => {
        const g = [0, 1, 2].map((k) => (c[k] + o[k]) * 2), key = gkey(g);
        let v = ids.get(key);
        if (v === undefined) { v = pos.length; ids.set(key, v); pos.push(g.map((x, k) => org[k] + (x / 2) * h)); info.push(g); near.push(new Set()); }
        for (const f of faces[i]) near[v].add(f);
        return v;
      }));
    }
  });
  return { ids, pos, info, near, quads };
}

/** Split_Grid: triangulate, cutting away edges and corners shared by more than two faces. */
function splitGrid({ exterior }, { ids, pos, info, near, quads }) {
  const S = 2 ** 26, ekey = (a, b) => (a < b ? a * S + b : b * S + a), edges = new Map(), marked = new Set(), tri = [];
  for (const q of quads) for (let j = 0; j < 4; j++) { const k = ekey(q[j], q[(j + 1) % 4]); edges.set(k, (edges.get(k) || 0) + 1); }
  for (const [k, n] of edges) if (n > 2) { const b = k % S; marked.add((k - b) / S); marked.add(b); }
  const len = Math.hypot(...pos[quads[0][1]].map((x, k) => x - pos[quads[0][0]][k])), half = len / 2;
  const vert = (g, p, src) => {
    const key = gkey(g); let v = ids.get(key);
    if (v === undefined) { v = pos.length; ids.set(key, v); info.push(g); pos.push(p); near.push(new Set(near[src])); }
    return v;
  };
  for (const q of quads) {
    const t = q.findIndex((v) => marked.has(v));
    if (t < 0) { tri.push([q[0], q[2], q[1]], [q[0], q[3], q[2]]); continue; }
    const [a, b, c, d] = [0, 1, 2, 3].map((j) => q[(t + j) % 4]), fb = marked.has(b), fc = marked.has(c), fd = marked.has(d);
    const mid = (x, y, src) => vert(info[x].map((g, k) => (g + info[y][k]) / 2), pos[x].map((p, k) => (p + pos[y][k]) / 2), src);
    const m1 = mid(a, b, a), m2 = mid(a, d, a), m4 = fb || fc ? mid(b, c, fb ? b : c) : -1, m3 = fc || fd ? mid(c, d, fc ? c : d) : -1;
    if (!fb && !fc && !fd) tri.push([m1, c, b], [m2, c, m1], [d, c, m2]);
    else if (!fb && !fc) tri.push([m1, m2, m3], [m1, m3, c], [m1, c, b]);
    else if (!fb && !fd) tri.push([m1, m4, b], [m1, m2, m4], [m2, d, m3], [m2, m3, m4]);
    else if (!fb) tri.push([m1, m4, b], [m1, m2, m4], [m2, m3, m4]);
    else if (!fc && !fd) tri.push([m1, m2, m4], [m4, m2, d], [m4, d, c]);
    else if (!fc) tri.push([m1, m2, m4], [m4, m2, m3], [m4, m3, c]);
    else if (!fd) tri.push([m1, m2, m4], [m2, m3, m4], [m2, d, m3]);
    else tri.push([m1, m2, m3], [m1, m3, m4]);
  }
  for (const v of [...marked].sort((a, b) => a - b)) {
    const p = pos[v];
    for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) {
      if (!exterior([p[0] + x * half, p[1] + y * half, p[2] + z * half])) continue;
      const d = [x, y, z], id = d.map((s, k) => vert(info[v].map((g, j) => g + (j === k ? s : 0)), p.map((c, j) => c + (j === k ? s * half : 0)), v));
      tri.push(x * y * z < 0 ? [id[0], id[2], id[1]] : id); // wind outwards
    }
  }
  // duplicate the vertices and midpoints that two sheets of surface still share
  const n = pos.length, odd = [], even = [], uses = new Map();
  for (let i = 0; i < n; i++) if (info[i].some((g) => g & 1)) { odd.push(i); uses.set(i, []); }
  for (let i = 0; i < n; i++) {
    if (info[i].some((g) => g & 1)) continue;
    if ([-2, 2].every((s) => [0, 1, 2].every((k) => { const y = ids.get(gkey(info[i].map((g, j) => g + (j === k ? s : 0)))); return y !== undefined && edges.has(ekey(i, y)); }))) { even.push(i); uses.set(i, []); }
  }
  tri.forEach((t, i) => t.forEach((v, j) => uses.get(v)?.push([i, j])));
  const separate = (v, dir, off) => {
    for (const [i, j] of uses.get(v)) { const o = pos[tri[i][(j + 1) % 3]], p = pos[v]; if ((o[0] - p[0]) * dir[0] + (o[1] - p[1]) * dir[1] + (o[2] - p[2]) * dir[2] < 0) tri[i][j] = pos.length; }
    pos[v] = pos[v].map((x, k) => x + dir[k] * off); near.push(new Set(near[v])); pos.push(pos[v].map((x, k) => x - 2 * dir[k] * off));
  };
  const norm = (v) => { const l = Math.hypot(...v) || 1; return v.map((x) => x / l); };
  for (const v of even) {
    let dir = [0, 0, 0], count = 0;
    for (let j = 0; j < 8; j++) { const d = norm([j & 4 ? 1 : -1, j & 2 ? 1 : -1, j & 1 ? 1 : -1]); if (!exterior(pos[v].map((x, k) => x + d[k] * len * 0.5))) { dir = d; count++; } }
    if (count <= 2) separate(v, dir, len / 2);
  }
  for (const v of odd) {
    const k = info[v].findIndex((g) => g & 1), at = (s) => ids.get(gkey(info[v].map((g, j) => g + (j === k ? s : 0)))), x = at(-1), y = at(1);
    if (x === undefined || y === undefined || !((edges.get(ekey(x, y)) || 0) > 2)) continue;
    const e = pos[Math.min(x, y)].map((p, j) => p - pos[Math.max(x, y)][j]), l = Math.hypot(...e), u = e.map((c) => c / l), s = (u[0] + u[1] + u[2]) * l * 0.5;
    let d = u.map((c) => l * 0.5 - s * c);
    if (exterior(pos[v].map((p, j) => p + d[j])) === false) d = [u[1] * d[2] - u[2] * d[1], u[2] * d[0] - u[0] * d[2], u[0] * d[1] - u[1] * d[0]];
    separate(v, norm(d), l / 2);
  }
  const used = new Int32Array(pos.length).fill(-1), V = [], N = [];
  for (const t of tri) for (const v of t) used[v] = 0;
  for (let i = 0; i < pos.length; i++) if (used[i] === 0) { used[i] = N.length; V.push(...pos[i]); N.push([...near[i]].sort((a, b) => a - b)); }
  return { V, F: tri.flat().map((v) => used[v]), near: N };
}

/** Project_Manifold: walk vertices to the input surface in small steps that never fold a triangle. */
async function pull({ V, F, near }, soup, be) {
  const n = V.length / 3, nF = F.length / 3, around = Array.from({ length: n }, () => []), fn = new Float64Array(F.length), done = new Uint8Array(n);
  for (let i = 0; i < F.length; i++) around[F[i]].push((i / 3) | 0);
  const P = (v) => [V[v * 3], V[v * 3 + 1], V[v * 3 + 2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], len3 = (a) => Math.sqrt(dot(a, a)), nrm = (a) => { const l = len3(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  const normal = (f) => { const a = P(F[f * 3]), u = sub(P(F[f * 3 + 1]), a), w = sub(P(F[f * 3 + 2]), a); fn.set(nrm([u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]), f * 3); };
  const N = (f) => [fn[f * 3], fn[f * 3 + 1], fn[f * 3 + 2]];
  const len = Math.min(len3(sub(P(F[1]), P(F[0]))), len3(sub(P(F[2]), P(F[0]))));
  const limit = (v, dir, step) => { // keep v from crossing the opposite edge of any of its triangles
    let cut = false;
    for (const f of around[v]) {
      let t = 0; while (F[f * 3 + t] !== v) t++;
      const a = P(F[f * 3 + (t + 1) % 3]), d = nrm(sub(P(F[f * 3 + (t + 2) % 3]), a)), p = P(v), s = dot(sub(p, a), d);
      const h = [a[0] + s * d[0] - p[0], a[1] + s * d[1] - p[1], a[2] + s * d[2] - p[2]], hl = len3(h), hs = (dot(h, dir) / hl) * step;
      if (hs > hl * 0.7) { step *= (hl * 0.7) / hs; cut = true; }
    }
    return [step, cut];
  };
  const ranges = new Uint32Array(n * 2), list = [];
  near.forEach((l, i) => { ranges[i * 2] = list.length; ranges[i * 2 + 1] = l.length; for (const f of l) list.push(f); });
  const flat = Uint32Array.from(list);

  for (let it = 0; it < ITER; it++) {
    for (let f = 0; f < nF; f++) normal(f);
    // a vertex only moves on its own turn, so every closest point can be found up front in one batch
    const C = await be.nearest(V, ranges, flat, soup), Cid = new Uint32Array(C.buffer, C.byteOffset, C.length);
    const bad = [], badIdx = new Int32Array(n).fill(-1), reject = (v) => { badIdx[v] = bad.length; bad.push(v); };
    for (let v = 0; v < n; v++) {
      if (done[v]) continue;
      const p = P(v), t = Cid[v * 4 + 3] * 9;
      let ok = Cid[v * 4 + 3] !== NONE, c = [C[v * 4], C[v * 4 + 1], C[v * 4 + 2]];
      if (ok) {
        const u = [soup[t + 3] - soup[t], soup[t + 4] - soup[t + 1], soup[t + 5] - soup[t + 2]], w = [soup[t + 6] - soup[t], soup[t + 7] - soup[t + 1], soup[t + 8] - soup[t + 2]];
        let tn = nrm([u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]);
        const s = dot(tn, sub(p, c)) < 0 ? -5e-4 : 5e-4;
        c = [c[0] + tn[0] * s, c[1] + tn[1] * s, c[2] + tn[2] * s];
      }
      let dir = sub(c, p); const orig = len3(dir); dir = dir.map((x) => x / (orig || 1));
      let vn = [0, 0, 0]; for (const f of around[v]) { vn[0] += fn[f * 3]; vn[1] += fn[f * 3 + 1]; vn[2] += fn[f * 3 + 2]; } vn = nrm(vn);
      if (ok) {
        const convex = around[v].every((f) => [0, 1, 2].every((k) => dot(sub(P(F[f * 3 + k]), p), vn) <= 0));
        ok = convex ? around[v].every((f) => dot(N(f), dir) <= 0) : around[v].some((f) => dot(N(f), dir) < 0);
      }
      if (!ok) { reject(v); continue; }
      const [step, cut] = limit(v, dir, Math.min(orig, (2 / ITER) * len));
      if (cut) reject(v);
      if (Math.abs(step - orig) < 1e-6) { for (let k = 0; k < 3; k++) V[v * 3 + k] = c[k] + len * vn[k]; done[v] = 1; }
      else for (let k = 0; k < 3; k++) V[v * 3 + k] += step * dir[k];
      for (const f of around[v]) normal(f);
    }
    // vertices that could not move are relaxed towards their settled neighbours, outermost first
    const color = new Int32Array(bad.length).fill(-1);
    for (let i = 0, c = 0; i < bad.length; i++, c++) {
      if (color[i] !== -1) continue;
      color[i] = c; const queue = [i];
      for (let q = 0; q < queue.length; q++) for (const f of around[bad[queue[q]]]) for (let k = 0; k < 3; k++) { const j = badIdx[F[f * 3 + k]]; if (j !== -1 && color[j] === -1) { color[j] = c; queue.push(j); } }
      for (let q = queue.length - 1; q >= 0; q--) {
        const v = bad[queue[q]], m = [0, 0, 0]; let cnt = 0;
        for (const f of around[v]) for (let k = 0; k < 3; k++) { const o = F[f * 3 + k], j = badIdx[o]; if (j === -1 || color[j] === -1) { m[0] += V[o * 3]; m[1] += V[o * 3 + 1]; m[2] += V[o * 3 + 2]; cnt++; } }
        color[queue[q]] = -1;
        if (!cnt) continue;
        let dir = sub(m.map((x) => x / cnt), P(v)); const l = len3(dir); if (!l) continue;
        dir = dir.map((x) => x / l);
        const [s] = limit(v, dir, l);
        for (let k = 0; k < 3; k++) V[v * 3 + k] += dir[k] * s;
      }
      for (const q of queue) color[q] = c;
    }
  }
}
