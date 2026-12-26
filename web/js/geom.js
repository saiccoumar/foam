// Mesh basics shared by every stage: welding, validity, volume, enclosing ball, BVH, surface sampling.
// Meshes are { V: Float64Array xyz.., F: Uint32Array abc.. }.

export function bounds(V) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < V.length; i += 3)
    for (let k = 0; k < 3; k++) { const x = V[i + k]; if (x < lo[k]) lo[k] = x; if (x > hi[k]) hi[k] = x; }
  return { lo, hi };
}

/** Triangle soup (9 floats per triangle) -> indexed mesh. Merges coincident vertices, drops collapsed triangles. */
export function weld(soup) {
  const { lo, hi } = bounds(soup);
  const ext = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) || 1;
  const q = 1e6 / ext, map = new Map(), V = [], F = [];
  const id = (i) => {
    const x = soup[i], y = soup[i + 1], z = soup[i + 2];
    const key = `${Math.round((x - lo[0]) * q)},${Math.round((y - lo[1]) * q)},${Math.round((z - lo[2]) * q)}`;
    let v = map.get(key);
    if (v === undefined) { v = V.length / 3; map.set(key, v); V.push(x, y, z); }
    return v;
  };
  for (let t = 0; t + 8 < soup.length; t += 9) {
    const a = id(t), b = id(t + 3), c = id(t + 6);
    if (a !== b && b !== c && c !== a) F.push(a, b, c);
  }
  return { V: Float64Array.from(V), F: Uint32Array.from(F) };
}

export function toSoup({ V, F }) {
  const s = new Float64Array(F.length * 3);
  for (let i = 0; i < F.length; i++) for (let k = 0; k < 3; k++) s[i * 3 + k] = V[F[i] * 3 + k];
  return s;
}

export function volume({ V, F }) {
  let v = 0;
  for (let t = 0; t < F.length; t += 3) {
    const a = F[t] * 3, b = F[t + 1] * 3, c = F[t + 2] * 3;
    v += V[a] * (V[b + 1] * V[c + 2] - V[b + 2] * V[c + 1])
       - V[a + 1] * (V[b] * V[c + 2] - V[b + 2] * V[c])
       + V[a + 2] * (V[b] * V[c + 1] - V[b + 1] * V[c]);
  }
  return v / 6;
}

/** spheretree's -verify: closed, with exactly two oppositely wound triangles on every edge. */
export function isClosed({ V, F }) {
  if (F.length < 12) return false;
  const n = V.length / 3, seen = new Set();
  for (let t = 0; t < F.length; t += 3)
    for (let k = 0; k < 3; k++) {
      const key = F[t + k] * n + F[t + (k + 1) % 3];
      if (seen.has(key)) return false;
      seen.add(key);
    }
  for (const key of seen) { const b = key % n, a = (key - b) / n; if (!seen.has(b * n + a)) return false; }
  return true;
}

export function flip({ V, F }) {
  const G = F.slice();
  for (let t = 0; t < G.length; t += 3) { const x = G[t + 1]; G[t + 1] = G[t + 2]; G[t + 2] = x; }
  return { V, F: G };
}

// ---------------------------------------------------------------- minimum enclosing ball (Welzl, move-to-front)
export function miniball(P, idx = null) {
  const n = idx ? idx.length : P.length / 3;
  if (!n) return [0, 0, 0, 0];
  const L = Array.from({ length: n }, (_, i) => (idx ? idx[i] : i) * 3);
  let seed = 1;
  for (let i = n - 1; i > 0; i--) { seed = (seed * 48271) % 2147483647; const j = seed % (i + 1); [L[i], L[j]] = [L[j], L[i]]; }
  const ball = (B) => {
    if (!B.length) return [0, 0, 0, -1];
    const o = B[0], m = B.length - 1, A = [], y = [];
    const e = B.slice(1).map((b) => [P[b] - P[o], P[b + 1] - P[o + 1], P[b + 2] - P[o + 2]]);
    const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    for (let i = 0; i < m; i++) { A.push(e.map((v) => 2 * dot(e[i], v))); y.push(dot(e[i], e[i])); }
    for (let c = 0; c < m; c++) {
      let p = c;
      for (let r = c + 1; r < m; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      if (Math.abs(A[p][c]) < 1e-18) return null;
      [A[c], A[p]] = [A[p], A[c]]; [y[c], y[p]] = [y[p], y[c]];
      for (let r = 0; r < m; r++) if (r !== c) {
        const f = A[r][c] / A[c][c];
        for (let k = c; k < m; k++) A[r][k] -= f * A[c][k];
        y[r] -= f * y[c];
      }
    }
    const c = [0, 0, 0];
    for (let i = 0; i < m; i++) { const l = y[i] / A[i][i]; for (let k = 0; k < 3; k++) c[k] += l * e[i][k]; }
    return [P[o] + c[0], P[o + 1] + c[1], P[o + 2] + c[2], dot(c, c)];
  };
  const mtf = (end, B) => {
    let b = ball(B);
    if (!b || B.length === 4) return b;
    for (let i = 0; i < end; i++) {
      const p = L[i], dx = P[p] - b[0], dy = P[p + 1] - b[1], dz = P[p + 2] - b[2];
      if (dx * dx + dy * dy + dz * dz > b[3] * (1 + 1e-10) + 1e-18) {
        const nb = mtf(i, [...B, p]);
        if (nb) { b = nb; L.copyWithin(1, 0, i); L[0] = p; }
      }
    }
    return b;
  };
  const b = mtf(n, []);
  let r2 = 0; // recompute so the ball really holds every point
  for (const p of L) r2 = Math.max(r2, (P[p] - b[0]) ** 2 + (P[p + 1] - b[1]) ** 2 + (P[p + 2] - b[2]) ** 2);
  return [b[0], b[1], b[2], Math.sqrt(r2)];
}

// ---------------------------------------------------------------- BVH with signed closest-point queries
// The same flat arrays feed the CPU query below and the WGSL one in gpu.js.
//   nodes: 8 words each: min.xyz, left-or-first (u32), max.xyz, count (u32, 0 = inner)
//   tris:  40 floats each: a, b, c, then the pseudonormals of face, a, b, c, ab, bc, ca (vec4 stride)
const LEAF = 4;

export function buildBvh({ V, F }) {
  const T = F.length / 3, cen = new Float64Array(T * 3), order = new Uint32Array(T);
  for (let t = 0; t < T; t++) {
    order[t] = t;
    for (let k = 0; k < 3; k++) cen[t * 3 + k] = (V[F[t * 3] * 3 + k] + V[F[t * 3 + 1] * 3 + k] + V[F[t * 3 + 2] * 3 + k]) / 3;
  }
  const nodes = new Float32Array(Math.max(1, 2 * T) * 8), nodesU = new Uint32Array(nodes.buffer);
  let used = 1;
  const build = (n, s, e) => {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], cl = lo.slice(), ch = hi.slice();
    for (let i = s; i < e; i++) for (let k = 0; k < 3; k++) {
      const c = cen[order[i] * 3 + k]; if (c < cl[k]) cl[k] = c; if (c > ch[k]) ch[k] = c;
      for (let j = 0; j < 3; j++) { const x = Math.fround(V[F[order[i] * 3 + j] * 3 + k]); if (x < lo[k]) lo[k] = x; if (x > hi[k]) hi[k] = x; }
    }
    nodes.set(lo, n * 8); nodes.set(hi, n * 8 + 4);
    if (e - s <= LEAF) { nodesU[n * 8 + 3] = s; nodesU[n * 8 + 7] = e - s; return; }
    let ax = 0; for (let k = 1; k < 3; k++) if (ch[k] - cl[k] > ch[ax] - cl[ax]) ax = k;
    const mid = (s + e) >> 1;
    order.subarray(s, e).sort((a, b) => cen[a * 3 + ax] - cen[b * 3 + ax] || a - b);
    const l = used; used += 2;
    nodesU[n * 8 + 3] = l; nodesU[n * 8 + 7] = 0;
    build(l, s, mid); build(l + 1, mid, e);
  };
  build(0, 0, T);

  // angle-weighted pseudonormals (Baerentzen & Aanaes) give a robust inside/outside sign on closed meshes
  const fn = new Float64Array(T * 3), vn = new Float64Array(V.length), en = new Map(), nV = V.length / 3;
  const ek = (a, b) => (a < b ? a * nV + b : b * nV + a);
  for (let t = 0; t < T; t++) {
    const id = [F[t * 3], F[t * 3 + 1], F[t * 3 + 2]], p = id.map((i) => [V[i * 3], V[i * 3 + 1], V[i * 3 + 2]]);
    const n = unit(cross(sub(p[1], p[0]), sub(p[2], p[0])));
    fn.set(n, t * 3);
    for (let k = 0; k < 3; k++) {
      const u = unit(sub(p[(k + 1) % 3], p[k])), w = unit(sub(p[(k + 2) % 3], p[k]));
      const ang = Math.acos(Math.max(-1, Math.min(1, u[0] * w[0] + u[1] * w[1] + u[2] * w[2])));
      for (let j = 0; j < 3; j++) vn[id[k] * 3 + j] += ang * n[j];
      const key = ek(id[k], id[(k + 1) % 3]), m = en.get(key);
      if (m) { m[0] += n[0]; m[1] += n[1]; m[2] += n[2]; } else en.set(key, n.slice());
    }
  }
  const tris = new Float32Array(T * 40);
  for (let i = 0; i < T; i++) {
    const t = order[i], id = [F[t * 3], F[t * 3 + 1], F[t * 3 + 2]], o = i * 40;
    for (let k = 0; k < 3; k++) for (let j = 0; j < 3; j++) {
      tris[o + k * 4 + j] = V[id[k] * 3 + j];
      tris[o + 16 + k * 4 + j] = vn[id[k] * 3 + j];
      tris[o + 28 + k * 4 + j] = en.get(ek(id[k], id[(k + 1) % 3]))[j];
    }
    for (let j = 0; j < 3; j++) tris[o + 12 + j] = fn[t * 3 + j];
  }
  return { nodes: nodes.slice(0, used * 8), tris };
}

export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const unit = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

/** Closest point on a triangle (Ericson). Writes q and the feature hit: 0 face, 1-3 vertex, 4-6 edge ab/bc/ca. */
export function closestOnTri(T, o, s, px, py, pz, out) {
  const ax = T[o], ay = T[o + 1], az = T[o + 2];
  const bx = T[o + s], by = T[o + s + 1], bz = T[o + s + 2], cx = T[o + 2 * s], cy = T[o + 2 * s + 1], cz = T[o + 2 * s + 2];
  const ux = bx - ax, uy = by - ay, uz = bz - az, vx = cx - ax, vy = cy - ay, vz = cz - az;
  let wx = px - ax, wy = py - ay, wz = pz - az;
  const d1 = ux * wx + uy * wy + uz * wz, d2 = vx * wx + vy * wy + vz * wz;
  if (d1 <= 0 && d2 <= 0) { out[0] = ax; out[1] = ay; out[2] = az; out[3] = 1; return; }
  wx = px - bx; wy = py - by; wz = pz - bz;
  const d3 = ux * wx + uy * wy + uz * wz, d4 = vx * wx + vy * wy + vz * wz;
  if (d3 >= 0 && d4 <= d3) { out[0] = bx; out[1] = by; out[2] = bz; out[3] = 2; return; }
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) { const t = d1 / (d1 - d3); out[0] = ax + t * ux; out[1] = ay + t * uy; out[2] = az + t * uz; out[3] = 4; return; }
  wx = px - cx; wy = py - cy; wz = pz - cz;
  const d5 = ux * wx + uy * wy + uz * wz, d6 = vx * wx + vy * wy + vz * wz;
  if (d6 >= 0 && d5 <= d6) { out[0] = cx; out[1] = cy; out[2] = cz; out[3] = 3; return; }
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) { const t = d2 / (d2 - d6); out[0] = ax + t * vx; out[1] = ay + t * vy; out[2] = az + t * vz; out[3] = 6; return; }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const t = (d4 - d3) / (d4 - d3 + (d5 - d6)); out[0] = bx + t * (cx - bx); out[1] = by + t * (cy - by); out[2] = bz + t * (cz - bz); out[3] = 5; return;
  }
  const den = 1 / (va + vb + vc), v = vb * den, w = vc * den;
  out[0] = ax + ux * v + vx * w; out[1] = ay + uy * v + vy * w; out[2] = az + uz * v + vz * w; out[3] = 0;
}

const stack = new Int32Array(64), tmp = new Float64Array(4);
/** Returns the signed distance (negative inside); out = closest point. */
export function closest(bvh, px, py, pz, out, stop = -1) { // returns 0 once the squared distance is known to be <= stop
  const N = bvh.nodes, U = bvh.nodesU || (bvh.nodesU = new Uint32Array(N.buffer, N.byteOffset, N.length)), T = bvh.tris;
  const box = (n) => {
    const o = n * 8;
    const x = Math.max(N[o] - px, 0, px - N[o + 4]), y = Math.max(N[o + 1] - py, 0, py - N[o + 5]), z = Math.max(N[o + 2] - pz, 0, pz - N[o + 6]);
    return x * x + y * y + z * z;
  };
  let best = Infinity, bt = 0, bf = 0, sp = 0;
  stack[sp++] = 0;
  while (sp) {
    const n = stack[--sp];
    if (box(n) >= best) continue;
    const c = U[n * 8 + 7], f = U[n * 8 + 3];
    if (c) {
      for (let t = f; t < f + c; t++) {
        closestOnTri(T, t * 40, 4, px, py, pz, tmp);
        const x = px - tmp[0], y = py - tmp[1], z = pz - tmp[2], d = x * x + y * y + z * z;
        if (d < best) { best = d; bt = t; bf = tmp[3]; out[0] = tmp[0]; out[1] = tmp[1]; out[2] = tmp[2]; }
      }
      if (best <= stop) return 0;
    } else {
      const a = box(f), b = box(f + 1);
      if (a < b) { stack[sp++] = f + 1; stack[sp++] = f; } else { stack[sp++] = f; stack[sp++] = f + 1; }
    }
  }
  const o = bt * 40 + 12 + bf * 4;
  const s = (px - out[0]) * T[o] + (py - out[1]) * T[o + 1] + (pz - out[2]) * T[o + 2];
  return s < 0 ? -Math.sqrt(best) : Math.sqrt(best);
}

// ---------------------------------------------------------------- cover points (MSGrid): vertices + area-weighted lattice
export function coverPoints({ V, F }, total, minPer) {
  const T = F.length / 3, area = new Float64Array(T);
  let sum = 0;
  for (let t = 0; t < T; t++) {
    const p = [0, 1, 2].map((k) => [V[F[t * 3 + k] * 3], V[F[t * 3 + k] * 3 + 1], V[F[t * 3 + k] * 3 + 2]]);
    const n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
    sum += area[t] = Math.hypot(...n) / 2;
  }
  if (T * minPer > 3 * total) minPer = 0; // dense meshes: the seal pass picks up whatever sampling misses
  const P = [], N = [];
  const nrm = (t) => unit(cross(...[1, 2].map((k) => [0, 1, 2].map((j) => V[F[t * 3 + k] * 3 + j] - V[F[t * 3] * 3 + j]))));
  const step = Math.max(1, Math.ceil(V.length / 3 / total)), done = new Uint8Array(V.length / 3);
  let carry = 0;
  for (let t = 0; t < T; t++) {
    const n = nrm(t), i = [F[t * 3] * 3, F[t * 3 + 1] * 3, F[t * 3 + 2] * 3];
    for (const v of i) if (!done[v / 3]) { done[v / 3] = 1; if ((v / 3) % step === 0) { P.push(V[v], V[v + 1], V[v + 2]); N.push(...n); } }
    carry += (area[t] / sum) * total;
    const want = Math.max(minPer, Math.floor(carry));
    carry -= Math.floor(carry);
    if (!want) continue;
    const m = Math.max(1, Math.round((Math.sqrt(8 * want + 1) - 1) / 2)); // m(m+1)/2 cell centres
    for (let a = 0; a < m; a++) for (let b = 0; a + b < m; b++) {
      const u = (a + 1 / 3) / m, v = (b + 1 / 3) / m, w = 1 - u - v;
      for (let k = 0; k < 3; k++) P.push(w * V[i[0] + k] + u * V[i[1] + k] + v * V[i[2] + k]);
      N.push(...n);
    }
  }
  return { P: Float32Array.from(P), N: Float32Array.from(N) };
}

/** Vertices of a subdivided icosahedron: spheretree's SSIsohedron (levels 1 -> 12 points, 2 -> 42, 3 -> 162). */
export function icoPoints(levels) {
  const g = (1 + Math.sqrt(5)) / 2;
  let P = [[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]].map(unit);
  let F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  for (let l = 1; l < levels; l++) {
    const m = new Map(), G = [];
    const mid = (a, b) => { const k = a < b ? `${a},${b}` : `${b},${a}`; if (!m.has(k)) { m.set(k, P.length); P.push(unit([0, 1, 2].map((i) => P[a][i] + P[b][i]))); } return m.get(k); };
    for (const [a, b, c] of F) { const x = mid(a, b), y = mid(b, c), z = mid(c, a); G.push([a, x, z], [b, y, x], [c, z, y], [x, y, z]); }
    F = G;
  }
  return Float32Array.from(P.flat());
}

// ---------------------------------------------------------------- URDF primitives as closed triangle soups
export function boxSoup([x, y, z]) {
  const c = (i) => [(i & 1 ? 0.5 : -0.5) * x, (i & 2 ? 0.5 : -0.5) * y, (i & 4 ? 0.5 : -0.5) * z];
  return Float64Array.from([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]].flat().flatMap(c));
}
export function cylinderSoup(r, h, n = 32) {
  const R = r / Math.cos(Math.PI / n), s = []; // circumscribed, so covering the prism covers the true cylinder
  const p = (i, z) => [R * Math.cos((2 * Math.PI * (i % n)) / n), R * Math.sin((2 * Math.PI * (i % n)) / n), z];
  for (let i = 0; i < n; i++) {
    const a = p(i, -h / 2), b = p(i + 1, -h / 2), c = p(i, h / 2), d = p(i + 1, h / 2);
    s.push(...a, ...b, ...d, ...a, ...d, ...c, 0, 0, -h / 2, ...b, ...a, 0, 0, h / 2, ...c, ...d);
  }
  return Float64Array.from(s);
}
