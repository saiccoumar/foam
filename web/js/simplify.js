// Stage 2: quadric edge collapse, a port of foam's simplify_old (libigl qslim), plus the Humphrey smoothing foam applies
// afterwards. Greedy edge collapse is serial (each collapse changes its neighbours' costs), so this stage runs on the CPU.

export function simplify({ V: V0, F: F0 }, ratio) {
  const V = Float64Array.from(V0), F = Int32Array.from(F0), nV = V.length / 3, nF = F.length / 3, target = Math.floor(ratio * nF + 0.5);
  if (nF <= target) return { V, F: Uint32Array.from(F) };
  // E: edge endpoints, EMAP: (face, corner) -> opposite edge, EF/EI: the edge's two faces and opposite corners
  const E = [], EMAP = new Int32Array(nF * 3), EF = [], EI = [], ids = new Map();
  for (let c = 0; c < 3; c++) for (let f = 0; f < nF; f++) {
    const a = F[f * 3 + (c + 1) % 3], b = F[f * 3 + (c + 2) % 3], key = Math.min(a, b) * nV + Math.max(a, b);
    let e = ids.get(key);
    if (e === undefined) { e = E.length / 2; ids.set(key, e); E.push(a, b); EF.push(-1, -1); EI.push(-1, -1); }
    EMAP[f * 3 + c] = e;
    const side = E[e * 2] === a && E[e * 2 + 1] === b ? 0 : 1; // side 0: the face that sees the edge as (E0, E1)
    EF[e * 2 + side] = f; EI[e * 2 + side] = c;
  }
  const nE = E.length / 2, Q = new Float64Array(nV * 10); // xx xy xz yy yz zz | bx by bz | c
  for (let v = 0; v < nV; v++) {
    const x = V[v * 3], y = V[v * 3 + 1], z = V[v * 3 + 2], w = 1e-10;
    Q.set([w, 0, 0, w, 0, w, -w * x, -w * y, -w * z, w * (x * x + y * y + z * z)], v * 10);
  }
  for (let f = 0; f < nF; f++) {
    const a = F[f * 3] * 3, b = F[f * 3 + 1] * 3, c = F[f * 3 + 2] * 3;
    const ux = V[b] - V[a], uy = V[b + 1] - V[a + 1], uz = V[b + 2] - V[a + 2], vx = V[c] - V[a], vy = V[c + 1] - V[a + 1], vz = V[c + 2] - V[a + 2];
    let x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    const A = Math.hypot(x, y, z); if (!A) continue;
    x /= A; y /= A; z /= A;
    const d = -(x * V[a] + y * V[a + 1] + z * V[a + 2]), q = [x * x, x * y, x * z, y * y, y * z, z * z, x * d, y * d, z * d, d * d];
    for (let k = 0; k < 3; k++) for (let i = 0; i < 10; i++) Q[F[f * 3 + k] * 10 + i] += A * q[i];
  }

  const cost = new Float64Array(nE), place = new Float64Array(nE * 3), stamp = new Int32Array(nE), heap = new Heap();
  const q = new Float64Array(10);
  const update = (e) => {
    for (let i = 0; i < 10; i++) q[i] = Q[E[e * 2] * 10 + i] + Q[E[e * 2 + 1] * 10 + i];
    const [a, b, c, d, f, g, x, y, z, w] = q;
    const A = d * g - f * f, B = c * f - b * g, C = b * f - c * d, det = a * A + b * B + c * C;
    const px = -(A * x + B * y + C * z) / det, py = -(B * x + (a * g - c * c) * y + (b * c - a * f) * z) / det, pz = -(C * x + (b * c - a * f) * y + (a * d - b * b) * z) / det;
    let k = px * (a * px + b * py + c * pz) + py * (b * px + d * py + f * pz) + pz * (c * px + f * py + g * pz) + 2 * (px * x + py * y + pz * z) + w;
    if (!Number.isFinite(k)) k = Infinity;
    cost[e] = k; place[e * 3] = px; place[e * 3 + 1] = py; place[e * 3 + 2] = pz;
    heap.push(k, e, ++stamp[e]);
  };
  for (let e = 0; e < nE; e++) update(e);

  const ring = (e, ccw) => { // faces around one endpoint of e
    const N = [], f0 = EF[e * 2 + (ccw ? 1 : 0)];
    let f = f0;
    do {
      const side = EF[e * 2] === f ? 1 : 0, c = EI[e * 2 + side];
      f = EF[e * 2 + side]; e = EMAP[f * 3 + (c + (ccw ? 2 : 1)) % 3];
      N.push(f);
    } while (f !== f0 && N.length <= nF);
    return N;
  };
  const verts = (faces) => { const s = new Set(); for (const f of faces) for (let k = 0; k < 3; k++) s.add(F[f * 3 + k]); return s; };
  const collapse = (e) => {
    const eflip = E[e * 2] > E[e * 2 + 1], s = eflip ? E[e * 2 + 1] : E[e * 2], d = eflip ? E[e * 2] : E[e * 2 + 1];
    const Fd = ring(e, !eflip), Ns = verts(ring(e, eflip)), Nd = verts(Fd);
    let both = 0; for (const v of Ns) if (Nd.has(v)) both++;
    if (both !== 4 || (Ns.size === 4 && Nd.size === 4)) return false; // link condition; never collapse a lone tetrahedron
    for (let k = 0; k < 3; k++) V[s * 3 + k] = V[d * 3 + k] = place[e * 3 + k];
    for (let side = 0; side < 2; side++) {
      const f = EF[e * 2 + side], v = EI[e * 2 + side], sign = (eflip ? -1 : 1) * (1 - 2 * side);
      const e1 = EMAP[f * 3 + (v + sign + 3) % 3], e2 = EMAP[f * 3 + (v + sign * 2 + 3) % 3];
      const flip1 = EF[e1 * 2 + 1] === f, f1 = EF[e1 * 2 + (flip1 ? 0 : 1)], v1 = EI[e1 * 2 + (flip1 ? 0 : 1)];
      stamp[e1]++; E[e1 * 2] = E[e1 * 2 + 1] = -1;
      F[f * 3] = F[f * 3 + 1] = F[f * 3 + 2] = -1;
      EMAP[f1 * 3 + v1] = e2;
      const opp = EF[e2 * 2] === f ? 0 : 1;
      EF[e2 * 2 + opp] = f1; EI[e2 * 2 + opp] = v1;
      if (E[e2 * 2] === d) E[e2 * 2] = s;
      if (E[e2 * 2 + 1] === d) E[e2 * 2 + 1] = s;
    }
    for (const f of Fd) for (let v = 0; v < 3; v++) if (F[f * 3 + v] === d) {
      F[f * 3 + v] = s;
      for (let k = 1; k < 3; k++) { const x = EMAP[f * 3 + (v + k) % 3]; if (E[x * 2] === d) E[x * 2] = s; if (E[x * 2 + 1] === d) E[x * 2 + 1] = s; }
    }
    stamp[e]++; E[e * 2] = E[e * 2 + 1] = -1;
    for (let i = 0; i < 10; i++) Q[s * 10 + i] += Q[d * 10 + i];
    return true;
  };
  let left = nF;
  while (left > target) {
    const top = heap.pop();
    if (!top || top[0] === Infinity) break;
    if (top[2] !== stamp[top[1]]) continue;
    const e = top[1], around = new Set([...ring(e, true), ...ring(e, false)]);
    if (!collapse(e)) { heap.push(Infinity, e, ++stamp[e]); continue; }
    left -= 2;
    const dirty = new Set();
    for (const f of around) if (F[f * 3] >= 0) for (let k = 0; k < 3; k++) dirty.add(EMAP[f * 3 + k]);
    for (const x of dirty) update(x);
  }
  return compact(V, F);
}

export function compact(V, F) {
  const map = new Int32Array(V.length / 3).fill(-1), W = [], G = [];
  for (let t = 0; t < F.length; t += 3) {
    if (F[t] < 0) continue;
    for (let k = 0; k < 3; k++) { const v = F[t + k]; if (map[v] < 0) { map[v] = W.length / 3; W.push(V[v * 3], V[v * 3 + 1], V[v * 3 + 2]); } G.push(map[v]); }
  }
  return { V: Float64Array.from(W), F: Uint32Array.from(G) };
}

/** trimesh.smoothing.filter_humphrey(alpha=0.1, beta=0.5) */
export function humphrey({ V, F }, iterations = 100, alpha = 0.1, beta = 0.5) {
  const n = V.length / 3, nb = Array.from({ length: n }, () => new Set());
  for (let t = 0; t < F.length; t += 3) for (let k = 0; k < 3; k++) { const a = F[t + k], b = F[t + (k + 1) % 3]; nb[a].add(b); nb[b].add(a); }
  const off = new Uint32Array(n + 1), adj = [];
  nb.forEach((s, i) => { adj.push(...s); off[i + 1] = adj.length; });
  const lap = (X, Y) => {
    for (let i = 0; i < n; i++) {
      let x = 0, y = 0, z = 0; const c = off[i + 1] - off[i] || 1;
      for (let j = off[i]; j < off[i + 1]; j++) { const a = adj[j] * 3; x += X[a]; y += X[a + 1]; z += X[a + 2]; }
      Y[i * 3] = x / c; Y[i * 3 + 1] = y / c; Y[i * 3 + 2] = z / c;
    }
  };
  const X = Float64Array.from(V), Y = new Float64Array(V.length), B = new Float64Array(V.length), L = new Float64Array(V.length);
  for (let it = 0; it < iterations; it++) {
    lap(X, Y);
    for (let i = 0; i < X.length; i++) B[i] = Y[i] - (alpha * V[i] + (1 - alpha) * X[i]);
    lap(B, L);
    for (let i = 0; i < X.length; i++) X[i] = Y[i] - (beta * B[i] + (1 - beta) * L[i]);
  }
  return { V: X, F };
}

class Heap { // min-heap on (cost, edge)
  a = [];
  less(x, y) { return x[0] < y[0] || (x[0] === y[0] && x[1] < y[1]); }
  push(...x) {
    const a = this.a; let i = a.length; a.push(x);
    while (i) { const p = (i - 1) >> 1; if (!this.less(x, a[p])) break; a[i] = a[p]; i = p; }
    a[i] = x;
  }
  pop() {
    const a = this.a, top = a[0], x = a.pop();
    if (a.length) {
      let i = 0;
      for (;;) { let c = 2 * i + 1; if (c >= a.length) break; if (c + 1 < a.length && this.less(a[c + 1], a[c])) c++; if (!this.less(a[c], x)) break; a[i] = a[c]; i = c; }
      a[i] = x;
    }
    return top;
  }
}
