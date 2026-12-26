// CPU backend: plain-JS versions of every WGSL kernel in gpu.js, with the same signatures and results.
import { closest, closestOnTri } from "./geom.js";

export const LANES = 32; // stand-offs searched at once, one per bit
export const NONE = 0xffffffff;
export const TRIALS = 28; // refit candidates per sphere: 26 directions, plus the current centre and the centroid at first
export const DIRS = [];
for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) if (x || y || z) { const l = Math.hypot(x, y, z); DIRS.push(x / l, y / l, z / l); }

export class CpuBackend {
  name = "cpu";
  /** A view of the backend bound to one mesh, so several links can be processed at once. */
  session(bvh, samples) { const s = new CpuBackend(); s.bvh = bvh; s.samples = samples; s.cpu = s; return s; }
  end() {}

  /** Move each prototype (xyz, cell half-size or 0) away from its closest surface point; returns medial balls xyzr. */
  async converge(S, iters) {
    const n = S.length / 4, out = new Float32Array(n * 4), q = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      const ox = S[i * 4], oy = S[i * 4 + 1], oz = S[i * 4 + 2], h = S[i * 4 + 3];
      let x = ox, y = oy, z = oz, eps = 0.9, br = 0;
      for (let t = 0; t < iters; t++) {
        const d = -closest(this.bvh, x, y, z, q);
        if (d <= 0) break;
        if (d > br) { br = d; out[i * 4] = x; out[i * 4 + 1] = y; out[i * 4 + 2] = z; out[i * 4 + 3] = d; }
        x += eps * (x - q[0]); y += eps * (y - q[1]); z += eps * (z - q[2]);
        if (h > 0) {
          x = Math.min(ox + h, Math.max(ox - h, x)); y = Math.min(oy + h, Math.max(oy - h, y)); z = Math.min(oz + h, Math.max(oz - h, z));
        }
        eps *= 0.88;
      }
    }
    return out;
  }

  /**
   * One round of the parallel stand-off search. Per node, 32 stand-offs e_t = lo + (t+1)*step run greedy set cover
   * side by side: bit t of `unc[p]` says point p is still uncovered in lane t.
   * nodes: [ptStart, ptCount, pairStart, pairCount]; P: xyz,node; pairs: candidate balls xyzr; range: [lo, step].
   * Returns chosen[node][lane][k] = pair index + 1 (0 = nothing left to add) and the final uncovered masks.
   */
  async cover(P, nodes, pairs, range, K) {
    const nN = nodes.length / 4, chosen = new Uint32Array(nN * LANES * K), unc = new Uint32Array(P.length / 4).fill(NONE);
    const planes = new Int32Array(20), count = new Int32Array(LANES), best = new Int32Array(LANES);
    for (let n = 0; n < nN; n++) {
      const ps = nodes[n * 4], pc = nodes[n * 4 + 1], cs = nodes[n * 4 + 2], cc = nodes[n * 4 + 3], lo = range[n * 2], inv = 1 / range[n * 2 + 1];
      const M = new Int32Array(pc * cc); // lanes in which candidate c reaches point p
      for (let c = 0; c < cc; c++) {
        const o = (cs + c) * 4, x = pairs[o], y = pairs[o + 1], z = pairs[o + 2], r = pairs[o + 3];
        for (let p = 0; p < pc; p++) {
          const q = (ps + p) * 4, dx = P[q] - x, dy = P[q + 1] - y, dz = P[q + 2] - z;
          M[c * pc + p] = laneMask((Math.sqrt(dx * dx + dy * dy + dz * dz) - r - lo) * inv);
        }
      }
      let live = NONE;
      for (let k = 0; k < K && live; k++) {
        best.fill(0);
        const at = n * LANES * K;
        for (let c = 0; c < cc; c++) {
          planes.fill(0);
          for (let p = 0, o = c * pc; p < pc; p++) {
            let m = M[o + p] & unc[ps + p];
            for (let j = 0; m; j++) { const t = planes[j] & m; planes[j] ^= m; m = t; } // bit-sliced +1 in every set lane
          }
          count.fill(0);
          for (let j = 0; j < 20; j++) for (let v = planes[j]; v; v &= v - 1) count[31 - Math.clz32(v & -v)] += 1 << j;
          for (let t = 0; t < LANES; t++) if (count[t] > best[t]) { best[t] = count[t]; chosen[at + t * K + k] = cs + c + 1; }
        }
        live = 0;
        for (let p = 0; p < pc; p++) {
          let u = unc[ps + p];
          for (let v = u; v; v &= v - 1) {
            const t = 31 - Math.clz32(v & -v), c = chosen[at + t * K + k];
            if (c && (M[(c - 1 - cs) * pc + p] >>> t) & 1) u &= ~(1 << t);
          }
          unc[ps + p] = u; live |= u;
        }
      }
    }
    return { chosen, unc };
  }

  /**
   * Bradshaw's sphere evaluation. Trial i is a centre xyz + minimum radius and a group; its radius grows to hold the
   * group's points, and its error is the farthest any sphere sample lies outside the mesh. Returns [r, err] pairs.
   * Trials that cannot score below `limit` get an infinite error, as soon as that is certain.
   */
  async fit(trials, group, P, ranges, limit = Infinity) {
    const n = trials.length / 4, out = new Float32Array(n * 2), S = this.samples, q = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      const x = trials[i * 4], y = trials[i * 4 + 1], z = trials[i * 4 + 2];
      let r = trials[i * 4 + 3];
      if (group[i] !== NONE) {
        let m = 0;
        for (let p = ranges[group[i] * 2], e = p + ranges[group[i] * 2 + 1]; p < e; p++) {
          const dx = P[p * 4] - x, dy = P[p * 4 + 1] - y, dz = P[p * 4 + 2] - z, d = dx * dx + dy * dy + dz * dz;
          if (d > m) m = d;
        }
        r = Math.max(r, Math.sqrt(m));
      }
      let err = 0;
      for (let s = 0; s < S.length; s += 3) {
        err = Math.max(err, closest(this.bvh, x + r * S[s], y + r * S[s + 1], z + r * S[s + 2], q, err * err));
        if (err + 1e-2 * r > limit * (1 + 1e-6)) { err = Infinity; break; }
      }
      out[i * 2] = r; out[i * 2 + 1] = err;
    }
    return out;
  }

  /**
   * Refit whole sphere sets. Each iteration splits every node's points between its spheres, then runs a pattern search per
   * sphere that lowers its error while it keeps holding its points. nodes: [ptStart, ptCount, ballStart, ballCount].
   * Returns, per iteration and ball, [x, y, z, r, error, alive, 0, 0].
   */
  async refit(P, nodes, balls, iters, rounds) {
    const nB = balls.length / 4, out = new Float32Array(iters * nB * 8), B = Float64Array.from(balls), alive = new Uint8Array(nB).fill(1), T = new Float32Array(TRIALS * 4), G = new Uint32Array(TRIALS);
    for (let it = 0; it < iters; it++) for (let n = 0; n < nodes.length / 4; n++) {
      const ps = nodes[n * 4], pe = ps + nodes[n * 4 + 1], bs = nodes[n * 4 + 2], be = bs + nodes[n * 4 + 3], own = [];
      for (let b = bs; b < be; b++) own.push([]);
      for (let p = ps; p < pe; p++) {
        let m = Infinity, mi = bs;
        for (let b = bs; b < be; b++) if (alive[b]) { const d = Math.hypot(P[p * 4] - B[b * 4], P[p * 4 + 1] - B[b * 4 + 1], P[p * 4 + 2] - B[b * 4 + 2]) - B[b * 4 + 3]; if (d < m) { m = d; mi = b; } }
        own[mi - bs].push(P[p * 4], P[p * 4 + 1], P[p * 4 + 2], 0);
      }
      for (let b = bs; b < be; b++) {
        const Q = own[b - bs], cnt = Q.length / 4, o = (it * nB + b) * 8;
        if (!cnt) { alive[b] = 0; continue; }
        const c = [B[b * 4], B[b * 4 + 1], B[b * 4 + 2]], mean = [0, 1, 2].map((k) => { let s = 0; for (let i = k; i < Q.length; i += 4) s += Q[i]; return s / cnt; }), R = Uint32Array.of(0, cnt);
        let h = 0.4 * B[b * 4 + 3], best = Infinity, r = 0, e = 0;
        for (let k = 0; k < rounds; k++) {
          for (let t = 0; t < TRIALS; t++) for (let j = 0; j < 3; j++) T[t * 4 + j] = t === 26 ? c[j] : t === 27 ? mean[j] : c[j] + h * DIRS[t * 3 + j];
          const nT = k ? 26 : TRIALS, F = await this.fit(T.subarray(0, nT * 4), G, Q, R, best); let hit = -1;
          for (let t = 0; t < nT; t++) { const s = F[t * 2 + 1] + 1e-2 * F[t * 2]; if (s < best) { best = s; hit = t; r = F[t * 2]; e = F[t * 2 + 1]; } } // prefer smaller spheres when errors tie
          if (hit < 0) h /= 2; else for (let j = 0; j < 3; j++) c[j] = T[hit * 4 + j];
        }
        B.set([...c, r], b * 4); out.set([...c, r, e, 1], o);
      }
    }
    return out;
  }

  /** Manifold: does triangle pairs[2i] touch box pairs[2i+1]? tris: 9 floats, boxes: centre xyz + half size. */
  async triBox(tris, boxes, pairs) {
    const out = new Uint32Array(pairs.length / 2);
    for (let i = 0; i < out.length; i++) out[i] = triBox(tris, pairs[i * 2] * 9, boxes, pairs[i * 2 + 1] * 4) ? 1 : 0;
    return out;
  }

  /** Manifold: closest point to each vertex among its own list of triangles. Returns xyz + triangle id. */
  async nearest(V, ranges, list, tris) {
    const n = V.length / 3, out = new Float32Array(n * 4), id = new Uint32Array(out.buffer), t4 = [0, 0, 0, 0];
    for (let i = 0; i < n; i++) {
      let b = Infinity; id[i * 4 + 3] = NONE;
      for (let j = ranges[i * 2], e = j + ranges[i * 2 + 1]; j < e; j++) {
        closestOnTri(tris, list[j] * 9, 3, V[i * 3], V[i * 3 + 1], V[i * 3 + 2], t4);
        const d = (t4[0] - V[i * 3]) ** 2 + (t4[1] - V[i * 3 + 1]) ** 2 + (t4[2] - V[i * 3 + 2]) ** 2;
        if (d < b) { b = d; out[i * 4] = t4[0]; out[i * 4 + 1] = t4[1]; out[i * 4 + 2] = t4[2]; id[i * 4 + 3] = list[j]; }
      }
    }
    return out;
  }

  /** SRDF: how many of the configurations make each link pair collide. See srdf.js for the packed robot. */
  async collide(R, Q, margin) {
    const hits = new Uint32Array(R.pairs.length / 2), nQ = Q.length / Math.max(1, R.dof), T = new Float64Array(R.nLinks * 12), W = new Float64Array(R.spheres.length);
    for (let c = 0; c < nQ; c++) {
      forward(R, Q, c * R.dof, T);
      for (let l = 0; l < R.nLinks; l++) { place(T, l * 12, R.spheres, l * 4, W, l * 4); for (let s = R.ranges[l * 2], e = s + R.ranges[l * 2 + 1]; s < e; s++) place(T, l * 12, R.spheres, s * 4, W, s * 4); }
      for (let p = 0; p < hits.length; p++) if (pairHit(R, W, R.pairs[p * 2], R.pairs[p * 2 + 1], margin)) hits[p]++;
    }
    return hits;
  }
}

const laneMask = (g) => (g <= 1 ? NONE | 0 : g > LANES ? 0 : -1 << (Math.ceil(g) - 1));

function pairHit(R, W, a, b, margin) {
  const far = (i) => (W[i * 4] - W[b * 4]) ** 2 + (W[i * 4 + 1] - W[b * 4 + 1]) ** 2 + (W[i * 4 + 2] - W[b * 4 + 2]) ** 2 > Math.max(0, R.spheres[i * 4 + 3] + R.spheres[b * 4 + 3] + margin) ** 2;
  if (far(a)) return false; // sphere l < nLinks bounds link l
  for (let i = R.ranges[a * 2], ie = i + R.ranges[a * 2 + 1]; i < ie; i++) {
    if (far(i)) continue;
    for (let j = R.ranges[b * 2], je = j + R.ranges[b * 2 + 1]; j < je; j++) {
      const x = W[i * 4] - W[j * 4], y = W[i * 4 + 1] - W[j * 4 + 1], z = W[i * 4 + 2] - W[j * 4 + 2], r = R.spheres[i * 4 + 3] + R.spheres[j * 4 + 3] + margin;
      if (r > 0 && x * x + y * y + z * z < r * r) return true;
    }
  }
  return false;
}
function place(T, t, S, s, W, w) {
  for (let k = 0; k < 3; k++) W[w + k] = T[t + k * 4] * S[s] + T[t + k * 4 + 1] * S[s + 1] + T[t + k * 4 + 2] * S[s + 2] + T[t + k * 4 + 3];
}

/** Forward kinematics over links in topological order; T = row-major 3x4 per link. */
export function forward(R, Q, q0, T) {
  for (let l = 0; l < R.nLinks; l++) {
    const par = R.parent[l], o = l * 12, j = l * 16, J = R.joints;
    if (par < 0) { T.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], o); continue; }
    // joints: 3x4 origin, then axis xyz + type (0 fixed, 1 revolute, 2 prismatic); mimic: [q index, multiplier, offset]
    const type = J[j + 15], v = type ? Q[q0 + R.mimic[l * 4]] * R.mimic[l * 4 + 1] + R.mimic[l * 4 + 2] : 0;
    const x = J[j + 12], y = J[j + 13], z = J[j + 14];
    let L = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
    if (type === 1) {
      const c = Math.cos(v), s = Math.sin(v), t = 1 - c;
      L = [t * x * x + c, t * x * y - s * z, t * x * z + s * y, 0, t * x * y + s * z, t * y * y + c, t * y * z - s * x, 0, t * x * z - s * y, t * y * z + s * x, t * z * z + c, 0];
    } else if (type === 2) { L[3] = x * v; L[7] = y * v; L[11] = z * v; }
    T.set(mul34(mul34(T.subarray(par * 12, par * 12 + 12), J.subarray(j, j + 12)), L), o);
  }
}
export function mul34(A, B) {
  const C = new Array(12);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++)
    C[r * 4 + c] = A[r * 4] * B[c] + A[r * 4 + 1] * B[4 + c] + A[r * 4 + 2] * B[8 + c] + (c === 3 ? A[r * 4 + 3] : 0);
  return C;
}

function triBox(T, t, B, b) { // Akenine-Moller separating-axis test
  const h = B[b + 3], v = new Array(9);
  for (let i = 0; i < 9; i++) v[i] = T[t + i] - B[b + (i % 3)];
  for (let k = 0; k < 3; k++) if (Math.min(v[k], v[3 + k], v[6 + k]) > h || Math.max(v[k], v[3 + k], v[6 + k]) < -h) return false;
  const e = [];
  for (let i = 0; i < 3; i++) e.push([0, 1, 2].map((k) => v[((i + 1) % 3) * 3 + k] - v[i * 3 + k]));
  const sep = (x, y, z) => {
    const a = x * v[0] + y * v[1] + z * v[2], c = x * v[3] + y * v[4] + z * v[5], d = x * v[6] + y * v[7] + z * v[8], r = h * (Math.abs(x) + Math.abs(y) + Math.abs(z));
    return Math.min(a, c, d) > r || Math.max(a, c, d) < -r;
  };
  for (const [x, y, z] of e) if (sep(0, -z, y) || sep(z, 0, -x) || sep(-y, x, 0)) return false;
  return !sep(e[0][1] * e[1][2] - e[0][2] * e[1][1], e[0][2] * e[1][0] - e[0][0] * e[1][2], e[0][0] * e[1][1] - e[0][1] * e[1][0]);
}
