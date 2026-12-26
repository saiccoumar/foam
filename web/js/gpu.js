// WebGPU backend: the data-parallel kernels of all three stages. cpu.js has the same methods in plain JS.
import { CpuBackend, LANES, NONE, DIRS, TRIALS } from "./cpu.js";

const MESH = /* wgsl */ `
@group(0) @binding(0) var<storage, read> nodes: array<vec4f>;
@group(0) @binding(1) var<storage, read> tris: array<vec4f>;
`;
const TRI = /* wgsl */ `
struct Hit { q: vec3f, f: u32 }
fn onTri(a: vec3f, b: vec3f, c: vec3f, p: vec3f) -> Hit {
  let u = b - a; let v = c - a;
  let ap = p - a; let d1 = dot(u, ap); let d2 = dot(v, ap);
  if (d1 <= 0 && d2 <= 0) { return Hit(a, 1); }
  let bp = p - b; let d3 = dot(u, bp); let d4 = dot(v, bp);
  if (d3 >= 0 && d4 <= d3) { return Hit(b, 2); }
  let vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) { return Hit(a + u * (d1 / (d1 - d3)), 4); }
  let cp = p - c; let d5 = dot(u, cp); let d6 = dot(v, cp);
  if (d6 >= 0 && d5 <= d6) { return Hit(c, 3); }
  let vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) { return Hit(a + v * (d2 / (d2 - d6)), 6); }
  let va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { return Hit(b + (c - b) * ((d4 - d3) / (d4 - d3 + d5 - d6)), 5); }
  let den = 1.0 / (va + vb + vc);
  return Hit(a + u * (vb * den) + v * (vc * den), 0);
}
`;
const CLOSEST = MESH + TRI + /* wgsl */ `
fn boxD(n: u32, p: vec3f) -> f32 {
  let d = max(max(nodes[n * 2].xyz - p, p - nodes[n * 2 + 1].xyz), vec3f(0));
  return dot(d, d);
}
struct Near { q: vec3f, d: f32 }
fn closest(p: vec3f) -> Near { return closestTo(p, -1); }
fn closestTo(p: vec3f, stop: f32) -> Near { // d: signed, negative inside; 0 once the squared distance is known to be <= stop
  var stack: array<u32, 40>; var sp = 1u; stack[0] = 0u;
  var best = 1e30; var q = vec3f(0); var bt = 0u; var bf = 0u;
  while (sp > 0) {
    sp--; let n = stack[sp];
    if (boxD(n, p) >= best) { continue; }
    let first = bitcast<u32>(nodes[n * 2].w); let count = bitcast<u32>(nodes[n * 2 + 1].w);
    if (count > 0) {
      for (var t = first; t < first + count; t++) {
        let h = onTri(tris[t * 10].xyz, tris[t * 10 + 1].xyz, tris[t * 10 + 2].xyz, p);
        let d = dot(p - h.q, p - h.q);
        if (d < best) { best = d; q = h.q; bt = t; bf = h.f; }
      }
      if (best <= stop) { return Near(q, 0); }
    } else {
      let near = select(0u, 1u, boxD(first, p) >= boxD(first + 1, p));
      stack[sp] = first + 1 - near; stack[sp + 1] = first + near; sp += 2;
    }
  }
  let s = dot(p - q, tris[bt * 10 + 3 + bf].xyz);
  return Near(q, select(sqrt(best), -sqrt(best), s < 0));
}
`;

const KERNELS = {
  // prototype convergence (Teuber et al. / Protosphere), one prototype per invocation
  converge: { mesh: true, code: CLOSEST + /* wgsl */ `
@group(0) @binding(2) var<uniform> U: vec4u; // count, iterations
@group(0) @binding(3) var<storage, read> S: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> O: array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= U.x) { return; }
  let s = S[g.x]; var p = s.xyz; var eps = 0.9; var best = vec4f(0);
  for (var t = 0u; t < U.y; t++) {
    let c = closest(p);
    if (c.d >= 0) { break; }
    if (-c.d > best.w) { best = vec4f(p, -c.d); }
    p += eps * (p - c.q);
    if (s.w > 0) { p = clamp(p, s.xyz - s.w, s.xyz + s.w); }
    eps *= 0.88;
  }
  O[g.x] = best;
}` },

  triBox: { code: /* wgsl */ `
@group(0) @binding(0) var<uniform> U: vec4u;
@group(0) @binding(1) var<storage, read> T: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<vec4f>;
@group(0) @binding(3) var<storage, read> P: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> O: array<u32>;
fn sep(x: vec3f, a: vec3f, b: vec3f, c: vec3f, h: f32) -> bool {
  let d = vec3f(dot(x, a), dot(x, b), dot(x, c)); let r = h * (abs(x.x) + abs(x.y) + abs(x.z));
  return min(d.x, min(d.y, d.z)) > r || max(d.x, max(d.y, d.z)) < -r;
}
fn axes(e: vec3f, a: vec3f, b: vec3f, c: vec3f, h: f32) -> bool {
  return sep(vec3f(0, -e.z, e.y), a, b, c, h) || sep(vec3f(e.z, 0, -e.x), a, b, c, h) || sep(vec3f(-e.y, e.x, 0), a, b, c, h);
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) w: vec3u) {
  let i = g.x + g.y * w.x * 64;
  if (i >= U.x) { return; }
  let t = P[i].x * 9; let box = B[P[i].y]; let h = box.w;
  let a = vec3f(T[t], T[t + 1], T[t + 2]) - box.xyz; let b = vec3f(T[t + 3], T[t + 4], T[t + 5]) - box.xyz; let c = vec3f(T[t + 6], T[t + 7], T[t + 8]) - box.xyz;
  let out = any(min(a, min(b, c)) > vec3f(h)) || any(max(a, max(b, c)) < vec3f(-h))
    || axes(b - a, a, b, c, h) || axes(c - b, a, b, c, h) || axes(a - c, a, b, c, h) || sep(cross(b - a, c - b), a, b, c, h);
  O[i] = select(1u, 0u, out);
}` },

  nearest: { code: TRI + /* wgsl */ `
@group(0) @binding(0) var<uniform> U: vec4u;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read> R: array<vec2u>;
@group(0) @binding(3) var<storage, read> L: array<u32>;
@group(0) @binding(4) var<storage, read> T: array<f32>;
@group(0) @binding(5) var<storage, read_write> O: array<vec4f>;
fn at(i: u32) -> vec3f { return vec3f(T[i], T[i + 1], T[i + 2]); }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= U.x) { return; }
  let p = vec3f(V[g.x * 3], V[g.x * 3 + 1], V[g.x * 3 + 2]); let r = R[g.x];
  var b = 1e30; var q = vec3f(0); var id = ${NONE}u;
  for (var j = r.x; j < r.x + r.y; j++) {
    let t = L[j] * 9; let h = onTri(at(t), at(t + 3), at(t + 6), p); let d = dot(h.q - p, h.q - p);
    if (d < b) { b = d; q = h.q; id = L[j]; }
  }
  O[g.x] = vec4f(q, bitcast<f32>(id));
}` },
};

// parallel stand-off search: three passes per greedy step, all recorded into one submission
const COVER = /* wgsl */ `
struct Node { p0: u32, pn: u32, c0: u32, cn: u32 }
@group(0) @binding(0) var<uniform> U: vec4u; // step k, K, pairs/points in this pass
@group(0) @binding(1) var<storage, read> P: array<vec4f>;
@group(0) @binding(2) var<storage, read> N: array<Node>;
@group(0) @binding(3) var<storage, read> C: array<vec4f>;
@group(0) @binding(4) var<storage, read> CN: array<u32>;
@group(0) @binding(5) var<storage, read> R: array<vec2f>;
@group(0) @binding(6) var<storage, read_write> unc: array<u32>;
@group(0) @binding(7) var<storage, read_write> cnt: array<u32>;
@group(0) @binding(8) var<storage, read_write> chosen: array<u32>;
fn lanes(d: f32, r: vec2f) -> u32 { // lanes whose stand-off reaches a gap of d
  let g = (d - r.x) / r.y;
  if (g <= 1) { return ${NONE}u; }
  if (g > 32) { return 0u; }
  return ${NONE}u << (u32(ceil(g)) - 1);
}
@compute @workgroup_size(16) fn count(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= U.z) { return; }
  let c = C[g.x]; let n = N[CN[g.x]]; let r = R[CN[g.x]];
  var pl: array<u32, 20>;
  for (var p = n.p0; p < n.p0 + n.pn; p++) {
    var m = unc[p];
    if (m == 0) { continue; }
    m &= lanes(distance(P[p].xyz, c.xyz) - c.w, r);
    for (var j = 0; m != 0; j++) { let t = pl[j] & m; pl[j] ^= m; m = t; } // bit-sliced +1 in every set lane
  }
  for (var t = 0u; t < 32; t++) {
    var s = 0u;
    for (var j = 0u; j < 20; j++) { s |= ((pl[j] >> t) & 1) << j; }
    cnt[g.x * 32 + t] = s;
  }
}
@compute @workgroup_size(32) fn pick(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = N[w.x]; var b = 0u; var bi = 0u;
  for (var c = n.c0; c < n.c0 + n.cn; c++) { let v = cnt[c * 32 + t]; if (v > b) { b = v; bi = c + 1; } }
  chosen[(w.x * 32 + t) * U.y + U.x] = bi;
}
@compute @workgroup_size(64) fn mark(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= U.w) { return; }
  var u = unc[g.x]; let p = P[g.x]; let n = bitcast<u32>(p.w);
  for (var v = u; v != 0; v &= v - 1) {
    let t = firstTrailingBit(v); let c = chosen[(n * 32 + t) * U.y + U.x];
    if (c != 0) { let b = C[c - 1]; if (((lanes(distance(p.xyz, b.xyz) - b.w, R[n]) >> t) & 1) == 1) { u &= ~(1u << t); } }
  }
  unc[g.x] = u;
}`;

// pattern-search refit: split the points, then `rounds` x (trial, step) per iteration, with no readback in between
const REFIT = CLOSEST + /* wgsl */ `
struct Ball { b: vec4f, h: f32, s: f32, e: f32, alive: f32, mean: vec3f, node: u32 }
struct Node { p0: u32, pn: u32, b0: u32, bn: u32 }
@group(0) @binding(2) var<uniform> U: vec4u; // round, balls, points, samples
@group(0) @binding(3) var<storage, read> P: array<vec4f>;
@group(0) @binding(4) var<storage, read> N: array<Node>;
@group(0) @binding(5) var<storage, read> S: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> B: array<Ball>;
@group(0) @binding(7) var<storage, read_write> R: array<vec2f>;
@group(0) @binding(8) var<storage, read_write> own: array<u32>;
const DIRS = array<vec3f, 26>(${Array.from({ length: 26 }, (_, i) => `vec3f(${DIRS.slice(i * 3, i * 3 + 3).join(",")})`).join(",")});
fn centre(b: Ball, t: u32) -> vec3f {
  if (t == 26) { return b.b.xyz; }
  if (t == 27) { return b.mean; }
  var d = DIRS; return b.b.xyz + b.h * d[t];
}
@compute @workgroup_size(64) fn split(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= U.z) { return; }
  let p = P[g.x]; let n = N[bitcast<u32>(p.w)]; var m = 1e30; var mi = n.b0;
  for (var b = n.b0; b < n.b0 + n.bn; b++) { if (B[b].alive > 0) { let d = distance(p.xyz, B[b].b.xyz) - B[b].b.w; if (d < m) { m = d; mi = b; } } }
  own[g.x] = mi;
}
@compute @workgroup_size(16) fn start(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= U.y) { return; }
  let n = N[B[g.x].node]; var c = 0.0; var m = vec3f(0);
  for (var p = n.p0; p < n.p0 + n.pn; p++) { if (own[p] == g.x) { c += 1; m += P[p].xyz; } }
  B[g.x].alive = select(0.0, 1.0, c > 0); B[g.x].mean = m / max(c, 1.0);
  B[g.x].h = 0.4 * B[g.x].b.w; B[g.x].s = 1e30;
}
@compute @workgroup_size(16) fn trial(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x / ${TRIALS}; let t = g.x % ${TRIALS};
  if (i >= U.y) { return; }
  let b = B[i];
  if (b.alive == 0 || (U.x > 0 && t >= 26)) { R[g.x] = vec2f(0, 1e30); return; }
  let c = centre(b, t); let n = N[b.node]; var m = 0.0;
  for (var p = n.p0; p < n.p0 + n.pn; p++) { if (own[p] == i) { let d = P[p].xyz - c; m = max(m, dot(d, d)); } }
  let r = sqrt(m); var err = 0.0;
  for (var s = 0u; s < U.w; s++) { // skip samples that cannot raise the error, and trials that can no longer win
    err = max(err, closestTo(c + r * S[s].xyz, err * err).d);
    if (err + 1e-2 * r >= b.s) { err = 1e30; break; }
  }
  R[g.x] = vec2f(r, err);
}
@compute @workgroup_size(16) fn advance(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= U.y) { return; }
  var b = B[g.x]; if (b.alive == 0) { return; }
  var hit = ${TRIALS}u; var r = vec2f(0);
  for (var t = 0u; t < ${TRIALS}; t++) { let q = R[g.x * ${TRIALS} + t]; let s = q.y + 1e-2 * q.x; if (s < b.s) { b.s = s; hit = t; r = q; } }
  if (hit < ${TRIALS}) { b.b = vec4f(centre(b, hit), r.x); b.e = r.y; } else { b.h *= 0.5; }
  B[g.x] = b;
}`;

const collideCode = (nLinks) => /* wgsl */ `
struct Joint { a: vec4f, b: vec4f, c: vec4f, axis: vec4f }
@group(0) @binding(0) var<uniform> U: vec4u; // configurations, dof, pairs, margin (f32 bits)
@group(0) @binding(1) var<storage, read> J: array<Joint>;
@group(0) @binding(2) var<storage, read> M: array<vec4f>; // q index, multiplier, offset, parent
@group(0) @binding(3) var<storage, read> R: array<vec2u>;
@group(0) @binding(4) var<storage, read> S: array<vec4f>;
@group(0) @binding(5) var<storage, read> P: array<vec2u>;
@group(0) @binding(6) var<storage, read> Q: array<f32>;
@group(0) @binding(7) var<storage, read_write> H: array<atomic<u32>>;
fn mul(A: mat3x4f, B: mat3x4f) -> mat3x4f { // columns hold the rows of a 3x4 rigid transform
  var C: mat3x4f;
  for (var r = 0; r < 3; r++) { C[r] = A[r].x * B[0] + A[r].y * B[1] + A[r].z * B[2] + vec4f(0, 0, 0, A[r].w); }
  return C;
}
@compute @workgroup_size(16) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= U.x) { return; }
  var T: array<mat3x4f, ${nLinks}>;
  let I = mat3x4f(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0);
  for (var l = 0; l < ${nLinks}; l++) {
    let m = M[l];
    if (m.w < 0) { T[l] = I; continue; }
    let j = J[l]; let a = j.axis.xyz; var L = I;
    if (j.axis.w > 0) {
      let v = Q[g.x * U.y + u32(m.x)] * m.y + m.z;
      if (j.axis.w == 1) {
        let c = cos(v); let s = sin(v); let t = 1 - c;
        L = mat3x4f(t * a.x * a.x + c, t * a.x * a.y - s * a.z, t * a.x * a.z + s * a.y, 0, t * a.x * a.y + s * a.z, t * a.y * a.y + c, t * a.y * a.z - s * a.x, 0,
                    t * a.x * a.z - s * a.y, t * a.y * a.z + s * a.x, t * a.z * a.z + c, 0);
      } else { L[0].w = a.x * v; L[1].w = a.y * v; L[2].w = a.z * v; }
    }
    T[l] = mul(mul(T[u32(m.w)], mat3x4f(j.a, j.b, j.c)), L);
  }
  let margin = bitcast<f32>(U.w);
  for (var p = 0u; p < U.z; p++) {
    let la = P[p].x; let lb = P[p].y; let ra = R[la]; let rb = R[lb]; var hit = false;
    let B = T[lb]; let bb = S[lb]; // sphere l < nLinks bounds link l; everything is compared in link b's frame
    let o = vec3f(B[0].w, B[1].w, B[2].w);
    let ca = vec4f(S[la].xyz, 1) * T[la] - o;
    if (distance(ca.x * B[0].xyz + ca.y * B[1].xyz + ca.z * B[2].xyz, bb.xyz) > S[la].w + bb.w + margin) { continue; }
    for (var i = ra.x; i < ra.x + ra.y && !hit; i++) {
      let v = vec4f(S[i].xyz, 1) * T[la] - o; let w = v.x * B[0].xyz + v.y * B[1].xyz + v.z * B[2].xyz; let r = S[i].w + margin;
      if (distance(w, bb.xyz) > r + bb.w) { continue; }
      for (var k = rb.x; k < rb.x + rb.y; k++) {
        if (distance(w, S[k].xyz) < r + S[k].w) { hit = true; break; }
      }
    }
    if (hit) { atomicAdd(&H[p], 1); }
  }
}`;

const vec4 = (A) => { const n = A.length / 3, O = new Float32Array(n * 4); for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) O[i * 4 + k] = A[i * 3 + k]; return O; };
const f32 = (A) => (A instanceof Float32Array ? A : Float32Array.from(A));

/** Is a batch of n triangle tests quicker on the CPU than one GPU round trip? */
export const tiny = (n, latency) => n * 1e-4 < latency;

export class GpuBackend {
  name = "gpu";
  /** null when there is no usable adapter. Software adapters are skipped unless forced: the CPU backend is faster. */
  static async create(force = false) {
    const adapter = await globalThis.navigator?.gpu?.requestAdapter({ powerPreference: "high-performance" }).catch(() => null);
    if (!adapter || ((adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter) && !force)) return null;
    if (adapter.limits.maxStorageBuffersPerShaderStage < 8) return null;
    const L = adapter.limits, b = new GpuBackend();
    b.dev = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: Math.min(L.maxStorageBufferBindingSize, 1 << 30), maxBufferSize: Math.min(L.maxBufferSize, 1 << 30) } });
    b.dev.lost.then((i) => { b.dev.gone = i.message || "device lost"; });
    b.pipes = new Map();
    await b.submit(() => {}, [b.buf(16)], []);
    const t = performance.now(); await b.submit(() => {}, [b.buf(16)], []); b.latency = performance.now() - t; // one round trip, in ms
    return b;
  }
  async pipe(key, code, entry = "main", layout = "auto") {
    if (!this.pipes.has(key)) {
      const module = this.dev.createShaderModule({ code });
      this.pipes.set(key, this.dev.createComputePipelineAsync({ layout, compute: { module, entryPoint: entry } }));
    }
    return this.pipes.get(key);
  }
  buf(data, usage = 0) {
    const size = Math.max(16, typeof data === "number" ? data : data.byteLength);
    const b = this.dev.createBuffer({ size, usage: usage | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    if (typeof data !== "number" && data.byteLength) this.dev.queue.writeBuffer(b, 0, data);
    return b;
  }
  uniform(a) {
    const b = this.dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.dev.queue.writeBuffer(b, 0, a);
    return b;
  }
  /** Submit `record`, copy the listed buffers back, free everything. Validation errors reject. */
  async submit(record, outs, temps) {
    const { dev } = this;
    if (this.dev.gone) throw new Error(`WebGPU: ${this.dev.gone}`);
    dev.pushErrorScope("validation"); dev.pushErrorScope("out-of-memory");
    let enc = dev.createCommandEncoder();
    enc = record(enc, () => { dev.queue.submit([enc.finish()]); return (enc = dev.createCommandEncoder()); }) || enc;
    const maps = outs.map((o) => { const m = dev.createBuffer({ size: o.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }); enc.copyBufferToBuffer(o, 0, m, 0, o.size); return m; });
    dev.queue.submit([enc.finish()]);
    const errs = await Promise.all([dev.popErrorScope(), dev.popErrorScope()]), bad = errs.find(Boolean);
    if (bad) throw new Error(`WebGPU: ${bad.message}`);
    // Firefox only looks for finished work every 100 ms, or when something is submitted: nudge it while results are due
    this.dev.due = (this.dev.due || 0) + 1;
    this.dev.nudge ||= setInterval(() => { try { dev.queue.submit([]); } catch { /* the waiting job reports it */ } }, 4);
    const res = await Promise.all(maps.map(async (m) => { await m.mapAsync(GPUMapMode.READ); const a = m.getMappedRange().slice(0); m.destroy(); return a; }))
      .finally(() => { if (!--this.dev.due) { clearInterval(this.dev.nudge); this.dev.nudge = 0; } });
    for (const b of [...outs, ...temps]) b.destroy();
    return res;
  }
  /** Run a one-pass kernel: bindings are [mesh], uniform, inputs, output. */
  async run(name, inputs, outBytes, uni, groups, key = name, code = KERNELS[name].code) {
    const pipe = await this.pipe(key, code), out = this.buf(outBytes), u = this.uniform(uni), ins = inputs.map((d) => this.buf(d));
    const all = [...(KERNELS[name]?.mesh ? this.mesh : []), u, ...ins, out];
    const bind = this.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: all.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const rows = Math.ceil(groups / 65535), cols = rows > 1 ? 65535 : groups;
    const [res] = await this.submit((enc) => {
      const p = enc.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, bind); p.dispatchWorkgroups(cols, rows); p.end();
    }, [out], [u, ...ins]);
    return res;
  }

  /** A view of the backend bound to one mesh, so several links can be in flight at once. `cpu` serves tiny queries. */
  session(bvh, samples) {
    const s = Object.create(this);
    s.mesh = [this.buf(bvh.nodes), this.buf(bvh.tris)]; s.samples = vec4(samples); s.cpu = new CpuBackend().session(bvh, samples);
    s.end = () => s.mesh.forEach((b) => b.destroy());
    return s;
  }

  async converge(S, iters) {
    const n = S.length / 4;
    return new Float32Array(await this.run("converge", [f32(S)], n * 16, new Uint32Array([n, iters, 0, 0]), Math.ceil(n / 64)));
  }
  async refit(P, nodes, balls, iters, rounds) {
    const nB = balls.length / 4, nN = nodes.length / 4, nP = P.length / 4, init = new Float32Array(nB * 12), U = new Uint32Array(init.buffer);
    for (let n = 0; n < nN; n++) for (let b = nodes[n * 4 + 2]; b < nodes[n * 4 + 2] + nodes[n * 4 + 3]; b++) { init.set(balls.subarray(b * 4, b * 4 + 4), b * 12); init[b * 12 + 7] = 1; U[b * 12 + 11] = n; }
    if (!this.dev.refitLayout) {
      const types = ["read-only-storage", "read-only-storage", "uniform", ...Array(3).fill("read-only-storage"), ...Array(3).fill("storage")];
      this.dev.refitLayout = this.dev.createBindGroupLayout({ entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
    }
    const layout = this.dev.createPipelineLayout({ bindGroupLayouts: [this.dev.refitLayout] });
    const [split, start, trial, step] = await Promise.all(["split", "start", "trial", "advance"].map((e) => this.pipe(`refit.${e}`, REFIT, e, layout)));
    const ins = [P, nodes, this.samples].map((d) => this.buf(d)), state = this.buf(init), res = this.buf(nB * TRIALS * 8), to = this.buf(nP * 4), out = this.buf(iters * nB * 48);
    const unis = Array.from({ length: rounds }, (_, k) => this.uniform(new Uint32Array([k, nB, nP, this.samples.length / 4])));
    const binds = unis.map((u) => this.dev.createBindGroup({ layout: this.dev.refitLayout, entries: [...this.mesh, u, ...ins, state, res, to].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
    const [r] = await this.submit((enc, flush) => {
      for (let it = 0; it < iters; it++) {
        const pass = (pipe, k, groups) => { const p = enc.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, binds[k]); p.dispatchWorkgroups(groups); p.end(); };
        pass(split, 0, Math.ceil(nP / 64)); pass(start, 0, Math.ceil(nB / 16));
        for (let k = 0; k < rounds; k++) { pass(trial, k, Math.ceil((nB * TRIALS) / 16)); pass(step, k, Math.ceil(nB / 16)); }
        enc.copyBufferToBuffer(state, 0, out, it * nB * 48, nB * 48);
        enc = flush(); // one submission per iteration keeps slow GPUs responsive
      }
      return enc;
    }, [out], [...ins, state, res, to, ...unis]);
    const F = new Float32Array(r), O = new Float32Array(iters * nB * 8);
    for (let i = 0; i < iters * nB; i++) O.set([F[i * 12], F[i * 12 + 1], F[i * 12 + 2], F[i * 12 + 3], F[i * 12 + 6], F[i * 12 + 7], 0, 0], i * 8);
    return O;
  }
  // Stage 1 needs many small batches in sequence. Those run on the CPU when that beats one GPU round trip.
  async triBox(tris, boxes, pairs) {
    const n = pairs.length / 2;
    if (tiny(n, this.latency)) return new CpuBackend().triBox(tris, boxes, pairs);
    return new Uint32Array(await this.run("triBox", [f32(tris), f32(boxes), pairs], n * 4, new Uint32Array([n, 0, 0, 0]), Math.ceil(n / 64)));
  }
  async nearest(V, ranges, list, tris) {
    const n = V.length / 3;
    if (tiny(list.length, this.latency)) return new CpuBackend().nearest(V, ranges, list, tris);
    return new Float32Array(await this.run("nearest", [f32(V), ranges, list, f32(tris)], n * 16, new Uint32Array([n, 0, 0, 0]), Math.ceil(n / 64)));
  }

  async cover(P, nodes, pairs, range, K) {
    const nN = nodes.length / 4, nP = P.length / 4, nC = pairs.length / 4, owner = new Uint32Array(nC);
    for (let n = 0; n < nN; n++) owner.fill(n, nodes[n * 4 + 2], nodes[n * 4 + 2] + nodes[n * 4 + 3]);
    if (!this.dev.coverLayout) {
      const types = ["uniform", ...Array(5).fill("read-only-storage"), ...Array(3).fill("storage")];
      this.dev.coverLayout = this.dev.createBindGroupLayout({ entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
    }
    const layout = this.dev.createPipelineLayout({ bindGroupLayouts: [this.dev.coverLayout] });
    const pipes = await Promise.all(["count", "pick", "mark"].map((e) => this.pipe(`cover.${e}`, COVER, e, layout)));
    const unc = this.buf(new Uint32Array(nP).fill(NONE)), cnt = this.buf(nC * LANES * 4), chosen = this.buf(nN * LANES * K * 4);
    const ins = [P, nodes, f32(pairs), owner, f32(range)].map((d) => this.buf(d));
    const steps = Array.from({ length: K }, (_, k) => this.uniform(new Uint32Array([k, K, nC, nP])));
    const [c, u] = await this.submit((enc) => {
      for (const s of steps) {
        const bind = this.dev.createBindGroup({ layout: this.dev.coverLayout, entries: [s, ...ins, unc, cnt, chosen].map((buffer, binding) => ({ binding, resource: { buffer } })) });
        [Math.ceil(nC / 16), nN, Math.ceil(nP / 64)].forEach((groups, i) => {
          const p = enc.beginComputePass(); p.setPipeline(pipes[i]); p.setBindGroup(0, bind); p.dispatchWorkgroups(groups); p.end();
        });
      }
    }, [chosen, unc], [cnt, ...ins, ...steps]);
    return { chosen: new Uint32Array(c), unc: new Uint32Array(u, 0, nP) };
  }

  async collide(R, Q, margin) {
    const nP = R.pairs.length / 2, dof = Math.max(1, R.dof), nQ = Q.length / dof, hits = new Uint32Array(nP);
    let work = 0; for (let p = 0; p < nP; p++) work += R.ranges[R.pairs[p * 2] * 2 + 1] * R.ranges[R.pairs[p * 2 + 1] * 2 + 1];
    const BATCH = Math.max(64, Math.min(2048, Math.floor(2e9 / work))); // keeps one dispatch well under the time after which browsers reset the GPU
    const M = R.mimic.slice(); for (let l = 0; l < R.nLinks; l++) M[l * 4 + 3] = R.parent[l];
    const one = async (s) => {
      const q = Q.slice(s * dof, Math.min(nQ, s + BATCH) * dof), n = q.length / dof;
      const uni = new Uint32Array([n, dof, nP, 0]); new Float32Array(uni.buffer)[3] = margin;
      const h = new Uint32Array(await this.run("collide", [R.joints, M, R.ranges, R.spheres, R.pairs, q], nP * 4, uni, Math.ceil(n / 16), `collide${R.nLinks}`, collideCode(R.nLinks)));
      for (let p = 0; p < nP; p++) hits[p] += h[p];
    };
    // several batches are queued at a time, which avoids a round trip for each
    let next = 0; const lane = async () => { while (next < nQ) { const s = next; next += BATCH; await one(s); } };
    await Promise.all(Array.from({ length: 64 }, lane));
    return hits;
  }
}
