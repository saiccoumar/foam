// foam's three stages for one collision geometry: manifold -> simplify -> sphere tree.
import { weld, toSoup, bounds, volume, isClosed, flip, miniball, buildBvh, coverPoints, icoPoints } from "./geom.js";
import { manifold } from "./manifold.js";
import { simplify, humphrey } from "./simplify.js";
import { sphereTree, evaluate, seal } from "./tree.js";

export const DEFAULTS = {
  depth: 1, branch: 8, volumeRatio: 0.7, leaves: 1000, ratio: 0.2, shrinkage: 1, remesh: "auto", // foam's parameters
  numCover: 5000, minCover: 5, testerLevels: 2,
  grid: 12, seeds: 768, converge: 32, refine: 3, refit: 4, search: 11, seal: true, // parallel medial tree
};

/** Stages 1 and 2, foam's smooth_manifold. Falls back to the unprojected voxel surface if projection breaks the mesh. */
export async function remesh(mesh, o, be, t = {}) {
  let m, s = performance.now();
  try { m = await manifold(mesh, o.leaves, be); } catch (e) { if (/WebGPU/.test(e.message)) throw e; m = await manifold(mesh, o.leaves, be, false); }
  t.manifold = performance.now() - s; s = performance.now();
  const out = humphrey(simplify(m, o.ratio));
  t.simplify = performance.now() - s;
  return isClosed(out) && Math.abs(volume(out)) > 1e-3 * Math.abs(volume(m)) ? out : m;
}

/**
 * item: { name, soup: Float64Array of triangles in the link frame } or { name, sphere: [x, y, z, r] }.
 * Returns one sphere list per tree level, each with its error statistics in metres.
 */
export async function spherize(item, params, be) {
  const o = { ...DEFAULTS, restarts: be.name === "gpu" ? 12 : 2, ...params }, t = {}, t0 = performance.now();
  if (item.sphere) {
    const [x, y, z, r] = item.sphere;
    return { levels: Array.from({ length: o.depth + 1 }, () => ({ spheres: [[x, y, z, r * o.shrinkage]], mean: 0, best: 0, worst: 0 })), times: { total: 0 }, stats: { primitive: true } };
  }
  if (!item.soup.every(Number.isFinite)) throw new Error("the mesh is empty or has invalid coordinates");
  const { lo, hi } = bounds(item.soup), mid = lo.map((l, k) => (l + hi[k]) / 2), ext = Math.max(...lo.map((l, k) => hi[k] - l));
  if (!(ext > 0) || !Number.isFinite(ext)) throw new Error("the mesh is empty or has invalid coordinates");
  // foam works on the mesh centred at the origin; shrinkage scales it about its own centre
  const src = item.soup.map((x, i) => (x - mid[i % 3]) * o.shrinkage);
  let mesh = weld(src); const input = mesh.F.length / 3;
  if (!input) throw new Error("the mesh has no usable triangles");
  const remeshed = o.remesh === "always" || !isClosed(mesh);
  if (remeshed) mesh = await remesh(mesh, o, be, t);
  if (volume(mesh) < 0) mesh = flip(mesh);

  // sphere budget: foam's volume heuristic, times the link's scale
  const ball = miniball(mesh.V), vr = ((4 / 3) * Math.PI * ball[3] ** 3) / Math.max(volume(mesh), 1e-30);
  let branch = Math.max(1, Math.min(Math.floor(vr * o.volumeRatio), o.branch));
  branch = Math.max(1, Math.floor(branch * (o.scale ?? 1)));

  let s = performance.now();
  const k = 1 / (ext * o.shrinkage), unit = { V: mesh.V.map((x) => x * k), F: mesh.F };
  const job = be.session(buildBvh(unit), icoPoints(o.testerLevels));
  const { levels, medial } = await sphereTree(coverPoints(unit, o.numCover, o.minCover), bounds(unit.V), { ...o, branch }, job).finally(() => job.end());
  t.tree = performance.now() - s; s = performance.now();
  if (o.seal) { const S = Float64Array.from(src, (x) => x * k); for (let l = 0; l < levels.length; l++) { levels[l] = levels[l].map((b) => b.slice()); seal(levels[l], S, 0.01); } }
  t.seal = performance.now() - s;
  const out = [];
  for (const B of levels) {
    const e = (await evaluate(B, job)).map((x) => x / k);
    out.push({ spheres: B.map((b) => [b[0] / k + mid[0], b[1] / k + mid[1], b[2] / k + mid[2], b[3] / k]), mean: e.reduce((a, b) => a + b, 0) / e.length, best: Math.min(...e), worst: Math.max(...e) });
  }
  t.total = performance.now() - t0;
  return { levels: out, times: t, stats: { input, triangles: mesh.F.length / 3, remeshed, branch, medial }, mesh: o.keepMesh ? { V: mesh.V.map((x, i) => x + mid[i % 3]), F: mesh.F } : undefined };
}
