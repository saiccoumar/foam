// Self-collision SRDF from a spherized robot, a port of foam's generate_srdf.py. Link pairs are disabled when they are
// Adjacent (share a joint), touch at the Default pose, or Always / Never collide over random configurations.
// foam samples 10000; rare collisions then get marked Never by chance, so this takes ten times as many.

export const SAMPLES = 100000;

/** robot: { name, links: [names, parents first], parent, joints, mimic, dof, lower, upper, spheres: [[x,y,z,r]...] per link } */
export async function classify(robot, { samples = SAMPLES, margin = 0, seed = 1 } = {}, be) {
  return report(robot, [await count(robot, { from: 0, to: samples, margin, seed }, be)]);
}

/** Tests link pairs over random poses from..to. `hits` is 0 for never, all for always, and in between for sometimes. */
export async function count(robot, { from, to, margin = 0, seed = 1 }, be) {
  const samples = to - from;
  const n = robot.links.length, active = robot.links.map((_, i) => i).filter((i) => robot.spheres[i].length);
  const ranges = new Uint32Array(n * 2), flat = robot.spheres.flatMap(around); // one bound per link, then the spheres themselves
  robot.spheres.forEach((S, i) => { ranges[i * 2] = flat.length / 4; ranges[i * 2 + 1] = S.length; for (const s of S) flat.push(...s); });
  const fixed = [], pairs = [];
  for (let a = 0; a < active.length; a++) for (let b = a + 1; b < active.length; b++) {
    const i = active[a], j = active[b];
    if (robot.parent[i] === j || robot.parent[j] === i) fixed.push([i, j, "Adjacent"]); else pairs.push(i, j);
  }
  let def = [], hits = [];
  if (pairs.length) {
    const R = { nLinks: n, parent: Int32Array.from(robot.parent), joints: Float32Array.from(robot.joints), mimic: Float32Array.from(robot.mimic), dof: robot.dof, ranges, spheres: Float32Array.from(flat), pairs: Uint32Array.from(pairs) };
    const dof = Math.max(1, R.dof), home = new Float32Array(dof), Q = new Float32Array(samples * dof);
    let s = (seed + Math.imul(from * R.dof, 0x6d2b79f5)) >>> 0; // the generator's state after `from` poses
    const rnd = () => { s = (s + 0x6d2b79f5) >>> 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    for (let d = 0; d < R.dof; d++) home[d] = Math.min(robot.upper[d], Math.max(robot.lower[d], 0));
    for (let i = 0; i < samples; i++) for (let d = 0; d < R.dof; d++) Q[i * dof + d] = robot.lower[d] + rnd() * (robot.upper[d] - robot.lower[d]);
    def = await be.collide(R, home, margin); hits = new Uint32Array(pairs.length / 2);
    // only never, sometimes or always matters, so a pair is dropped once it has both collided and not collided
    let live = [...hits.keys()].filter((p) => !def[p]);
    for (let a = 0, b = 256; a < samples && live.length; a = b, b *= 8) {
      b = Math.min(b, samples);
      const h = await be.collide({ ...R, pairs: Uint32Array.from(live.flatMap((p) => [pairs[p * 2], pairs[p * 2 + 1]])) }, Q.subarray(a * dof, b * dof), margin);
      live.forEach((p, i) => { hits[p] += h[i]; }); live = live.filter((p) => hits[p] === 0 || hits[p] === b);
    }
  }
  return { samples, fixed, pairs, def, hits };
}

/** A ball around all spheres of a link, slightly enlarged so that rounding cannot hide a collision. */
function around(S) {
  if (!S.length) return [0, 0, 0, 0];
  const c = [0, 1, 2].map((k) => (Math.min(...S.map((s) => s[k] - s[3])) + Math.max(...S.map((s) => s[k] + s[3]))) / 2);
  return [...c, Math.max(...S.map((s) => Math.hypot(s[0] - c[0], s[1] - c[1], s[2] - c[2]) + s[3])) * 1.001 + 1e-5];
}

/** Adds up the parts from count() and writes the SRDF. */
export function report(robot, parts) {
  const { fixed, pairs, def } = parts[0], samples = parts.reduce((a, p) => a + p.samples, 0), out = [...fixed];
  for (let p = 0; p < pairs.length / 2; p++) {
    const h = parts.reduce((a, x) => a + x.hits[p], 0), why = def[p] ? "Default" : h === samples ? "Always" : h === 0 ? "Never" : null;
    if (why) out.push([pairs[p * 2], pairs[p * 2 + 1], why]);
  }
  const rows = out.map(([a, b, why]) => [...[robot.links[a], robot.links[b]].sort(), why]).sort((x, y) => (x[0] < y[0] ? -1 : x[0] > y[0] ? 1 : x[1] < y[1] ? -1 : 1));
  const counts = {}; for (const r of rows) counts[r[2]] = (counts[r[2]] || 0) + 1;
  const q = (v) => `"${String(v).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;")}"`;
  const xml = ['<?xml version="1.0" encoding="utf-8"?>', `<robot name=${q(robot.name)}>`, ...rows.map(([a, b, r]) => `  <disable_collisions link1=${q(a)} link2=${q(b)} reason=${q(r)}/>`), "</robot>", ""].join("\n");
  return { xml, rows, counts, enabled: pairs.length / 2 - rows.filter((r) => r[2] !== "Adjacent").length };
}
