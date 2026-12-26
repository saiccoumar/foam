// URDF in, robot model out; and back to URDF. Anything unusable is reported as an Invalid with a list of reasons.
import { FORMATS, ext } from "./meshes.js";
import { normalize } from "./zip.js";

export class Invalid extends Error { constructor(title, items = [], hint = "") { super(title); this.items = items; this.hint = hint; } }

const kids = (e, tag) => [...e.children].filter((c) => c.localName === tag), kid = (e, tag) => kids(e, tag)[0];
const nums = (s, d) => { if (s == null || !s.trim()) return d; const v = s.trim().split(/\s+/).map(Number); if (v.length !== d.length || v.some((x) => !Number.isFinite(x))) throw new Error(`"${s}" is not ${d.length} number${d.length > 1 ? "s" : ""}`); return v; };

/** <origin> -> row-major 3x4 */
function origin(e) {
  const o = e && kid(e, "origin"), [x, y, z] = nums(o?.getAttribute("xyz"), [0, 0, 0]), [r, p, w] = nums(o?.getAttribute("rpy"), [0, 0, 0]);
  const [cr, sr, cp, sp, cy, sy] = [Math.cos(r), Math.sin(r), Math.cos(p), Math.sin(p), Math.cos(w), Math.sin(w)];
  return [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, x, sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, y, -sp, cp * sr, cp * cr, z];
}

export function findUrdfs(files) {
  const all = [...files.keys()], urdf = all.filter((p) => /\.urdf$/i.test(p)).sort((a, b) => a.split("/").length - b.split("/").length || a.length - b.length || a.localeCompare(b));
  if (urdf.length) return urdf;
  const xacro = all.filter((p) => /\.xacro$/i.test(p));
  if (xacro.length) throw new Invalid("No URDF in the zip, only xacro files", xacro.slice(0, 6), "Expand it first: xacro robot.urdf.xacro > robot.urdf, then add the .urdf to the zip.");
  throw new Invalid("No URDF in the zip", [], "The zip needs one .urdf file and the mesh files it refers to.");
}

/** Find the archive file a mesh filename means: package://, model://, file://, absolute or relative. */
export function resolve(ref, urdf, files) {
  const dir = urdf.includes("/") ? urdf.slice(0, urdf.lastIndexOf("/") + 1) : "", uri = /^(package|model):\/\//.test(ref);
  let path = ref.replace(/^(package|model|file):\/\//, ""); try { path = decodeURIComponent(path); } catch { /* keep as is */ }
  const tail = uri ? path.slice(path.indexOf("/") + 1) : path;
  for (const c of uri ? [path, dir + path, tail, dir + tail] : [dir + path, path]) { const n = normalize(c); if (n && files.has(n)) return n; }
  const seg = path.replace(/\\/g, "/").split("/").filter((s) => s && s !== "." && s !== ".."), low = [...files.keys()].map((k) => [k, "/" + k.toLowerCase()]);
  for (let i = 0; i < seg.length; i++) {
    const end = "/" + seg.slice(i).join("/").toLowerCase(), hit = low.filter(([, k]) => k.endsWith(end)).map(([k]) => k);
    if (hit.length === 1) return hit[0];
    if (hit.length && i < seg.length - 1) return hit.sort((a, b) => a.length - b.length)[0]; // a bare file name must be unique
    if (hit.length) return null;
  }
  return null;
}

export function parseUrdf(text, path, files) {
  if (/<\s*xacro:/.test(text.replace(/<!--[^]*?-->/g, ""))) throw new Invalid(`${path} still contains xacro macros`, [], "Expand it first: xacro robot.urdf.xacro > robot.urdf");
  const doc = new DOMParser().parseFromString(text, "text/xml"), bad = doc.getElementsByTagName("parsererror")[0];
  if (bad) throw new Invalid(`${path} is not valid XML`, [bad.textContent.replace(/Location: \S+/, "").replace(/\s+/g, " ").trim().slice(0, 200)]);
  const root = doc.documentElement, errs = [], warnings = [];
  if (root.localName !== "robot") throw new Invalid(`${path} is not a URDF`, [`The top element is <${root.localName}>, not <robot>.`]);

  const colors = new Map(), rgba = (m) => { const c = m && kid(m, "color"); return c ? nums(c.getAttribute("rgba"), [0.8, 0.8, 0.8, 1]) : null; };
  const guard = (what, f) => { try { return f(); } catch (e) { errs.push(`${what}: ${e.message}`); return null; } };
  for (const m of kids(root, "material")) try { colors.set(m.getAttribute("name"), rgba(m)); } catch (e) { warnings.push(`Material "${m.getAttribute("name")}": ${e.message}`); }
  const links = new Map(), missing = new Set();
  const shape = (e, link, kind) => {
    const g = kid(e, "geometry")?.children[0]; if (!g) throw new Error(`<${kind}> has no geometry`);
    const s = { origin: origin(e), type: g.localName, link };
    if (s.type === "box") s.size = nums(g.getAttribute("size"), [0, 0, 0]);
    else if (s.type === "sphere") [s.radius] = nums(g.getAttribute("radius"), [0]);
    else if (s.type === "cylinder") { [s.radius] = nums(g.getAttribute("radius"), [0]); [s.length] = nums(g.getAttribute("length"), [0]); }
    else if (s.type === "mesh") {
      const f = g.getAttribute("filename") || ""; s.scale = nums(g.getAttribute("scale"), [1, 1, 1]);
      if (!FORMATS.includes(ext(f))) throw new Error(`mesh "${f}" is not a supported format (${FORMATS.map((x) => "." + x).join(", ")})`);
      s.file = resolve(f, path, files); if (!s.file) { const m = new Error(`mesh "${f}" is not in the zip`); m.missing = f; throw m; }
    } else throw new Error(`<${s.type}> geometry is not supported`);
    if ([s.size, s.radius, s.length].flat().some((x) => x !== undefined && !(x > 0))) throw new Error(`<${s.type}> needs positive dimensions`);
    return s;
  };
  for (const l of kids(root, "link")) {
    const name = l.getAttribute("name"); if (!name) { errs.push("A <link> has no name."); continue; }
    if (links.has(name)) { errs.push(`Link "${name}" is defined twice.`); continue; }
    const L = { name, visual: [], collision: [] }; links.set(name, L);
    for (const c of kids(l, "collision")) try { L.collision.push(shape(c, name, "collision")); } catch (e) { if (e.missing) missing.add(e.missing); else errs.push(`Link "${name}": ${e.message}`); }
    for (const c of kids(l, "visual")) try { const s = shape(c, name, "visual"), m = kid(c, "material"); s.color = rgba(m) ?? colors.get(m?.getAttribute("name")) ?? null; L.visual.push(s); } catch (e) { warnings.push(`Link "${name}", visual: ${e.message}`); }
  }
  if (!links.size) errs.push("The robot has no links.");
  const joints = [], names = new Set(), child = new Map();
  for (const j of kids(root, "joint")) {
    const name = j.getAttribute("name") || "(unnamed)", type = j.getAttribute("type"), parent = kid(j, "parent")?.getAttribute("link"), ch = kid(j, "child")?.getAttribute("link");
    if (names.has(name)) errs.push(`Joint "${name}" is defined twice.`); names.add(name);
    if (!["fixed", "revolute", "continuous", "prismatic", "floating", "planar"].includes(type)) errs.push(`Joint "${name}" has unknown type "${type}".`);
    for (const [w, l] of [["parent", parent], ["child", ch]]) if (!links.has(l)) errs.push(`Joint "${name}": ${w} link "${l}" does not exist.`);
    if (child.has(ch)) errs.push(`Link "${ch}" has two parent joints.`);
    guard(`Joint "${name}"`, () => {
      const lim = kid(j, "limit"), mm = kid(j, "mimic"), a = nums(kid(j, "axis")?.getAttribute("xyz"), [1, 0, 0]), n = Math.hypot(...a), moves = ["revolute", "continuous", "prismatic"].includes(type);
      if (moves && !n) throw new Error("the axis is zero");
      let [lo] = nums(lim?.getAttribute("lower"), [NaN]), [hi] = nums(lim?.getAttribute("upper"), [NaN]);
      if (type === "continuous" || (Number.isNaN(lo) && Number.isNaN(hi))) { [lo, hi] = type === "prismatic" ? [0, 0] : [-Math.PI, Math.PI]; if (type === "prismatic") warnings.push(`Joint "${name}" slides but has no limits; it is kept at 0 here.`); } else { lo ||= 0; hi ||= 0; }
      if (hi < lo) throw new Error("the upper limit is below the lower limit");
      if (type === "floating" || type === "planar") warnings.push(`Joint "${name}" is ${type}; it is kept in place here.`);
      const J = { name, type, moves, parent, child: ch, origin: origin(j), axis: a.map((x) => x / (n || 1)), lo, hi, mimic: mm && moves ? { joint: mm.getAttribute("joint"), k: nums(mm.getAttribute("multiplier"), [1])[0], b: nums(mm.getAttribute("offset"), [0])[0] } : null };
      joints.push(J); child.set(ch, J);
    });
  }
  if (missing.size) throw new Invalid(`${missing.size} mesh file${missing.size > 1 ? "s are" : " is"} missing from the zip`, [...missing], "Add the mesh folders to the zip, laid out as the URDF refers to them.");
  if (errs.length) throw new Invalid(`${path} has errors`, errs);
  const roots = [...links.keys()].filter((l) => !child.has(l));
  if (roots.length !== 1) throw new Invalid(roots.length ? "The robot is in several pieces" : "The joints form a loop", roots.map((r) => `"${r}" has no parent joint`), "A URDF must be one tree with a single root link.");
  const order = [roots[0]]; for (let i = 0; i < order.length; i++) for (const j of joints) if (j.parent === order[i]) order.push(j.child);
  if (order.length !== links.size) throw new Invalid("The joints form a loop", [...links.keys()].filter((l) => !order.includes(l)).slice(0, 10), "A URDF must be one tree with a single root link.");
  if (![...links.values()].some((l) => l.collision.length)) throw new Invalid("The URDF has no collision geometry", [], "Only <collision> elements are spherized, and no link has one.");

  // follow mimic chains down to the joint that is really free
  const by = new Map(joints.map((j) => [j.name, j])), free = joints.filter((j) => j.moves && !j.mimic);
  for (const j of joints.filter((x) => x.moves)) {
    let k = 1, b = 0, s = j, hops = 0;
    while (s?.mimic && hops++ < 50) { b += k * s.mimic.b; k *= s.mimic.k; s = by.get(s.mimic.joint); }
    if (!s?.moves || s.mimic) throw new Invalid(`Joint "${j.name}" mimics a joint that does not work`, [`"${j.mimic.joint}"`]);
    j.drive = [free.indexOf(s), k, b];
  }
  return { name: root.getAttribute("name") || "robot", path, doc, links: order.map((n) => links.get(n)), joints, free, parentJoint: child, warnings };
}

/** Flat arrays for forward kinematics in the workers (see cpu.js forward()). */
export function pack(robot, spheres) {
  const id = new Map(robot.links.map((l, i) => [l.name, i])), joints = [], mimic = [], parent = [];
  for (const l of robot.links) {
    const j = robot.parentJoint.get(l.name);
    parent.push(j ? id.get(j.parent) : -1);
    joints.push(...(j ? j.origin : [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]), ...(j ? j.axis : [0, 0, 0]), !j?.moves ? 0 : j.type === "prismatic" ? 2 : 1);
    mimic.push(...(j?.drive ?? [0, 0, 0]), 0);
  }
  return { name: robot.name, links: robot.links.map((l) => l.name), parent, joints, mimic, dof: robot.free.length, lower: robot.free.map((j) => j.lo), upper: robot.free.map((j) => j.hi), spheres: robot.links.map((l) => spheres.get(l.name) ?? []) };
}

/** Swap every link's collisions for its spheres and leave the rest of the document as it was. */
export function exportUrdf(robot, spheres) {
  const doc = robot.doc.cloneNode(true), num = (x) => String(+x.toFixed(7));
  for (const l of kids(doc.documentElement, "link")) {
    const S = spheres.get(l.getAttribute("name")), old = kids(l, "collision");
    if (!S && !old.length) continue;
    for (const c of old) { const ws = c.previousSibling; if (ws?.nodeType === 3 && !ws.data.trim()) ws.remove(); c.remove(); }
    const last = l.lastChild, end = last?.nodeType === 3 && !last.data.trim() ? last : null, mk = (tag, at = {}) => { const e = doc.createElementNS(l.namespaceURI, tag); for (const k in at) e.setAttribute(k, at[k]); return e; };
    const pad = (n) => doc.createTextNode("\n" + "  ".repeat(n));
    for (const [x, y, z, r] of S ?? []) {
      const c = mk("collision"), g = mk("geometry");
      g.append(mk("sphere", { radius: num(r + 2e-7) })); // the margin keeps rounding from uncovering anything
      c.append(pad(3), mk("origin", { xyz: [x, y, z].map(num).join(" "), rpy: "0 0 0" }), pad(3), g, pad(2));
      l.insertBefore(pad(2), end); l.insertBefore(c, end);
    }
    if (!end) l.append(pad(1));
  }
  const s = new XMLSerializer().serializeToString(doc);
  return (s.startsWith("<?xml") ? s : '<?xml version="1.0" encoding="utf-8"?>\n' + s).trimEnd() + "\n";
}
