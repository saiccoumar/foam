import * as THREE from "three";
import { openZip, read, writeZip, entry, ZipError } from "./zip.js";
import { findUrdfs, parseUrdf, exportUrdf, pack, Invalid } from "./urdf.js";
import { parseMesh, soupOf } from "./meshes.js";
import { boxSoup, cylinderSoup } from "./geom.js";
import { Pool } from "./pool.js";
import { report, SAMPLES } from "./srdf.js";
import { Viewer, linkColor } from "./viewer.js";

const $ = (id) => document.getElementById(id), GLOBAL = ["depth", "branch", "volumeRatio", "leaves", "ratio", "shrinkage"];
const hash = new URLSearchParams(location.hash.slice(1));
const S = { files: null, robot: null, items: [], scale: {}, spheres: [], level: 1, sel: null, q: null, undo: [], redo: [], dirty: false, run: 0, cancels: 0 };
const pool = new Pool(hash.get("dev") || "auto");

// ---------------------------------------------------------------- messages
function ticker(t, cls = "") { $("ticker").textContent = t; $("ticker").className = "ticker " + cls; }
let toastT; function toast(t) { $("toast").textContent = t; $("toast").classList.add("on"); clearTimeout(toastT); toastT = setTimeout(() => $("toast").classList.remove("on"), 2600); }
function popup(title, items = [], hint = "") {
  $("dlg-title").textContent = title; $("dlg-hint").textContent = hint;
  $("dlg-list").replaceChildren(...items.slice(0, 12).map(li), ...(items.length > 12 ? [li(`… and ${items.length - 12} more`)] : []));
  if (!$("dlg").open) $("dlg").showModal();
}
const li = (t) => { const e = document.createElement("li"); e.textContent = t; return e; };
const loader = (label, f = 0) => { $("loader").hidden = label == null; $("cancel").hidden = !/^spherizing/.test(label); if (label != null) { $("ld-label").textContent = label; $("ld-fill").style.width = `${f * 100}%`; } };

let view = null;
try { view = new Viewer($("view"), { select, move, moved: () => commit(), surface: addAt }); }
catch (e) { console.warn(e); popup("The 3D view could not start", ["This browser has no WebGL2, or it is turned off."], "Spherizing and exporting still work, but you will not see the robot."); }

// ---------------------------------------------------------------- loading
async function loadZip(buf, name = "robot.zip") {
  try {
    ticker("reading " + name, "busy"); loader("reading archive");
    const files = openZip(buf), urdfs = findUrdfs(files);
    await loadRobot(files, urdfs[0], urdfs);
  } catch (e) { reject(e, name); }
}
function reject(e, name) {
  loader(null); ticker("rejected: " + e.message, "err");
  if (!(e instanceof Invalid || e instanceof ZipError)) console.error(e);
  popup(e instanceof Invalid || e instanceof ZipError ? e.message : `Could not load ${name}`, e.items ?? (e instanceof ZipError ? [] : [e.message]), e.hint ?? "The zip needs one .urdf file and the mesh files it refers to.");
}
async function loadRobot(files, path, urdfs) {
  const robot = parseUrdf(new TextDecoder().decode(await read(files.get(path))), path, files), cache = new Map(), errs = [], parts = new Map(), items = [], urls = [];
  const shapes = robot.links.flatMap((l) => [...l.visual, ...l.collision]), need = [...new Set(shapes.map((s) => s.file).filter(Boolean))];
  const hard = new Set(robot.links.flatMap((l) => l.collision.map((s) => s.file)));
  const images = new Map(); for (const f of files.values()) if (/\.(png|jpe?g|bmp|gif|webp)$/i.test(f.name)) images.set(f.name.split("/").pop().toLowerCase(), f);
  for (const [i, f] of need.entries()) {
    loader(`parsing ${f.split("/").pop()}`, i / need.length); if (i % 4 === 0) await new Promise((r) => setTimeout(r));
    try {
      const bytes = await read(files.get(f)), tex = new Map();
      if (/\.dae$/i.test(f)) for (const m of new TextDecoder().decode(bytes).matchAll(/<init_from>([^<]+)</g)) { const k = decodeURIComponent(m[1].trim()).split(/[\\/]/).pop().toLowerCase(), im = images.get(k); if (im && !tex.has(k)) { const u = URL.createObjectURL(new Blob([await read(im)])); urls.push(u); tex.set(k, u); } }
      cache.set(f, parseMesh(f, bytes, (u) => tex.get(u.split(/[\\/]/).pop().toLowerCase())));
    } catch (e) { (hard.has(f) ? errs : robot.warnings).push(`${f}: ${e.message}`); }
  }
  if (errs.length) throw new Invalid("Some mesh files cannot be read", errs);
  const build = (s) => {
    let o; const m = cache.get(s.file), color = new THREE.Color(...(s.color ?? [0.78, 0.76, 0.72])), a = s.color?.[3] ?? 1, plain = new THREE.MeshStandardMaterial({ color, roughness: 0.7, side: THREE.DoubleSide, transparent: a < 1, opacity: a });
    if (s.type === "mesh") { if (!m) return null; o = new THREE.Group().add(m.obj.clone()); if (!m.own || s.color) o.traverse((x) => { if (x.isMesh) x.material = plain; }); o.scale.fromArray(s.scale); }
    else if (s.type === "sphere") o = new THREE.Mesh(new THREE.SphereGeometry(s.radius, 32, 20), plain);
    else o = new THREE.Mesh(new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(s.type === "box" ? boxSoup(s.size) : cylinderSoup(s.radius, s.length), 3)), plain);
    if (s.type !== "mesh") o.geometry.computeVertexNormals();
    const g = new THREE.Group().add(o); g.applyMatrix4(new THREE.Matrix4().set(...s.origin, 0, 0, 0, 1)); return g;
  };
  for (const l of robot.links) {
    parts.set(l.name, { visual: l.visual.map(build).filter(Boolean), collision: l.collision.map(build) });
    l.collision.forEach((s, i) => {
      const it = { link: l.name, name: `${l.name}#${i}`, key: null, res: null }, O = new THREE.Matrix4().set(...s.origin, 0, 0, 0, 1);
      if (s.type === "sphere") it.sphere = [s.origin[3], s.origin[7], s.origin[11], s.radius];
      else if (s.type === "mesh") it.soup = soupOf(cache.get(s.file).obj, O.multiply(new THREE.Matrix4().makeScale(...s.scale)));
      else { const v = new THREE.Vector3(); it.soup = s.type === "box" ? boxSoup(s.size) : cylinderSoup(s.radius, s.length); for (let k = 0; k < it.soup.length; k += 3) { v.fromArray(it.soup, k).applyMatrix4(O).toArray(it.soup, k); } }
      items.push(it);
    });
  }
  setTimeout(() => urls.forEach(URL.revokeObjectURL), 20000);
  pool.clear(); S.run++; pending = null; Object.assign(S, { fitting: null, unfinished: null, files, robot, items, spheres: [], sel: null, undo: [], redo: [], dirty: false, scale: {}, q: robot.free.map((j) => (j.lo + j.hi) / 2) });
  document.body.classList.add("has-robot"); loader(null);
  $("urdf").replaceChildren(...urdfs.map((u) => new Option(u, u, false, u === path))); $("urdf-row").hidden = urdfs.length < 2;
  view?.setRobot(robot, parts, S.q); buildPanels(); updateMeta();
  if (robot.warnings.length) popup("Loaded with warnings", robot.warnings, "Collision geometry is complete, so the spheres are not affected.");
  await spherize();
}

// ---------------------------------------------------------------- spherizing
const params = () => Object.fromEntries(GLOBAL.map((k) => [k, +$(k).value]).concat([["remesh", $("remesh").checked ? "always" : "auto"]]));
function spherize() {
  const want = JSON.stringify([params(), S.scale]);
  if (S.fitting && S.want === want) return S.fitting; // already on it
  const p = fitAll().finally(() => { if (S.fitting === p) { S.fitting = null; updateMeta(); } });
  S.fitting = p; S.want = want; updateMeta(); return p;
}
/** Stop the run and go back to the spheres from before it. Finished parts are kept aside in case it is started again. */
function cancel() {
  if (!S.fitting) return;
  S.run++; S.cancels++; S.fitting = null; if (S.unfinished) apply(S.unfinished); S.unfinished = null;
  pool.stop().then(showDevice, failed); if (S.spheres.length) syncLevel(); showAll(); loader(null); updateMeta();
  ticker(total() ? `cancelled; back to ${total()} spheres` : "cancelled; press spherize to start again");
}
async function fitAll() {
  if (!S.robot) return;
  select(null); if (S.unfinished) { apply(S.unfinished); showAll(); } // this run replaces one that never finished: start from the state before it
  const run = ++S.run, P = params(), before = snapshot(), had = S.spheres.length > 0; pool.clear();
  const todo = S.items.filter((it) => { it.next = JSON.stringify([P, S.scale[it.link] ?? 1]); return it.next !== it.key; }), t0 = performance.now(), errs = [];
  if (!todo.length) { if (S.unfinished) { S.unfinished = null; loader(null); ticker(`${total()} spheres`); } toast("nothing changed"); return; }
  S.unfinished = before;
  let done = 0; ticker(`spherizing ${todo.length} parts on ${pool.device ?? "…"}`, "busy"); loader("spherizing", 0);
  const fits = []; // identical meshes (left and right arms, fingers) are fitted once
  const fit = (it, params) => {
    const same = it.soup && fits.find((f) => f.params.scale === params.scale && f.soup.length === it.soup.length && f.soup.every((x, i) => x === it.soup[i]));
    if (same) return same.result;
    const result = pool.run("spherize", { item: { name: it.name, soup: it.soup, sphere: it.sphere }, params });
    if (it.soup) fits.push({ soup: it.soup, params, result });
    return result;
  };
  const touched = new Set(todo.map((it) => it.link));
  if (S.spheres.length !== P.depth + 1) { S.spheres = Array.from({ length: P.depth + 1 }, () => new Map()); S.level = Math.min(Math.max(1, S.level), P.depth); }
  $("level").max = P.depth; $("level").value = S.level; syncOutputs();
  const merge = (link) => { for (let l = 0; l <= P.depth; l++) S.spheres[l].set(link, S.items.filter((x) => x.link === link && x.res).flatMap((x) => x.res.levels[l].spheres.map((s) => s.slice()))); };
  await Promise.all(todo.map(async (it) => {
    const key = it.next, scale = S.scale[it.link] ?? 1;
    try {
      const r = scale === 0 ? { levels: Array.from({ length: P.depth + 1 }, () => ({ spheres: [] })), times: {}, stats: {} } : it.last?.key === key ? it.last.res : await fit(it, { ...P, scale });
      it.last = { key, res: r }; // lets a later run reuse this one's work if this run is replaced
      if (run !== S.run) return; it.res = r; it.key = key;
    } catch (e) { if (run !== S.run || e.message === "cancelled") return; it.res = null; it.key = null; errs.push(`${it.name}: ${e.message}`); }
    merge(it.link); show(it.link); loader(`spherizing ${it.link}`, ++done / todo.length); updateMeta();
  }));
  if (run !== S.run) return;
  S.unfinished = null; for (const it of S.items) it.last = null;
  loader(null); S.stats = { ms: performance.now() - t0, parts: todo.length, device: pool.device };
  const lost = S.dirty && had; if (had) { S.undo.push(before); S.redo = []; } S.dirty = false; updateMeta();
  ticker(errs.length ? `${errs.length} parts failed` : `${total()} spheres in ${(S.stats.ms / 1000).toFixed(1)} s`, errs.length ? "err" : "");
  if (errs.length) popup("Some parts could not be spherized", errs, "These links have no spheres yet. You can add spheres by hand.");
  else if (lost) toast(`${touched.size} links rebuilt; ctrl+z brings your edits back`);
}
const total = () => [...(S.spheres[S.level]?.values() ?? [])].reduce((a, b) => a + b.length, 0);
const show = (link) => view?.setSpheres(link, S.spheres[S.level]?.get(link) ?? []);
const showAll = () => S.robot?.links.forEach((l) => show(l.name));

// ---------------------------------------------------------------- editing
const snapshot = () => ({ spheres: S.spheres.map((m) => new Map([...m].map(([k, v]) => [k, v.map((s) => s.slice())]))), keys: S.items.map((i) => [i.key, i.res]), dirty: S.dirty });
let pending = null; // state before the edit in progress
const begin = () => { pending ??= snapshot(); };
function commit() { if (!pending) return; S.undo.push(pending); if (S.undo.length > 100) S.undo.shift(); S.redo = []; pending = null; S.dirty = true; updateMeta(); }
function apply(s) { S.spheres = s.spheres; S.dirty = s.dirty; s.keys.forEach(([k, r], i) => { S.items[i].key = k; S.items[i].res = r; }); }
function restore(from, to) {
  if (!from.length) return; select(null); to.push(snapshot()); apply(from.pop());
  syncLevel(); showAll(); updateMeta();
}
function syncLevel() { S.level = Math.min(S.level, S.spheres.length - 1); $("level").max = S.spheres.length - 1; $("level").value = S.level; syncOutputs(); }
const cur = () => S.sel && S.spheres[S.level].get(S.sel.link)[S.sel.i];
function select(link, i) {
  if (link && busy()) link = null;
  commit(); S.sel = link ? { link, i } : null; view?.select(S.sel);
  $("edit").classList.toggle("off", !S.sel); if (link) $("add-link").value = link; syncEdit();
}
function syncEdit() {
  const s = cur(); $("sel").textContent = s ? `${S.sel.link} · ${S.sel.i + 1}/${S.spheres[S.level].get(S.sel.link).length}` : "click a sphere to select it";
  if (!s) return;
  const size = Math.max(0.02, ...[...S.spheres[0].values()].flat().map((b) => b[3]));
  $("radius").max = Math.log10(size * 2); $("radius").min = Math.log10(size / 500); $("radius").value = Math.log10(s[3]); $("radius-out").textContent = (s[3] * 1000).toFixed(1) + " mm";
  ["x", "y", "z"].forEach((k, j) => { if (document.activeElement !== $(k)) $(k).value = (s[j] * 1000).toFixed(1); });
}
function move(link, i, p) { begin(); const s = S.spheres[S.level].get(link)[i]; s[0] = p[0]; s[1] = p[1]; s[2] = p[2]; syncEdit(); }
function change(f) { const s = cur(); if (!s) return; begin(); f(s); view?.select(S.sel); syncEdit(); }
const busy = () => S.fitting && (toast("wait for the spheres to finish"), true); // edits made during a run would be overwritten by it
function put(link, s) { if (!S.spheres.length || busy()) return; select(null); begin(); const m = S.spheres[S.level], L = m.get(link) ?? []; L.push(s); m.set(link, L); show(link); commit(); select(link, L.length - 1); }
const typical = (link) => { const r = (S.spheres[S.level]?.get(link) ?? []).map((s) => s[3]).sort((a, b) => a - b); return r[r.length >> 1] || 0.03; };
function addAt(link, p) { put(link, [...p, typical(link)]); }
function add() { const link = $("add-link").value, L = S.spheres[S.level]?.get(link) ?? []; if (link) addAt(link, [0, 1, 2].map((k) => (L.length ? L.reduce((a, s) => a + s[k], 0) / L.length : 0))); }
function duplicate() { const s = cur(); if (s) put(S.sel.link, [s[0] + s[3] * 0.5, s[1], s[2], s[3]]); }
function remove() { if (!cur()) return; const { link, i } = S.sel; select(null); begin(); S.spheres[S.level].get(link).splice(i, 1); show(link); commit(); }

// ---------------------------------------------------------------- export
const base = () => S.robot.path.split("/").pop().replace(/\.urdf$/i, "");
function save(blob, name) { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 10000); }
const urdfText = () => exportUrdf(S.robot, S.spheres[S.level]);
// The SRDF is worked out in the background whenever the spheres settle, so it is normally ready before anyone asks for it.
let ready = { key: null }, soon = 0;
const srdfKey = () => JSON.stringify([...S.spheres[S.level]]);
function srdfNow() {
  const robot = S.robot, key = srdfKey();
  if (ready.robot === robot && ready.key === key) return ready;
  pool.clear((j) => j.type === "srdf");
  const packed = pack(robot, S.spheres[S.level]), n = pool.device === "gpu" ? 1 : 20, at = (i) => Math.round((i * SAMPLES) / n), job = { robot, key, done: false };
  job.result = Promise.all(Array.from({ length: n }, (_, i) => pool.run("srdf", { robot: packed, options: { from: at(i), to: at(i + 1) } }, true))).then((parts) => { job.done = true; return report(packed, parts); });
  job.result.catch(() => { if (ready === job) ready = { key: null }; }); // cancelled or failed: start over next time
  return (ready = job);
}
function srdfSoon() { clearTimeout(soon); soon = setTimeout(() => { if (S.robot && !S.fitting && !pending && total()) srdfNow(); }, 250); }
async function srdf() {
  if (!S.robot) throw new Error("load a robot first");
  for (;;) {
    while (S.fitting) await S.fitting;
    const job = srdfNow(); if (!job.done) ticker("finishing the srdf", "busy");
    let r; try { r = await job.result; } catch (e) { if (e.message === "cancelled") continue; throw e; } // the spheres changed meanwhile
    ticker(`srdf: ${r.rows.length} pairs disabled, ${r.enabled} checked`); S.srdf = r; return r.xml;
  }
}
async function guard(f) { const c = S.cancels; while (S.fitting) { ticker("exporting once the spheres are done", "busy"); await S.fitting.catch(() => {}); } if (c !== S.cancels) return; if (!total()) { popup("Nothing to export yet", [], "Load a robot and spherize it first."); return; } try { commit(); await f(); } catch (e) { console.error(e); ticker("export failed", "err"); popup("Export failed", [e.message]); } }
async function bundle() {
  const dir = S.robot.path.includes("/") ? S.robot.path.slice(0, S.robot.path.lastIndexOf("/") + 1) : "", out = new Map(S.files), s = await srdf();
  for (const [n, t] of [[`${dir}${base()}_spherized.urdf`, urdfText()], [`${dir}${base()}_spherized.srdf`, s]]) out.set(n, entry(n, t));
  return writeZip(out.values());
}

// ---------------------------------------------------------------- panel
function slider(label, attrs, on) { const l = document.createElement("label"), o = document.createElement("output"), i = Object.assign(document.createElement("input"), { type: "range" }); for (const k in attrs) i.setAttribute(k, attrs[k]); l.className = "slider"; l.title = label; const s = document.createElement("span"); s.textContent = label; l.append(s, o, i); const f = () => { o.textContent = on(+i.value); }; i.oninput = f; f(); return l; }
function buildPanels() {
  const spherized = S.robot.links.filter((l) => l.collision.length);
  $("scales").replaceChildren(...spherized.map((l) => slider(l.name, { min: 0, max: 4, step: 0.05, value: 1 }, (v) => { S.scale[l.name] = v; return v.toFixed(2); })));
  $("joints").replaceChildren(...S.robot.free.map((j, i) => slider(j.name, { min: j.lo, max: j.hi, step: (j.hi - j.lo) / 500 || 0.001, value: S.q[i] }, (v) => { S.q[i] = v; view?.pose(S.q); return v.toFixed(2); })));
  $("joint-sec").hidden = !S.robot.free.length;
  $("add-link").replaceChildren(...S.robot.links.map((l) => new Option(l.name, l.name))); if (spherized[0]) $("add-link").value = spherized[0].name;
}
function updateMeta() {
  srdfSoon();
  $("t-links").textContent = S.robot ? S.robot.links.length : "--"; $("t-spheres").textContent = S.robot ? total() + (S.dirty ? "*" : "") : "--"; $("undo").disabled = !S.undo.length || !!S.fitting; $("redo").disabled = !S.redo.length || !!S.fitting;
  $("legend").replaceChildren(...(S.robot?.links ?? []).map((l, i) => [l, i]).filter(([l]) => S.spheres[S.level]?.get(l.name)?.length).map(([l, i]) => { const e = document.createElement("div"), c = document.createElement("i"), n = document.createElement("span"), b = document.createElement("b"); c.style.background = "#" + linkColor(i).toString(16).padStart(6, "0"); n.textContent = l.name; b.textContent = S.spheres[S.level].get(l.name).length; e.append(c, n, b); return e; }));
}
function syncOutputs() { for (const k of [...GLOBAL, "level", "opacity"]) $(k + "-out").textContent = $(k).value; }
function writeHash() { const h = new URLSearchParams(); for (const k of GLOBAL) if ($(k).value !== $(k).defaultValue) h.set(k, $(k).value); if ($("remesh").checked) h.set("remesh", 1); if (hash.get("dev")) h.set("dev", hash.get("dev")); history.replaceState(null, "", h.size ? "#" + h : location.pathname); }

for (const k of GLOBAL) { if (hash.has(k)) $(k).value = hash.get(k); $(k).oninput = () => { syncOutputs(); writeHash(); }; }
$("remesh").checked = hash.has("remesh"); $("remesh").onchange = writeHash;
$("level").value = S.level; $("level").oninput = () => { select(null); S.level = +$("level").value; syncOutputs(); showAll(); updateMeta(); };
$("opacity").oninput = () => { syncOutputs(); if (view) { view.opacity = +$("opacity").value; view.refresh(); } };
for (const k of ["spheres", "robot", "collision"]) $("show-" + k).onchange = () => { if (view) { view.show[k] = $("show-" + k).checked; view.refresh(); } };
$("run").onclick = spherize; $("cancel").onclick = cancel; $("fit").onclick = () => view?.root && view.fit();
$("reset").onclick = () => { S.q = S.robot.free.map((j) => (j.lo + j.hi) / 2); buildJointValues(); };
function buildJointValues() { $("joints").querySelectorAll("input").forEach((e, i) => { e.value = S.q[i]; e.oninput(); }); }
$("radius").oninput = () => change((s) => { s[3] = 10 ** +$("radius").value; }); $("radius").onchange = commit;
["x", "y", "z"].forEach((k, j) => { $(k).onchange = () => { const v = +$(k).value / 1000; if (Number.isFinite(v) && $(k).value !== "") { change((s) => { s[j] = v; }); commit(); } }; });
$("add").onclick = add; $("dup").onclick = duplicate; $("del").onclick = remove; $("undo").onclick = () => { commit(); restore(S.undo, S.redo); }; $("redo").onclick = () => restore(S.redo, S.undo);
$("save-urdf").onclick = () => guard(() => save(new Blob([urdfText()], { type: "application/xml" }), base() + "_spherized.urdf"));
$("save-srdf").onclick = () => guard(async () => save(new Blob([await srdf()], { type: "application/xml" }), base() + "_spherized.srdf"));
$("save-zip").onclick = () => guard(async () => save(await bundle(), base() + "_spherized.zip"));
$("urdf").onchange = async () => { try { await loadRobot(S.files, $("urdf").value, [...$("urdf").options].map((o) => o.value)); } catch (e) { reject(e, $("urdf").value); if (S.robot) $("urdf").value = S.robot.path; } };

const help = () => { $("help").showModal(); $("help").querySelector(".help").scrollTop = 0; }; $("help-open").onclick = help;
const pick = () => $("file").click(), take = async (f) => { if (f) loadZip(await f.arrayBuffer(), f.name); };
$("open").onclick = $("empty-open").onclick = pick; $("file").onchange = () => { take($("file").files[0]); $("file").value = ""; };
$("sample").onclick = $("empty-sample").onclick = async () => { const r = await fetch("samples/fr3.zip"); if (r.ok) loadZip(await r.arrayBuffer(), "fr3.zip"); else popup("The sample could not be downloaded"); };
let drag = 0; addEventListener("dragenter", (e) => { e.preventDefault(); drag++; document.body.classList.add("dragging"); }); addEventListener("dragover", (e) => e.preventDefault());
addEventListener("dragleave", () => { if (--drag <= 0) { drag = 0; document.body.classList.remove("dragging"); } }); addEventListener("drop", (e) => { e.preventDefault(); drag = 0; document.body.classList.remove("dragging"); take(e.dataTransfer.files[0]); });
addEventListener("gesturestart", (e) => e.preventDefault()); // iOS: pinching must not zoom the page over the controls
addEventListener("beforeunload", (e) => { if (S.dirty) e.preventDefault(); });
addEventListener("keydown", (e) => {
  if ($("dlg").open || $("help").open || /^(SELECT|TEXTAREA)$/.test(e.target.tagName) || (e.target.tagName === "INPUT" && e.target.type === "number")) return;
  const k = e.key.toLowerCase(), on = e.target.closest?.("button, a, summary, [role=button]");
  if (k === "enter" && on) { if (on.matches("[role=button]")) on.click(); return; } // enter presses the focused control
  if (e.ctrlKey || e.metaKey) { if (k === "z") { e.preventDefault(); $(e.shiftKey ? "redo" : "undo").click(); } else if (k === "y") { e.preventDefault(); $("redo").click(); } return; }
  const step = (f) => { change((s) => { s[3] *= f; }); commit(); };
  ({ o: pick, a: add, d: duplicate, delete: remove, backspace: remove, escape: () => (S.fitting ? cancel() : select(null)), "[": () => step(1 / 1.05), "]": () => step(1.05), r: () => $("show-robot").click(), s: () => $("show-spheres").click(), c: () => $("show-collision").click(), f: () => $("fit").click(), enter: spherize, "?": help })[k]?.();
});
syncOutputs(); select(null); updateMeta(); ticker("awaiting robot");
pool.onfallback = (w) => { $("t-dev").textContent = "cpu"; toast("the GPU stopped responding; continuing on the CPU"); console.warn(w); };
const showDevice = (d) => { $("t-dev").textContent = d === "gpu" ? "webgpu" : `cpu ×${pool.workers.length}`; }, failed = (e) => { ticker("workers failed to start", "err"); popup("This browser cannot run the spherizer", [e.message]); };
pool.ready.then(showDevice, failed);
window.foam = { S, srdfReady: () => !!ready.done && ready.robot === S.robot && ready.key === srdfKey(), pack, pool, view, loadZip, spherize, cancel, select, change, commit, add, duplicate, remove, urdfText, srdf, bundle, total }; // for tests and the console
