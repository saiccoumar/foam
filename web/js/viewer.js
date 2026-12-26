// 3D view of the robot and its spheres. Z is up; spheres live in their link's frame and move with the joints.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";

const TAB10 = [0x1f77b4, 0xff7f0e, 0x2ca02c, 0xd62728, 0x9467bd, 0x8c564b, 0xe377c2, 0x7f7f7f, 0xbcbd22, 0x17becf];
export const linkColor = (i) => TAB10[i % TAB10.length];
const mat4 = (o) => new THREE.Matrix4().set(...o, 0, 0, 0, 1);

export class Viewer {
  constructor(el, on) {
    this.on = on; // { select(link, i, additive), move(link, i, xyz), moved(), surface(link, xyz) }
    this.opacity = 0.7; this.show = { spheres: true, robot: true, collision: false }; this.links = new Map(); this.sel = null;
    const r = (this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true }));
    r.setPixelRatio(Math.min(2, devicePixelRatio)); el.append(r.domElement); this.el = el;
    this.scene = new THREE.Scene();
    this.cam = new THREE.PerspectiveCamera(45, 1, 0.01, 100); this.cam.up.set(0, 0, 1); this.cam.position.set(1.5, -1.5, 1.2);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x555048, 2.2)); const sun = new THREE.DirectionalLight(0xffffff, 1.8); sun.position.set(2, -3, 5); this.scene.add(sun);
    this.orbit = new OrbitControls(this.cam, r.domElement); this.orbit.addEventListener("change", () => this.draw());
    this.ball = new THREE.IcosahedronGeometry(1, 4); this.proxy = new THREE.Object3D();
    this.mark = new THREE.Mesh(this.ball, new THREE.MeshStandardMaterial({ color: 0x33ffcc, emissive: 0x0c4034, transparent: true, opacity: 0.85, roughness: 0.6 })); this.proxy.add(this.mark);
    const g = (this.gizmo = new TransformControls(this.cam, r.domElement)); g.setSpace("local"); g.setSize(0.8); this.scene.add(g.getHelper());
    g.addEventListener("change", () => this.draw());
    g.addEventListener("dragging-changed", (e) => { this.orbit.enabled = !e.value; if (!e.value) { this.dragged = performance.now(); on.moved(); } });
    g.addEventListener("objectChange", () => this.sel && on.move(this.sel.link, this.sel.i, this.proxy.position.toArray()));
    let down = null; // where a click or tap may be starting; a second finger makes it a pinch
    r.domElement.addEventListener("pointerdown", (e) => { down = e.isPrimary ? [e.clientX, e.clientY] : null; });
    r.domElement.addEventListener("pointercancel", () => { down = null; });
    r.domElement.addEventListener("pointerup", (e) => { if (down && e.button === 0 && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < (e.pointerType === "touch" ? 10 : 4) && !(performance.now() - this.dragged < 100)) this.click(e); down = null; });
    new ResizeObserver(() => this.resize()).observe(el); this.resize();
  }
  resize() { const w = this.el.clientWidth || 1, h = this.el.clientHeight || 1; this.renderer.setSize(w, h); this.cam.aspect = w / h; this.cam.updateProjectionMatrix(); this.draw(); }
  draw() { if (!this.raf) this.raf = requestAnimationFrame(() => { this.raf = 0; this.renderer.render(this.scene, this.cam); }); }

  /** parts: Map(link -> { visual: Object3D[], collision: Object3D[] }) already placed in the link frame */
  setRobot(robot, parts, q) {
    this.select(null);
    if (this.root) { this.scene.remove(this.root, this.grid); this.root.traverse((o) => { if (o.isInstancedMesh) o.dispose(); if (o.geometry && o.geometry !== this.ball) o.geometry.dispose(); }); }
    this.robot = robot; this.links.clear(); this.root = new THREE.Group();
    robot.links.forEach((l, i) => {
      const j = robot.parentJoint.get(l.name), frame = new THREE.Group(), L = { frame, joint: j, base: j && mat4(j.origin), visual: new THREE.Group(), collision: new THREE.Group(), spheres: null, color: linkColor(i) };
      frame.matrixAutoUpdate = false; if (j) this.links.get(j.parent).frame.add(frame); else this.root.add(frame);
      const p = parts.get(l.name); L.visual.add(...(p.visual.length ? p.visual : p.collision.map((o) => o.clone()))); L.collision.add(...p.collision); frame.add(L.visual, L.collision);
      L.collision.traverse((o) => { if (o.isMesh) o.material = new THREE.MeshStandardMaterial({ color: L.color, wireframe: true, transparent: true, opacity: 0.35 }); });
      this.links.set(l.name, L);
    });
    this.scene.add(this.root); this.refresh(); this.pose(q); this.fit();
  }
  pose(q) {
    const R = new THREE.Matrix4(), a = new THREE.Vector3();
    for (const L of this.links.values()) {
      if (!L.joint) continue;
      L.frame.matrix.copy(L.base);
      if (L.joint.moves) { const [k, m, b] = L.joint.drive, v = q[k] * m + b; a.fromArray(L.joint.axis); L.frame.matrix.multiply(L.joint.type === "prismatic" ? R.makeTranslation(a.x * v, a.y * v, a.z * v) : R.makeRotationAxis(a, v)); }
      L.frame.matrixWorldNeedsUpdate = true;
    }
    this.draw();
  }
  fit() {
    this.root.updateMatrixWorld(true); const box = new THREE.Box3(); for (const L of this.links.values()) box.expandByObject(L.visual);
    if (box.isEmpty()) return;
    const c = box.getCenter(new THREE.Vector3()), s = box.getSize(new THREE.Vector3()).length() || 1, d = new THREE.Vector3(1, -1.1, 0.6).normalize();
    this.orbit.target.copy(c); this.cam.position.copy(c).addScaledVector(d, s * 1.35); this.cam.near = s / 500; this.cam.far = s * 50; this.cam.updateProjectionMatrix(); this.orbit.update();
    this.scene.remove(this.grid); const cell = 10 ** Math.round(Math.log10(s / 12)), n = Math.max(10, 2 * Math.ceil((1.2 * s) / cell / 2) * 2);
    this.grid = new THREE.GridHelper(n * cell, n, 0x6b6353, 0x35332e); this.grid.rotation.x = Math.PI / 2; this.grid.position.z = Math.min(0, box.min.z); this.scene.add(this.grid); this.draw();
  }

  setSpheres(link, S) {
    const L = this.links.get(link), n = S?.length ?? 0;
    if (!L.spheres || L.spheres.instanceMatrix.count < n) {
      if (L.spheres) { L.frame.remove(L.spheres); L.spheres.material.dispose(); L.spheres.dispose(); }
      L.spheres = new THREE.InstancedMesh(this.ball, new THREE.MeshStandardMaterial({ color: L.color, roughness: 0.65 }), Math.max(8, n * 2)); L.spheres.userData.link = link; L.frame.add(L.spheres); this.refresh();
    }
    L.spheres.count = n; L.S = S ?? []; for (let i = 0; i < n; i++) this.place(L, i);
    L.spheres.instanceMatrix.needsUpdate = true; L.spheres.boundingSphere = null; this.draw();
  }
  place(L, i) {
    const [x, y, z, r] = L.S[i], hide = this.sel && this.links.get(this.sel.link) === L && this.sel.i === i; // the highlight stands in for a selected sphere
    L.spheres.setMatrixAt(i, new THREE.Matrix4().makeScale(hide ? 0 : r, hide ? 0 : r, hide ? 0 : r).setPosition(x, y, z));
  }
  select(sel) {
    const old = this.sel; this.sel = sel; this.gizmo.detach(); this.proxy.removeFromParent();
    if (old && this.links.has(old.link)) this.setSpheres(old.link, this.links.get(old.link).S);
    if (sel) { const L = this.links.get(sel.link), s = L.S[sel.i]; this.setSpheres(sel.link, L.S); L.frame.add(this.proxy); this.proxy.position.set(s[0], s[1], s[2]); this.mark.scale.setScalar(s[3]); if (this.show.spheres) this.gizmo.attach(this.proxy); }
    this.draw();
  }
  refresh() {
    for (const L of this.links.values()) {
      L.visual.visible = this.show.robot; L.collision.visible = this.show.collision;
      if (L.spheres) { L.spheres.visible = this.show.spheres; const m = L.spheres.material; m.opacity = this.opacity; m.transparent = this.opacity < 1; m.needsUpdate = true; }
    }
    this.proxy.visible = this.show.spheres; if (!this.show.spheres) this.gizmo.detach(); else if (this.sel) this.gizmo.attach(this.proxy);
    this.draw();
  }
  click(e) {
    if (!this.root) return;
    const b = this.renderer.domElement.getBoundingClientRect(), ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - b.left) / b.width) * 2 - 1, 1 - ((e.clientY - b.top) / b.height) * 2), this.cam);
    if (e.shiftKey) { // shift+click: a point on the robot's surface
      let best = null; for (const [link, L] of this.links) { const h = ray.intersectObjects([L.visual], true)[0]; if (h && (!best || h.distance < best.d)) best = { d: h.distance, link, p: L.frame.worldToLocal(h.point.clone()).toArray() }; }
      if (best) this.on.surface(best.link, best.p);
      return;
    }
    if (!this.show.spheres) return;
    const h = ray.intersectObjects([...this.links.values()].map((L) => L.spheres).filter((m) => m?.count), false)[0], own = this.sel && ray.intersectObject(this.mark, false)[0];
    if (own && !(h && h.distance < own.distance)) return;
    this.on.select(h ? h.object.userData.link : null, h?.instanceId);
  }
}
