// Mesh files -> three.js objects and triangle soups in raw file coordinates (as RViz reads them).
import * as THREE from "three";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { ColladaLoader } from "three/addons/loaders/ColladaLoader.js";

export const FORMATS = ["stl", "obj", "dae"];
export const ext = (p) => p.split(".").pop().toLowerCase();

/** `texture(path)` maps an image reference inside the file to a URL (or null). */
export function parseMesh(path, bytes, texture = () => null) {
  const buf = bytes.slice().buffer, text = () => new TextDecoder().decode(bytes);
  let obj, own = false;
  if (ext(path) === "stl") obj = new THREE.Mesh(new STLLoader().parse(buf));
  else if (ext(path) === "obj") obj = new OBJLoader().parse(text().replace(/^[lp]\s.*$/gm, "")); // one stray line element makes OBJLoader drop every face
  else {
    const man = new THREE.LoadingManager(); man.setURLModifier((u) => (/^(data|blob):/.test(u) ? u : texture(decodeURIComponent(u)) || "data:,"));
    const r = new ColladaLoader(man).parse(text(), "");
    if (!r?.scene) throw new Error("not a readable Collada file");
    obj = r.scene; obj.rotation.set(0, 0, 0); // undo the loader's up-axis correction, keep its unit scale
    own = true;
  }
  obj.updateMatrixWorld(true);
  let n = 0; obj.traverse((o) => { if (o.isMesh) n += (o.geometry.index ?? o.geometry.attributes.position)?.count ?? 0; });
  if (n < 3) throw new Error("no triangles in the file");
  return { obj, own };
}

export function soupOf(obj, matrix) {
  const out = [], v = new THREE.Vector3(), m = new THREE.Matrix4();
  obj.traverse((o) => {
    if (!o.isMesh) return;
    const p = o.geometry.attributes.position, ix = o.geometry.index, n = Math.floor((ix ?? p).count / 3) * 3;
    m.multiplyMatrices(matrix, o.matrixWorld); const flip = m.determinant() < 0; // mirrored scales turn triangles inside out
    for (let i = 0; i < n; i++) { const k = flip ? i - (i % 3) + [0, 2, 1][i % 3] : i; v.fromBufferAttribute(p, ix ? ix.getX(k) : k).applyMatrix4(m); out.push(v.x, v.y, v.z); }
  });
  return Float64Array.from(out);
}
