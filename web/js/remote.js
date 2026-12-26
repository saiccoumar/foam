// The GPU backend as seen from another worker. One worker owns the GPU; the rest run the serial parts of each job on their
// own cores and send their kernels to it through a port, so no link waits for another link's JavaScript.
import { CpuBackend } from "./cpu.js";
import { tiny } from "./gpu.js";

export class RemoteBackend {
  name = "gpu";
  constructor(port, latency) {
    this.dev = {}; this.latency = latency; this.link = { port, id: 0, calls: new Map() };
    port.onmessage = ({ data: m }) => { const c = this.link.calls.get(m.id); this.link.calls.delete(m.id); if (m.error) c?.no(new Error(m.error)); else c?.ok(m.result); };
  }
  call(op, args) {
    if (this.dev.gone) return Promise.reject(new Error(`WebGPU: ${this.dev.gone}`));
    const { port, calls } = this.link, id = ++this.link.id;
    return new Promise((ok, no) => { calls.set(id, { ok, no }); port.postMessage({ id, op, on: this.on, args }); });
  }
  /** The GPU worker died: fail everything that is waiting for it. */
  lost(why) { this.dev.gone = why; for (const c of this.link.calls.values()) c.no(new Error(`WebGPU: ${why}`)); this.link.calls.clear(); }
  session(bvh, samples) {
    const s = Object.create(this), { port } = this.link;
    s.on = ++this.link.id; s.cpu = new CpuBackend().session(bvh, samples); s.end = () => port.postMessage({ close: s.on });
    port.postMessage({ open: s.on, bvh: { nodes: bvh.nodes, tris: bvh.tris }, samples });
    return s;
  }
  converge(...a) { return this.call("converge", a); }
  cover(...a) { return this.call("cover", a); }
  refit(...a) { return this.call("refit", a); }
  collide(...a) { return this.call("collide", a); }
  async triBox(...a) { return tiny(a[2].length / 2, this.latency) ? new CpuBackend().triBox(...a) : this.call("triBox", a); }
  async nearest(...a) { return tiny(a[2].length, this.latency) ? new CpuBackend().nearest(...a) : this.call("nearest", a); }
}

/** The GPU worker's end: run the kernels that arrive on `port`. */
export function serve(port, be) {
  const open = new Map();
  port.onmessage = async ({ data: m }) => {
    try {
      if (m.open) { open.set(m.open, be.session(m.bvh, m.samples)); return; }
      if (m.close) { open.get(m.close)?.end(); open.delete(m.close); return; }
      const on = m.on ? open.get(m.on) : be; if (!on) throw new Error("the mesh is not on the GPU");
      port.postMessage({ id: m.id, result: await on[m.op](...m.args) });
    } catch (e) { const why = e.message || String(e); port.postMessage({ id: m.id, error: /WebGPU/.test(why) ? why : `WebGPU: ${why}` }); }
  };
}
