// Spreads jobs over CPU workers, one per core. With a GPU, one extra worker owns it and runs everybody's kernels (remote.js).
export class Pool {
  constructor(device = "auto") { this.wanted = device; this.all = new Set(); this.queue = []; this.workers = []; this.busy = new Map(); this.id = 0; this.size = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1)); this.ready = this.start(device); }
  /** Resolves with the worker once it is ready; it takes jobs only after it joins this.workers. */
  spawn(device, extra = {}, transfer = []) {
    return new Promise((ok, no) => {
      const w = new Worker(new URL("./worker.js", import.meta.url), { type: "module" }); w.load = 0; this.all.add(w);
      w.onerror = (e) => {
        const why = e.message || "a worker crashed"; no(new Error(why));
        if (w === this.gpu) for (const x of this.workers) x.postMessage({ type: "lost", why });
        for (const [id, j] of this.busy) if (j.w === w) { this.busy.delete(id); w.load--; j.no(new Error(why)); }
      };
      w.onmessage = ({ data: m }) => {
        if (!this.all.has(w)) return; // stopped
        if (m.type === "ready") { this.why ||= m.why; w.device = m.device; w.latency = m.latency; ok(w); return; }
        const j = this.busy.get(m.id); if (!j) return;
        this.busy.delete(m.id); w.load--; w.device = m.device;
        if (m.device === "cpu" && this.device !== "cpu") { this.device = "cpu"; this.onfallback?.(m.fellBack); }
        if (m.error) j.no(new Error(m.error)); else j.ok(m.result);
        this.pump();
      };
      w.postMessage({ type: "init", device, ...extra }, transfer);
    });
  }
  async start(device) {
    const first = await this.spawn(device); this.device = first.device;
    if (first.device === "gpu") this.gpu = first; else this.workers.push(first);
    this.workers.push(...await Promise.all(Array.from({ length: this.size - this.workers.length }, () => this.helper())));
    this.pump(); return this.device;
  }
  helper() {
    if (!this.gpu) return this.spawn("cpu");
    const { port1, port2 } = new MessageChannel(); this.gpu.postMessage({ type: "serve", port: port1 }, [port1]);
    return this.spawn("remote", { port: port2, latency: this.gpu.latency }, [port2]);
  }
  /** Background jobs wait until no other job is queued. */
  run(type, msg, background = false) { return new Promise((ok, no) => { this.queue.push({ type, msg, ok, no, background }); this.pump(); }); }
  clear(only = () => true) { const out = this.queue.filter(only); this.queue = this.queue.filter((j) => !out.includes(j)); for (const j of out) j.no(new Error("cancelled")); }
  /** Drop every job, running ones too, and start over with fresh workers: a busy worker cannot be interrupted. */
  stop() {
    const jobs = [...this.queue, ...this.busy.values()];
    for (const w of this.all) w.terminate();
    this.all.clear(); this.busy.clear(); this.queue = []; this.workers = []; this.gpu = null;
    for (const j of jobs) j.no(new Error("cancelled"));
    return (this.ready = this.start(this.wanted));
  }
  pump() {
    const most = Math.ceil(16 / this.size); // jobs per worker that keep the GPU fed
    while (this.queue.length) {
      const w = this.workers.filter((x) => x.load < (x.device === "gpu" ? most : 1)).sort((a, b) => a.load - b.load)[0]; if (!w) return;
      const j = this.queue.splice(Math.max(0, this.queue.findIndex((x) => !x.background)), 1)[0], id = ++this.id; w.load++; j.w = w; this.busy.set(id, j); w.postMessage({ id, type: j.type, ...j.msg });
    }
  }
}
