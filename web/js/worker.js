// Runs jobs off the main thread, or owns the GPU for the workers that do. A GPU failure reruns the job on the CPU backend.
import { CpuBackend } from "./cpu.js";
import { GpuBackend } from "./gpu.js";
import { RemoteBackend, serve } from "./remote.js";
import { spherize } from "./pipeline.js";
import { count } from "./srdf.js";

let be = null;
const JOBS = { spherize: (m, on) => spherize(m.item, m.params, on), srdf: (m, on) => count(m.robot, m.options, on) };

onmessage = async ({ data: m }) => {
  if (m.type === "init") {
    let why = "";
    if (m.device === "remote") be = new RemoteBackend(m.port, m.latency);
    else if (m.device !== "cpu") try { be = await GpuBackend.create(m.device === "gpu"); } catch (e) { why = e.message; }
    be ||= new CpuBackend();
    postMessage({ type: "ready", device: be.name, why, latency: be.latency });
    return;
  }
  if (m.type === "serve") { serve(m.port, be); return; }
  if (m.type === "lost") { be.lost?.(m.why); return; }
  const reply = (r) => postMessage({ id: m.id, device: be.name, ...r });
  const on = be; // several jobs share one GPU, and each must notice for itself that it failed
  try {
    try { reply({ result: await JOBS[m.type](m, on) }); }
    catch (e) {
      if (on.name !== "gpu" || !(on.dev.gone || /WebGPU|GPU|device/i.test(e.message))) throw e;
      if (be === on) { console.warn("GPU failed, using the CPU:", e.message); be = new CpuBackend(); }
      reply({ result: await JOBS[m.type](m, be), fellBack: e.message });
    }
  } catch (e) { reply({ error: e.message || String(e) }); }
};
