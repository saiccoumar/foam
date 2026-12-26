// Minimal zip reader/writer on top of the browser's DecompressionStream.
const MAX_TOTAL = 1 << 30, MAX_FILES = 20000;
export class ZipError extends Error {}

const CRC = new Uint32Array(256).map((_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n; });
export function crc32(b) { let c = ~0; for (let i = 0; i < b.length; i++) c = CRC[(c ^ b[i]) & 255] ^ (c >>> 8); return ~c >>> 0; }

/** "a\\b/./../c" -> "a/c"; null if the path leaves the archive. */
export function normalize(p) {
  const out = [];
  for (const s of p.replace(/\\/g, "/").split("/")) { if (!s || s === ".") continue; if (s === "..") { if (!out.length) return null; out.pop(); } else out.push(s); }
  return out.join("/");
}

/** ArrayBuffer -> Map(path -> { name, method, crc, size, raw }). Contents are inflated on demand by `read`. */
export function openZip(buf) {
  const v = new DataView(buf), u = new Uint8Array(buf), n = buf.byteLength;
  let e = -1;
  for (let i = n - 22; i >= Math.max(0, n - 65557); i--) if (v.getUint32(i, true) === 0x06054b50) { e = i; break; }
  if (n < 22 || e < 0) throw new ZipError("This file is not a zip archive, or it is cut off.");
  const count = v.getUint16(e + 10, true); let at = v.getUint32(e + 16, true), total = 0;
  if (count === 0xffff || at === 0xffffffff) throw new ZipError("Zip64 archives are not supported. Please make a smaller zip.");
  if (count > MAX_FILES) throw new ZipError(`The archive holds ${count} files; the limit is ${MAX_FILES}.`);
  const files = new Map();
  try {
    for (let i = 0; i < count; i++) {
      if (v.getUint32(at, true) !== 0x02014b50) throw new RangeError();
      const flag = v.getUint16(at + 8, true), method = v.getUint16(at + 10, true), crc = v.getUint32(at + 16, true), csize = v.getUint32(at + 20, true), size = v.getUint32(at + 24, true);
      const nl = v.getUint16(at + 28, true), xl = v.getUint16(at + 30, true), cl = v.getUint16(at + 32, true), off = v.getUint32(at + 42, true);
      const raw = new TextDecoder().decode(u.subarray(at + 46, at + 46 + nl)); at += 46 + nl + xl + cl;
      if (/[\\/]$/.test(raw)) continue;
      const name = normalize(raw);
      if (!name || /(^|\/)(__MACOSX\/|\.DS_Store$|\._)/.test(name)) continue;
      if (flag & 1) throw new ZipError("The archive is password protected.");
      if (method !== 0 && method !== 8) throw new ZipError(`"${name}" uses a compression method that is not supported (only store and deflate are).`);
      if ((total += size) > MAX_TOTAL) throw new ZipError("The archive unpacks to more than 1 GB.");
      if (v.getUint32(off, true) !== 0x04034b50) throw new RangeError();
      const s = off + 30 + v.getUint16(off + 26, true) + v.getUint16(off + 28, true);
      if (s + csize > n) throw new RangeError();
      files.set(name, { name, method, crc, size, raw: u.subarray(s, s + csize) });
    }
  } catch (x) { if (x instanceof RangeError) throw new ZipError("The archive is damaged and cannot be read."); throw x; }
  if (!files.size) throw new ZipError("The archive is empty.");
  return files;
}

export async function read(f) {
  if (f.data) return f.data;
  let d = f.raw;
  if (f.method === 8) {
    d = new Uint8Array(f.size); let at = 0;
    try {
      const r = new Blob([f.raw]).stream().pipeThrough(new DecompressionStream("deflate-raw")).getReader();
      for (;;) { const { done, value } = await r.read(); if (done) break; if (at + value.length > f.size) { r.cancel(); throw 0; } d.set(value, at); at += value.length; }
    } catch { at = -1; }
    if (at !== f.size) throw new ZipError(`"${f.name}" is damaged inside the archive.`);
  }
  if (crc32(d) !== f.crc) throw new ZipError(`"${f.name}" is damaged inside the archive.`);
  return (f.data = d);
}

export const entry = (name, text) => { const raw = new TextEncoder().encode(text); return { name, method: 0, crc: crc32(raw), size: raw.length, raw }; };

/** Entries keep their original compressed bytes, so repacking is instant. */
export function writeZip(files) {
  const entries = [...files];
  const parts = [], dir = []; let off = 0;
  const now = new Date(), time = (now.getHours() << 11) | (now.getMinutes() << 5) | (now.getSeconds() >> 1), date = ((now.getFullYear() - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate();
  for (const f of entries) {
    const name = new TextEncoder().encode(f.name), h = new DataView(new ArrayBuffer(30)), c = new DataView(new ArrayBuffer(46));
    h.setUint32(0, 0x04034b50, true); c.setUint32(0, 0x02014b50, true); c.setUint16(4, 20, true);
    for (const [d, o] of [[h, 4], [c, 6]]) {
      d.setUint16(o, 20, true); d.setUint16(o + 2, 0x800, true); d.setUint16(o + 4, f.method, true); d.setUint16(o + 6, time, true); d.setUint16(o + 8, date, true);
      d.setUint32(o + 10, f.crc, true); d.setUint32(o + 14, f.raw.length, true); d.setUint32(o + 18, f.size, true); d.setUint16(o + 22, name.length, true);
    }
    c.setUint32(42, off, true);
    parts.push(h.buffer, name, f.raw); dir.push(c.buffer, name); off += 30 + name.length + f.raw.length;
  }
  const size = dir.reduce((a, b) => a + b.byteLength, 0), e = new DataView(new ArrayBuffer(22));
  e.setUint32(0, 0x06054b50, true); e.setUint16(8, entries.length, true); e.setUint16(10, entries.length, true); e.setUint32(12, size, true); e.setUint32(16, off, true);
  return new Blob([...parts, ...dir, e.buffer], { type: "application/zip" });
}
