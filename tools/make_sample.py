"""Builds web/samples/fr3.zip from an FR3 URDF generated from Franka's franka_description (Apache 2.0).

  python3 tools/make_sample.py <robot.urdf> <LICENSE> <NOTICE>

The visual meshes are far more precise than a preview needs. Their coordinates are rounded to about 1/50000 of the part's
size and repeated vertices are merged, which makes the zip several times smaller. No triangle is dropped, and the
collision meshes are copied as they are.
"""
import math, re, sys, zipfile
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "web/samples/fr3.zip"
CHANGES = "\nChanges made for this sample: mesh paths in the URDF were rewritten, and the coordinates of the visual meshes were\nrounded and repeated vertices merged. The collision meshes are unmodified.\n"


def short(x, places):
    t = f"{x:.{places}f}"
    t = t.rstrip("0").rstrip(".") if places else t
    return "0" if t == "-0" else t


def slim(text):
    """Round and merge the positions and normals of every mesh in a Collada file."""
    def mesh(m):
        s, remap = m[0], {}
        for src in re.findall(r'<source id="[^"]+".*?</source>', s, re.S):
            sid = re.match(r'<source id="([^"]+)"', src)[1]
            nums = [float(x) for x in re.search(r"<float_array[^>]*>([^<]*)<", src)[1].split()]
            pts = list(zip(*[iter(nums)] * 3))
            places = 2 if "normals" in sid else max(0, math.ceil(-math.log10(max(max(c) - min(c) for c in zip(*pts)) / 5e4)))
            ids, idx = {}, []
            for p in pts:
                idx.append(ids.setdefault(tuple(short(x, places) for x in p), len(ids)))
            remap[sid] = idx
            new = re.sub(r"(<float_array[^>]*count=\")\d+(\"[^>]*>)[^<]*", lambda a: f"{a[1]}{len(ids) * 3}{a[2]}{' '.join(' '.join(p) for p in ids)}", src)
            s = s.replace(src, re.sub(r'(<accessor[^>]*count=")\d+', lambda a: f"{a[1]}{len(ids)}", new))
        verts = re.search(r'<vertices id="([^"]+)">\s*<input semantic="POSITION" source="#([^"]+)"', s)
        remap[verts[1]] = remap[verts[2]]

        def tris(t):
            ins = sorted((int(o), src) for src, o in re.findall(r'<input semantic="\w+" source="#([^"]+)" offset="(\d+)"', t[0]))
            assert [o for o, _ in ins] == list(range(len(ins)))
            maps = [remap[src] for _, src in ins]
            return re.sub(r"<p>([^<]*)</p>", lambda p: "<p>" + " ".join(str(maps[i % len(maps)][int(x)]) for i, x in enumerate(p[1].split())) + "</p>", t[0])
        return re.sub(r"<triangles.*?</triangles>", tris, s, flags=re.S)
    return re.sub(r"<mesh>.*?</mesh>", mesh, text, flags=re.S)


if __name__ == "__main__":
    urdf, license, notice = map(Path, sys.argv[1:4])
    text, root = urdf.read_text(), "franka_description/"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(set(re.findall(r'filename="([^"]+)"', text))):
            name = "/".join(Path(f).parts[-2:])  # visual/link0.dae
            src = urdf.parent / f
            z.writestr(f"{root}meshes/{name}", slim(src.read_text()) if src.suffix == ".dae" else src.read_bytes())
            text = text.replace(f'"{f}"', f'"package://franka_description/meshes/{name}"')
        z.writestr(root + "urdf/fr3.urdf", text)
        z.writestr(root + "LICENSE", license.read_text())
        z.writestr(root + "NOTICE", notice.read_text() + CHANGES)
    print(OUT, OUT.stat().st_size, "bytes")
