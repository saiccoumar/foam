"""Writes the good and bad zips the browser test loads. Usage: make_zips.py <out dir> [foam checkout]"""
import io, sys, zipfile
from pathlib import Path

out, sample = Path(sys.argv[1]), Path(__file__).with_name("arm.zip")
out.mkdir(parents=True, exist_ok=True)
src = zipfile.ZipFile(sample)
base = {n: src.read(n) for n in src.namelist()}
U = "arm_description/urdf/arm.urdf"


def put(name, files, **kw):
    with zipfile.ZipFile(out / name, "w", kw.get("method", zipfile.ZIP_DEFLATED)) as z:
        for n, d in files.items():
            z.writestr(n, d)


def edit(name, *subs):
    t = base[U].decode()
    for a, b in subs:
        assert a in t, a
        t = t.replace(a, b)
    put(name, {**base, U: t})


put("ok_stored.zip", base, method=zipfile.ZIP_STORED)
put("ok_flat.zip", {n.split("/")[-1]: d for n, d in base.items()})
put("ok_two_urdfs.zip", {**base, "arm_description/urdf/other.urdf": base[U]})
edit("ok_harmless.zip", ("</robot>", '<!-- <xacro:include filename="x"/> --><material name="odd"><color rgba="1 0 0"/></material></robot>'))
(out / "bad_notzip.zip").write_bytes(b"hello, this is not a zip" * 20)
whole = sample.read_bytes()
(out / "bad_truncated.zip").write_bytes(whole[: len(whole) // 2])
i = whole.find(b"meshes/base.stl") + 200
(out / "bad_corrupt.zip").write_bytes(whole[:i] + bytes(b ^ 255 for b in whole[i : i + 40]) + whole[i + 40 :])
put("bad_empty.zip", {})
put("bad_nourdf.zip", {n: d for n, d in base.items() if n != U})
put("bad_xacro.zip", {"robot.urdf.xacro": "<robot/>"})
put("bad_xacro_inside.zip", {**base, U: base[U].replace(b"</robot>", b"<xacro:macro name='a'/></robot>")})
put("bad_missing.zip", {n: d for n, d in base.items() if "wrist" not in n and "palm" not in n})
put("bad_mesh.zip", {**base, "arm_description/meshes/palm.stl": b"garbage"})
edit("bad_xml.zip", ("</robot>", ""))
edit("bad_root.zip", ("<robot name", "<sdf name"), ("</robot>", "</sdf>"))
edit("bad_format.zip", ("palm.stl", "palm.step"))
edit("bad_joint.zip", ('<child link="wrist"/>', '<child link="nope"/>'))
edit("bad_loop.zip", ('<child link="shoulder"/>', '<child link="base"/>'))
edit("bad_nocollision.zip", ("<collision>", "<other>"), ("</collision>", "</other>"))
edit("bad_numbers.zip", ('xyz="0 0 0.215"', 'xyz="0 zero 0.215"'))
if len(sys.argv) > 2:
    A = Path(sys.argv[2]) / "assets"
    for name, urdf, dirs in [("panda", "panda.urdf", ["meshes"]), ("fetch", None, ["."]), ("yam", None, ["."]), ("baxter", None, ["."])]:
        root = A / name
        with zipfile.ZipFile(out / f"robot_{name}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for f in sorted(root.rglob("*")):
                if f.is_file() and f.suffix.lower() in (".stl", ".obj", ".dae", ".png", ".jpg", ".mtl") or f.suffix == ".urdf" and "spherized" not in f.name:
                    z.write(f, f.relative_to(root))
print("\n".join(f"{p.name} {p.stat().st_size}" for p in sorted(out.iterdir())))
