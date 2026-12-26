"""Builds arm.zip, the small made-up robot the tests load and break: a 6-joint arm with a gripper.

Needs numpy and trimesh:  python3 tools/tests/make_arm.py
"""
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from trimesh.creation import revolve
from trimesh.transformations import rotation_matrix, translation_matrix

OUT = Path(__file__).with_name("arm.zip")
X, Y = [1, 0, 0], [0, 1, 0]


def lathe(*profile, n=36):
    return revolve(np.array(profile, float), sections=n)


def at(m, xyz=(0, 0, 0), axis=None, deg=0):
    m = m.copy()
    if axis:
        m.apply_transform(rotation_matrix(np.radians(deg), axis))
    m.apply_transform(translation_matrix(xyz))
    return m


def barrel(r, h, c=0.012):
    """Chamfered cylinder along z, centred."""
    return lathe((0, -h / 2), (r - c, -h / 2), (r, -h / 2 + c), (r, h / 2 - c), (r - c, h / 2), (0, h / 2))


def tube(r0, r1, h):
    """Tapered arm segment from z=0 to z=h with a slight waist."""
    return lathe((0, 0), (r0, 0), (r0 * 0.86, h * 0.3), (r1 * 0.9, h * 0.75), (r1, h), (0, h))


def join(*parts):
    return trimesh.util.concatenate(parts)


MESHES = {
    "base": lathe((0, 0), (0.115, 0), (0.115, 0.03), (0.085, 0.06), (0.075, 0.15), (0, 0.15)),
    "shoulder": join(at(barrel(0.072, 0.13)), at(barrel(0.066, 0.17), (0, 0, 0.09), X, 90)),
    "upper_arm": join(at(barrel(0.062, 0.12), (0, 0, 0), X, 90), at(tube(0.056, 0.046, 0.34)), at(barrel(0.056, 0.13), (0, 0, 0.36), X, 90)),
    "forearm": join(at(barrel(0.05, 0.1), (0, 0, 0), X, 90), at(tube(0.046, 0.036, 0.27), (0.03, 0, 0)), at(barrel(0.042, 0.07), (0.03, 0, 0.28))),
    "wrist": join(at(barrel(0.036, 0.1), (0, 0, 0), X, 90), at(barrel(0.034, 0.09), (0, 0, 0.045))),
    "palm": at(trimesh.creation.box((0.06, 0.15, 0.05)), (0, 0, 0.045)),
}
COLOR = {"dark": "0.24 0.24 0.25 1", "bone": "0.85 0.82 0.72 1"}


def geom(kind, inner, xyz="0 0 0", mat=None):
    m = f'\n      <material name="{mat}"/>' if mat else ""
    return f'    <{kind}>\n      <origin xyz="{xyz}" rpy="0 0 0"/>\n      <geometry>{inner}</geometry>{m}\n    </{kind}>\n'


def link(name, inner="", xyz="0 0 0", mat="bone"):
    return f'  <link name="{name}">\n' + geom("visual", inner, xyz, mat) + geom("collision", inner, xyz) + "  </link>\n" if inner else f'  <link name="{name}"/>\n'


def mesh(f):
    return f'<mesh filename="package://arm_description/meshes/{f}.stl"/>'


def joint(name, kind, a, b, xyz, axis="0 0 1", lim=None, extra=""):
    lim = f'\n    <limit lower="{lim[0]}" upper="{lim[1]}" effort="50" velocity="2"/>' if lim else ""
    return f'  <joint name="{name}" type="{kind}">\n    <parent link="{a}"/>\n    <child link="{b}"/>\n    <origin xyz="{xyz}" rpy="0 0 0"/>\n    <axis xyz="{axis}"/>{lim}{extra}\n  </joint>\n'


finger = '<box size="0.022 0.016 0.08"/>'
urdf = '<?xml version="1.0"?>\n<robot name="arm">\n' + "".join(f'  <material name="{k}"><color rgba="{v}"/></material>\n' for k, v in COLOR.items()) + "".join([
    link("base", mesh("base"), mat="dark"), link("shoulder", mesh("shoulder")), link("upper_arm", mesh("upper_arm")),
    link("forearm", mesh("forearm")), link("wrist", mesh("wrist"), mat="dark"), link("flange", '<cylinder radius="0.03" length="0.03"/>', mat="dark"),
    link("palm", mesh("palm")), link("finger_left", finger, "0 0 0.04", "dark"), link("finger_right", finger, "0 0 0.04", "dark"), link("tool"),
    joint("j1", "revolute", "base", "shoulder", "0 0 0.215", "0 0 1", (-2.9, 2.9)),
    joint("j2", "revolute", "shoulder", "upper_arm", "0 0 0.09", "0 1 0", (-1.2, 2.0)),
    joint("j3", "revolute", "upper_arm", "forearm", "0 0 0.36", "0 1 0", (-0.3, 2.5)),
    joint("j4", "revolute", "forearm", "wrist", "0.03 0 0.35", "0 1 0", (-1.9, 1.9)),
    joint("j5", "continuous", "wrist", "flange", "0 0 0.105"),
    joint("palm_mount", "fixed", "flange", "palm", "0 0 0"),
    joint("grip", "prismatic", "palm", "finger_left", "0 0.01 0.07", "0 1 0", (0, 0.05)),
    joint("grip_mirror", "prismatic", "palm", "finger_right", "0 -0.01 0.07", "0 -1 0", (0, 0.05), '\n    <mimic joint="grip"/>'),
    joint("tool_mount", "fixed", "palm", "tool", "0 0 0.15"),
]) + "</robot>\n"

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("arm_description/urdf/arm.urdf", urdf)
        for name, m in MESHES.items():
            z.writestr(f"arm_description/meshes/{name}.stl", m.export(file_type="stl"))
    print(OUT, OUT.stat().st_size, "bytes")
