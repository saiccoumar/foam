# web-foam

[foam](https://github.com/CoMMALab/foam) in the browser: drop in a zip with a URDF and its meshes, get the collision geometry as spheres, fix them by hand in 3D, and download the spherized URDF and an SRDF. It is a static page. Nothing is uploaded, and there is no build step.

```bash
python3 tools/serve.py        # http://localhost:8000
```

Pushing to `main` publishes `web/` with GitHub Pages (repo Settings → Pages → Source: "GitHub Actions").

## Using it

1. **Open a zip** with one `.urdf` and the STL, OBJ or DAE files it refers to. `package://`, `file://` and relative paths all work. If a zip holds several URDFs you can pick one. Bad input is rejected with a popup that says what is wrong: missing meshes, xacro files, broken XML, loops, no collision geometry and so on.
2. **Spherize.** Depth, max branch, volume ratio, manifold leaves, simplify ratio, shrinkage and the per-link budget scale mean the same as in foam. Only links whose settings changed are redone. The **? help** button explains each one.
3. **Edit.** Click a sphere to move it, resize it, duplicate it or delete it. Shift+click the robot to add one there. Everything can be undone.
4. **Export** `.urdf`, `.srdf`, or your zip with both added. The level shown is the one exported.

Settings live in the URL. `#dev=cpu` or `#dev=gpu` forces a backend; otherwise WebGPU is used when there is a real GPU, and CPU workers when there is not or when the GPU fails.

## How it works

| stage | foam | here |
|---|---|---|
| 1 manifold | `manifold` binary | port; triangle/voxel tests and closest points on the GPU |
| 2 simplify | `simplify` binary | port; CPU only, since each edge collapse depends on the last |
| 3 sphere tree | `makeTreeMedial` | parallel medial sphere tree, below |
| SRDF | `generate_srdf.py` | port; kinematics and collisions on the GPU, 100,000 poses instead of 10,000, which finds rare collisions foam can mark "Never" |

Closed meshes skip stages 1 and 2, as in foam. "Always remesh" turns that off.

**The parallel medial sphere tree** keeps the structure of Bradshaw and O'Sullivan's algorithm (medial balls, expand them to cover the surface, refit, recurse into each sphere) but makes every step one wide batch:

- *Medial balls* come from Protosphere's prototypes instead of a Voronoi diagram: points in a grid all move away from their closest surface point at once. Refinement then seeds a prototype at every badly covered surface point together, where Bradshaw inserts one site at a time.
- *Expand* grows the balls by a stand-off and greedily covers the surface. Bradshaw searches for the stand-off serially, one tree node at a time. Here 32 stand-offs run side by side, one per bit of a word, for all nodes of a level and several random restarts.
- *Refit* replaces the simplex search with a batched pattern search on the same error measure, for every sphere of every restart. The best cover wins.
- *Seal* checks whole triangles, not just sample points, and grows spheres until the input mesh is fully covered.

Three things keep it fast without changing any sphere: a refit trial stops as soon as it cannot beat the best one so far, identical meshes are fitted once, and one worker owns the GPU while the others run each link's serial steps on their own cores.

On the CPU the same code runs with fewer restarts (2 instead of 12), so the two backends give slightly different spheres.

### Compared with foam

14 collision meshes (Panda, Fetch, Stretch) with 8 spheres per mesh, on a Jetson Thor. Errors are how far a sphere sticks out of the mesh, both measured by this code, relative to foam.

| | worst error | mean error | surface covered | sphere volume / mesh volume |
|---|---|---|---|---|
| foam | 1.00 | 1.00 | 99.85 % (gaps up to 6 mm) | 1.79 |
| web-foam, GPU | 1.09 | 1.01 | 100 % | 1.85 |
| web-foam, GPU, no seal | 1.00 | 0.94 | not guaranteed | |

These took 2.7 s in total on the GPU and 4.7 s on the CPU workers (Firefox), against 15 s for foam's binaries running in parallel on the same machine. The foam time includes stages 1 and 2 for every mesh, which this version skips for closed ones. The CPU workers do fewer restarts for that time. The GPU pulls further ahead with more spheres or deeper trees.

### Differences from foam

- A mesh's `scale` applies to the mesh only, as the URDF spec says. foam also scales the collision origin.
- Cylinders are covered as prisms drawn around them, so the true cylinder is always inside.
- There is no convex-decomposition fallback. If remeshing fails, the unsmoothed voxel surface is used.

## Tests

```bash
python3 tools/tests/browser.py cpu     # or gpu; needs Firefox and geckodriver
python3 tools/tests/make_arm.py        # rebuilds the small robot the tests use (numpy, trimesh)
```

## Credits

- [foam](https://github.com/CoMMALab/foam), whose pipeline and interface this follows ([paper](https://arxiv.org/abs/2503.13704))
- G. Bradshaw, C. O'Sullivan, *Adaptive Medial-Axis Approximation for Sphere-Tree Construction*, ACM TOG 2004
- J. Teuber, R. Weller, G. Zachmann, S. Guthe, *Fast Sphere Packings with Adaptive Grids on the GPU*, GI AR/VR 2013
- J. Huang, H. Su, L. Guibas, *Robust Watertight Manifold Surface Generation Method for ShapeNet Models*, 2018 ([code](https://github.com/hjwdzh/Manifold))
- M. Garland, P. Heckbert, *Surface Simplification Using Quadric Error Metrics*, 1997, after [libigl](https://libigl.github.io)'s version
- The sample robot is the Franka FR3 with its hand, from [franka_description](https://github.com/frankarobotics/franka_description) (Apache 2.0, © Franka Robotics GmbH). Its visual meshes were compacted by `tools/make_sample.py`; the license and notice are inside `web/samples/fr3.zip`
- [three.js](https://threejs.org) r188 (MIT), vendored in `web/vendor/three`; Share Tech Mono (OFL)
