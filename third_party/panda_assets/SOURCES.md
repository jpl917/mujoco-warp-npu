# Panda workcell asset sources

## Robot

[Google DeepMind MuJoCo Menagerie, franka_emika_panda](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda)
at c78175e250ba36b0c131b8886bdce64eb77bb22a, derived from Franka's public
robot description. See PANDA_LICENSE (Apache License 2.0). The modified
training MJCF retains the link frames and inertias, replaces the drive,
collision and camera definitions, and adds a table and three free bodies.
The visual OBJ files were merged per link, simplified and assigned vertex
colors. These are visual meshes, not industrial manufacturing CAD files.

## Objects

[YCB object models via eleramp/pybullet-object-models](https://github.com/eleramp/pybullet-object-models/tree/57cc4007607f6bcbb0a5364ccab7636faf7a91e4/pybullet_object_models/ycb_objects)
at 57cc4007607f6bcbb0a5364ccab7636faf7a91e4, directories YcbFoamBrick,
YcbGelatinBox and YcbTomatoSoupCan. See YCB_LICENSE for the source repository's
LGPL 2.1 text. The upstream project credits the [YCB project](https://www.ycbbenchmarks.com/)
and [YCB Video dataset](https://rse-lab.cs.washington.edu/projects/posecnn/).
See the upstream repositories for individual asset terms. No rights in
third-party branding or packaging artwork are asserted here.
The textured_simple_reoriented meshes were centered, aligned to the task,
simplified, and converted to vertex colors. Contact proxies, masses and
grip targets are simulation approximations.

## Reproduction

Use the two revisions above in directories named menagerie and objects
under a common source directory. Run the following from this repository.
Use a separate asset-preparation environment. Tested with Python 3.10,
numpy 2.1.3, scipy 1.13.1, trimesh 4.6.8, fast-simplification 0.1.10 and
Pillow 11.2.1. Blender 3.5 generates the synthetic room independently.

```bash
python tools/prepare_panda.py "$SOURCES"
python tools/build_panda_model.py "$SOURCES/menagerie/franka_emika_panda/panda.xml"
blender -b --factory-startup --python-exit-code 1 --python tools/bake_lab.py
```

Ship panda.xml, panda.npz and lab.npz. The six intermediate face images
are unnecessary at runtime. Preserve the notices when redistributing.

The optional ycb_maps.npz contains object-space color lookups derived from the same three textured YCB meshes. See docs/panda-rendering.md for the bake and replay commands.
