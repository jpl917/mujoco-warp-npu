"""Generate the training MJCF from Menagerie Panda 7-DoF kinematics and inertias."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

out = Path(__file__).resolve().parents[1] / "src/mjwarp_ascend/tasks"
out.mkdir(exist_ok=True, parents=True)
source = ET.parse(sys.argv[1])
root = ET.Element("mujoco", model="Panda YCB pick and place")
root.append(ET.Comment("Modified from MuJoCo Menagerie franka_emika_panda. See NOTICE."))
sub = ET.SubElement
sub(root, "compiler", angle="radian", autolimits="true")
sub(
    root,
    "option",
    integrator="implicitfast",
    timestep=".002",
    cone="elliptic",
    impratio="5",
    iterations="12",
)
defaults = sub(root, "default")
sub(defaults, "geom", friction="1.4 .005 .0001", solref=".008 1", condim="3")
world = sub(root, "worldbody")
sub(
    world,
    "geom",
    name="table",
    type="box",
    pos=".48 0 -.03",
    size=".68 .68 .03",
    contype="1",
    conaffinity="6",
)
sub(world, "camera", name="main", pos="1.15 -.76 .77", xyaxes=".76 .67 0 -.67 .76 1.05", fovy="54")
sub(world, "camera", name="side", pos=".42 -.90 .53", xyaxes="1 0 0 0 .5 1", fovy="53")
base = source.find("worldbody/body")
world.append(base)
act = sub(root, "actuator")
for b in base.iter("body"):
    b.attrib.pop("childclass", None)
    b.set("gravcomp", "1")
    for g in b.findall("geom"):
        b.remove(g)
    j = b.find("joint")
    if j is None:
        continue
    name = j.get("name")
    finger = name.startswith("finger")
    j.attrib.pop("class", None)
    j.set("axis", "0 1 0" if finger else "0 0 1")
    j.set("type", "slide" if finger else "hinge")
    j.set("range", "0 .04" if finger else j.get("range", "-2.8973 2.8973"))
    j.set("armature", ".04" if finger else ".1")
    j.set("damping", "1")
    if finger:
        sub(
            b,
            "geom",
            type="box",
            name=name + "_pad",
            pos="0 .005 .042",
            size=".010 .005 .012",
            contype="2",
            conaffinity="5",
        )
        kp, kv, limit = 2100, 21, 35
    else:
        k = int(name[-1]) - 1
        kp, kv, limit = (
            [3500, 3500, 3000, 2800, 1000, 1000, 700][k],
            [135, 160, 125, 105, 27, 28, 20][k],
            87 if k < 4 else 12,
        )
    sub(
        act,
        "position",
        joint=name,
        kp=str(kp),
        kv=str(kv),
        ctrlrange=j.get("range"),
        forcerange=f"-{limit} {limit}",
    )
hand = base.find(".//body[@name='hand']")
sub(hand, "site", name="tcp", pos="0 0 .101", size=".002")
sub(hand, "camera", name="wrist", pos=".105 0 .032", xyaxes="0 1 0 1 0 .905172414", fovy="78")
for name, y, half, mass in [
    ("FoamBrick", -0.155, ".0388 .0256 .0261", ".028"),
    ("GelatinBox", 0, ".0448 .015 .0365", ".097"),
    ("TomatoSoupCan", 0.155, ".0339 .0339 .051", ".349"),
]:
    z = float(half.split()[2]) + 0.0001
    b = sub(world, "body", name=name, pos=f".49 {y} {z}")
    sub(b, "freejoint")
    sub(
        b,
        "geom",
        name=name + "_proxy",
        type="box",
        size=half,
        mass=mass,
        contype="4",
        conaffinity="7",
    )
ET.indent(root)
ET.ElementTree(root).write(out / "panda.xml", encoding="utf-8")
