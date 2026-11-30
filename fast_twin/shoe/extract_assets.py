"""Extract Sudhir's shoe pair + box (physics_v2/build_fixed, collect5 era) into a
robot-free MJCF that fast_twin's builder attaches to the R2S2R scene.

    python shoe/extract_assets.py [SRC_SCENE] [shoe_id=v1] [box=umi_box_v2]

Keeps visual + collision geoms, hinged walls, spring collars and the internal
contact excludes exactly as in the source. Top-level <default> values are baked
into each geom so the attach does not depend on the default classes.
Bodies are placed at the origin (the shoe task's layout places them at reset).
"""
import shutil, sys, xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else
           "/home/agent/work/shoe_factory/umi_env/sim/physics_v2/build_fixed/scene.xml")
SID = sys.argv[2] if len(sys.argv) > 2 else "v1"
BOX = sys.argv[3] if len(sys.argv) > 3 else "umi_box_v2"
OUT = ROOT / "assets" / "shoe"
KEEP = {f"umi_sneaker_L_{SID}": "shoe_left", f"umi_sneaker_R_{SID}": "shoe_right", BOX: "shoe_box"}

r = ET.parse(SRC).getroot()
dflt = r.find("default").find("geom").attrib          # contype/conaffinity/solref/solimp
asset = r.find("asset")
wb = r.find("worldbody")
out = ET.Element("mujoco", {"model": "shoe_objects"})
ET.SubElement(out, "compiler", {"angle": "radian", "autolimits": "true"})
oa = ET.SubElement(out, "asset")
ow = ET.SubElement(out, "worldbody")

bodies = [b for b in wb.findall("body") if b.get("name") in KEEP]
assert len(bodies) == 3, [b.get("name") for b in bodies]
meshes, mats = set(), set()
names = set()
for b in bodies:
    b.set("pos", "0 0 0"); b.set("quat", "1 0 0 0")
    for x in b.iter("body"):
        names.add(x.get("name"))
    for g in b.iter("geom"):
        for k, v in dflt.items():
            if k not in g.attrib and not (g.get("contype") == "0" and k in ("solref", "solimp")):
                g.set(k, v)
        if g.get("mesh"):
            meshes.add(g.get("mesh"))
        if g.get("material"):
            mats.add(g.get("material"))
    ow.append(b)

texs = set()
for e in asset:
    if e.tag == "material" and e.get("name") in mats:
        texs.add(e.get("texture"))
for e in asset:
    n = e.get("name")
    if (e.tag == "mesh" and n in meshes) or (e.tag == "material" and n in mats) or \
            (e.tag == "texture" and n in texs):
        if e.get("file"):
            f = (SRC.parent / e.get("file")).resolve()
            shutil.copy2(f, OUT / f.name)
            e.set("file", f.name)
        oa.append(e)

oc = ET.SubElement(out, "contact")
for e in r.find("contact"):
    if e.get("body1") in names and e.get("body2") in names:
        oc.append(e)
ET.indent(out)
ET.ElementTree(out).write(OUT / "shoe_objects.xml")
(OUT / "SOURCE.txt").write_text(f"source: {SRC}\nshoe: {SID}\nbox: {BOX}\nbodies: {sorted(KEEP)}\n")
print("wrote", OUT / "shoe_objects.xml", "| meshes", len(meshes), "| excludes", len(oc))
