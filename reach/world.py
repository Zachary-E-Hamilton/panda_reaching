"""Create a self-contained Gazebo world from the included arm description."""

from pathlib import Path
import xml.etree.ElementTree as ET

from .robot import ASSETS, JOINT_NAMES, LINK_NAMES, LOWER, PHYSICS_HZ, UPPER, urdf_root


def elem(parent, tag, value=None, **attrs):
    node = ET.SubElement(parent, tag, attrs)
    if value is not None:
        node.text = str(value)
    return node


def origin(src):
    node = src.find("origin")
    if node is None:
        return "0 0 0 0 0 0"
    return f"{node.get('xyz', '0 0 0')} {node.get('rpy', '0 0 0')}"


def resource(mesh):
    return str((ASSETS / mesh.removeprefix("package://")).resolve())


def mesh_geometry(parent, source):
    mesh = elem(elem(parent, "geometry"), "mesh")
    elem(mesh, "uri", Path(resource(source.get("filename"))).as_uri())
    if source.get("scale"):
        elem(mesh, "scale", source.get("scale"))


def write_world(path):
    src = urdf_root()
    root = ET.Element("sdf", {"version": "1.9"})
    world = elem(root, "world", name="reaching")
    physics = elem(world, "physics", name="fixed_step", type="dart")
    elem(physics, "max_step_size", f"{1 / PHYSICS_HZ:.12f}")
    elem(physics, "real_time_factor", "0")
    elem(world, "gravity", "0 0 -9.81")
    elem(world, "plugin", filename="gz-sim-physics-system", name="gz::sim::systems::Physics")
    elem(world, "plugin", filename="gz-sim-scene-broadcaster-system",
         name="gz::sim::systems::SceneBroadcaster")

    light = elem(world, "light", name="sun", type="directional")
    elem(light, "pose", "0 0 4 0 0 0")
    elem(light, "diffuse", "0.9 0.9 0.9 1")
    elem(light, "direction", "-0.3 0.2 -1")
    ground = elem(world, "model", name="ground")
    elem(ground, "static", "true")
    elem(ground, "pose", "0 0 -0.004 0 0 0")
    ground_link = elem(ground, "link", name="floor")
    for name in ("collision", "visual"):
        item = elem(ground_link, name, name=name)
        plane = elem(elem(item, "geometry"), "plane")
        elem(plane, "normal", "0 0 1")
        elem(plane, "size", "6 6")
    marker = elem(world, "model", name="goal")
    elem(marker, "static", "true")
    elem(marker, "pose", "0.45 0 0.45 0 0 0")
    shape = elem(elem(marker, "link", name="marker"), "visual", name="point")
    elem(elem(elem(shape, "geometry"), "sphere"), "radius", 0.018)
    elem(elem(shape, "material"), "diffuse", "0.05 0.9 0.3 1")

    model = elem(world, "model", name="panda", canonical_link=LINK_NAMES[0])
    elem(model, "self_collide", "true")
    joints = [src.find(f"./joint[@name='{name}']") for name in (*JOINT_NAMES, "panda_joint8")]
    for i, name in enumerate(LINK_NAMES):
        link = elem(model, "link", name=name)
        if i:
            elem(link, "pose", origin(joints[i - 1]), relative_to=LINK_NAMES[i - 1])
        item = src.find(f"./link[@name='{name}']")
        urdf_inertial = item.find("inertial")
        inertial = elem(link, "inertial")
        elem(inertial, "pose", origin(urdf_inertial))
        mass = max(0.001, float(urdf_inertial.find("mass").get("value")))
        elem(inertial, "mass", mass)
        inertia = elem(inertial, "inertia")
        for axis, value in urdf_inertial.find("inertia").attrib.items():
            elem(inertia, axis, value if i < 8 else (1e-6 if axis[1] == axis[2] else 0))
        for kind in ("visual", "collision"):
            for j, src_shape in enumerate(item.findall(kind)):
                geom = elem(link, kind, name=f"{kind}{j}")
                elem(geom, "pose", origin(src_shape))
                mesh_geometry(geom, src_shape.find("geometry/mesh"))
    mount = elem(model, "joint", name="fixed_base", type="fixed")
    elem(mount, "parent", "world")
    elem(mount, "child", LINK_NAMES[0])
    for i, src_joint in enumerate(joints):
        joint = elem(model, "joint", name=src_joint.get("name"), type=src_joint.get("type"))
        elem(joint, "parent", LINK_NAMES[i])
        elem(joint, "child", LINK_NAMES[i + 1])
        if i < 7:
            axis = elem(joint, "axis")
            elem(axis, "xyz", "0 0 1")
            limit = elem(axis, "limit")
            for key, val in (("lower", LOWER[i]), ("upper", UPPER[i]),
                             ("effort", src_joint.find("limit").get("effort")),
                             ("velocity", 0.5)):
                elem(limit, key, val)
            elem(elem(axis, "dynamics"), "damping", 0.05)

    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def write_replay_urdf(path):
    """The same seven joints, flange, and visual meshes as the Gazebo world."""
    root = urdf_root()
    for el in list(root):
        if (el.tag == "link" and el.get("name") not in LINK_NAMES
                or el.tag == "joint" and el.get("name") not in (*JOINT_NAMES, "panda_joint8")):
            root.remove(el)
    for mesh in root.iter("mesh"):
        mesh.set("filename", resource(mesh.get("filename")))
    for i, name in enumerate(JOINT_NAMES):
        limit = root.find(f"./joint[@name='{name}']/limit")
        limit.set("lower", str(LOWER[i]))
        limit.set("upper", str(UPPER[i]))
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
