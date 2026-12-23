"""Build clean 19-DoF SZTU_FSR213Humanoid_Full MJCF for official mjlab + SuperMimic.

Leaves upstream humanoid/upper_body/mjcf/humanoid.xml untouched:
- Absolute STL mesh paths (zero duplicated meshes)
- Removes <actuator>, <equality>, <keyframe> (mjlab attaches BuiltinPositionActuatorCfg)
- Welds 4 finger sliders + 2 tiny neck joints at 0.0 (exact mass preserved, 19 controlled DoFs)
- Adds exact invisible left/right foot sole collision boxes flush at z=-0.0402 m (condim=3)
- Strips non-foot primitive collision geoms so FEET_ONLY_COLLISION stays clean & fast
- Adds imu_in_pelvis site + imu_ang_vel / imu_lin_vel sensors matching mjlab g1.xml
"""

from __future__ import annotations

import argparse
import os
import xml.etree.ElementTree as ET

CONTROLLED_JOINTS = [
    "J_L0", "J_L1", "J_L2", "J_L3", "J_L4_ankle",
    "J_R0", "J_R1", "J_R2", "J_R3", "J_R4_ankle",
    "J_waist_yaw",
    "J_L_shoulder_pitch", "J_L_shoulder_roll", "J_L_shoulder_yaw", "J_L_elbow",
    "J_R_shoulder_pitch", "J_R_shoulder_roll", "J_R_shoulder_yaw", "J_R_elbow",
]
WELD_JOINTS = {
    "J_L_finger_a", "J_L_finger_b", "J_R_finger_a", "J_R_finger_b",
    "J_neck_yaw", "J_neck_pitch",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--src",
        default=os.path.expanduser(
            "~/bipedal_ws/legged-robot-RL/humanoid/upper_body/mjcf/humanoid.xml"
        ),
    )
    p.add_argument(
        "--dst",
        default=os.path.expanduser(
            "~/bipedal_ws/supermimic_sztu/xmls/humanoid_supermimic.xml"
        ),
    )
    args = p.parse_args()

    src_dir = os.path.dirname(os.path.abspath(args.src))
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)

    tree = ET.parse(args.src)
    root = tree.getroot()
    root.set("model", "SZTU_FSR213Humanoid_Full")

    # 1. Remove top-level sections managed by mjlab / welded away
    for tag in ("actuator", "equality", "keyframe", "sensor"):
        for el in list(root.findall(tag)):
            root.remove(el)

    # 2. Rewrite relative mesh paths to absolute paths
    asset = root.find("asset")
    assert asset is not None
    for mesh in asset.findall("mesh"):
        f = mesh.get("file")
        if f and not os.path.isabs(f):
            mesh.set("file", os.path.normpath(os.path.join(src_dir, f)))

    # 3. Clean compiler / option (keep integrator implicitfast, add balance)
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("integrator", "implicitfast")
    opt.set("timestep", "0.005")

    # 4. Walk worldbody: remove welded joints, drop old group=3 visual/col primitives,
    #    ensure visual meshes never collide, keep inertial exact.
    worldbody = root.find("worldbody")
    assert worldbody is not None

    for body in worldbody.iter("body"):
        # Rename freejoint explicitly so mjlab matches convention
        for j in list(body.findall("joint")):
            jname = j.get("name")
            jtype = j.get("type")
            if jtype == "free":
                j.set("name", "floating_base_joint")
            elif jname in WELD_JOINTS:
                body.remove(j)

        # Strip non-foot group=3 collision primitives from CAD export
        for g in list(body.findall("geom")):
            if g.get("group") == "3":
                body.remove(g)
            else:
                g.set("contype", "0")
                g.set("conaffinity", "0")

        # Add IMU site on base_link (root anchor)
        if body.get("name") == "base_link":
            ET.SubElement(
                body,
                "site",
                {"name": "imu_in_pelvis", "size": "0.01", "pos": "0 0 0"},
            )

        # Add exact foot sole box collisions (bottom flush at z = -0.0402 m)
        if body.get("name") == "L4_Link_ankle":
            ET.SubElement(
                body,
                "geom",
                {
                    "name": "left_foot_collision",
                    "type": "box",
                    "pos": "0.0113 -0.0110 -0.0302",
                    "size": "0.07185 0.0256 0.0100",
                    "contype": "0",
                    "conaffinity": "1",
                    "condim": "3",
                    "priority": "1",
                    "group": "3",
                    "rgba": "0.95 0.45 0.12 0.25",
                    "friction": "0.9 0.005 0.0001",
                },
            )
            ET.SubElement(
                body,
                "site",
                {"name": "left_foot", "pos": "0.0113 -0.0110 -0.0402", "size": "0.008"},
            )
        elif body.get("name") == "R4_Link_ankle":
            ET.SubElement(
                body,
                "geom",
                {
                    "name": "right_foot_collision",
                    "type": "box",
                    "pos": "0.0113 0.0110 -0.0302",
                    "size": "0.07185 0.0256 0.0100",
                    "contype": "0",
                    "conaffinity": "1",
                    "condim": "3",
                    "priority": "1",
                    "group": "3",
                    "rgba": "0.95 0.45 0.12 0.25",
                    "friction": "0.9 0.005 0.0001",
                },
            )
            ET.SubElement(
                body,
                "site",
                {"name": "right_foot", "pos": "0.0113 0.0110 -0.0402", "size": "0.008"},
            )

    # 5. Add sensors matching mjlab g1.xml exact names
    sensor = ET.SubElement(root, "sensor")
    ET.SubElement(sensor, "gyro", {"name": "imu_ang_vel", "site": "imu_in_pelvis"})
    ET.SubElement(sensor, "velocimeter", {"name": "imu_lin_vel", "site": "imu_in_pelvis"})
    ET.SubElement(sensor, "accelerometer", {"name": "imu_lin_acc", "site": "imu_in_pelvis"})

    ET.indent(tree, space="  ")
    tree.write(args.dst, encoding="utf-8", xml_declaration=False)
    print(f"[OK] Wrote {args.dst}")

    # 6. Verify with MuJoCo
    import mujoco

    m = mujoco.MjModel.from_xml_path(args.dst)
    jnames = [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i)
        for i in range(m.njnt)
        if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
    ]
    total_mass = float(m.body_mass.sum())
    print(f"[VERIFY] mass={total_mass:.4f} kg | nq={m.nq} | nv={m.nv} | joints({len(jnames)})={jnames}")
    assert jnames == CONTROLLED_JOINTS, f"Joint order mismatch: {jnames}"
    assert m.nq == 26 and m.nv == 25
    assert 15.1 < total_mass < 15.4, f"Unexpected mass: {total_mass}"


if __name__ == "__main__":
    main()
