"""NPZ / BVH writers and the skeleton preview renderer (numpy + scipy + OpenCV only)."""

import math

import numpy as np

# ---------------------------------------------------------------- npz


def save_npz(path, motion):
    """Keys used by `kimodo_glb.py bake` come first; the rest is extra."""
    np.savez_compressed(
        path,
        soma_global_rots=motion["soma_global_rots"],
        soma_root_pos=motion["soma_root_pos"],
        soma_hip_y=np.float32(motion["soma_hip_y"]),
        fps=np.float32(motion["fps"]),
        prompt=motion["prompt"],
        seed=np.int64(motion["seed"]),
        local_rot_mats=motion["local_rot_mats"],
        posed_joints=motion["posed_joints"],
        neutral_joints=motion["neutral_joints"],
        joint_parents=motion["joint_parents"],
        joint_names=np.array(motion["joint_names"]),
    )


# ---------------------------------------------------------------- bvh


def save_bvh(path, motion, scale=100.0):
    """BVH with the SOMA77 neutral pose as rest pose, Y-up, +Z forward, ZYX rotation channels."""
    from scipy.spatial.transform import Rotation

    names = motion["joint_names"]
    parents = [int(p) for p in motion["joint_parents"]]
    neutral = np.asarray(motion["neutral_joints"], dtype=np.float64)
    local = np.asarray(motion["local_rot_mats"], dtype=np.float64)  # [T, J, 3, 3]
    root = np.asarray(motion["soma_root_pos"], dtype=np.float64) * scale
    n_frames, n_joints = local.shape[:2]

    children = [[] for _ in range(n_joints)]
    for j, p in enumerate(parents):
        if p >= 0:
            children[p].append(j)
    root_j = parents.index(-1)

    lines, order = ["HIERARCHY"], []

    def vec(v):
        return " ".join(f"{x:.6f}" for x in v)

    def walk(j, depth):
        pad = "  " * depth
        order.append(j)
        offset = np.zeros(3) if j == root_j else (neutral[j] - neutral[parents[j]]) * scale
        lines.append(f"{pad}{'ROOT' if j == root_j else 'JOINT'} {names[j]}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}  OFFSET {vec(offset)}")
        if j == root_j:
            lines.append(f"{pad}  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation")
        else:
            lines.append(f"{pad}  CHANNELS 3 Zrotation Yrotation Xrotation")
        for c in children[j]:
            walk(c, depth + 1)
        if not children[j]:
            lines.extend([f"{pad}  End Site", f"{pad}  {{", f"{pad}    OFFSET 0.000000 0.000000 0.000000",
                          f"{pad}  }}"])
        lines.append(f"{pad}}}")

    walk(root_j, 0)

    # intrinsic "ZYX": R = Rz * Ry * Rx, the composition order of the channels above
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # gimbal-lock notice
        eul = Rotation.from_matrix(local[:, order].reshape(-1, 3, 3)).as_euler("ZYX", degrees=True)
    eul = eul.reshape(n_frames, len(order), 3)

    lines += ["MOTION", f"Frames: {n_frames}", f"Frame Time: {1.0 / motion['fps']:.8f}"]
    for f in range(n_frames):
        lines.append(vec(root[f]) + " " + vec(eul[f].reshape(-1)))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- preview

VIEWS = {"three_quarter": 35.0, "front": 0.0, "side": 90.0, "back": 180.0}
BG = (28, 30, 34)
GRID = (62, 66, 74)
# RGB: character's left = blue, right = orange, center = light grey
LEFT, RIGHT, CENTER = (80, 160, 255), (255, 150, 60), (225, 225, 225)


def _is_finger(name):
    return any(f in name for f in ("Thumb", "Index", "Middle", "Ring", "Pinky"))


def _is_face(name):
    return name in ("Jaw", "LeftEye", "RightEye")


def render_preview(motion, width=640, height=640, view="three_quarter", follow_root=True,
                   show_fingers=False, show_prompt=True, pitch_deg=12.0, progress=None):
    """Orthographic stick figure per frame. Returns uint8 [T, H, W, 3] RGB."""
    import cv2

    joints = np.asarray(motion["posed_joints"], dtype=np.float64)  # [T, J, 3]
    names = motion["joint_names"]
    parents = [int(p) for p in motion["joint_parents"]]
    n_frames = joints.shape[0]

    yaw, pitch = math.radians(VIEWS[view]), math.radians(pitch_deg)
    # camera orbits around +Y; yaw 0 looks at the face of a +Z-facing character
    right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    back = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
    up = np.array([0.0, 1.0, 0.0]) * math.cos(pitch) - back * math.sin(pitch)

    floor = float(joints[..., 1].min())
    if follow_root:
        center = joints[:, 0].copy()
    else:
        lo, hi = joints[:, 0].min(axis=0), joints[:, 0].max(axis=0)
        center = np.repeat(((lo + hi) / 2)[None], n_frames, axis=0)
    center[:, 1] = floor + 0.9

    rel = joints - center[:, None]
    ext_x = max(float(np.abs(rel @ right).max()) + 0.15, 0.7)
    ext_y = max(float(np.abs(rel @ up).max()) + 0.15, 1.1)
    scale = min(width / (2 * ext_x), height / (2 * ext_y))

    bones = []
    for j, p in enumerate(parents):
        if p < 0 or _is_face(names[j]) or (not show_fingers and _is_finger(names[j])):
            continue
        n = names[j]
        color = LEFT if n.startswith("Left") else RIGHT if n.startswith("Right") else CENTER
        bones.append((p, j, color))
    head = names.index("Head")
    thick = max(2, int(round(min(width, height) / 160)))
    shift = 4  # sub-pixel drawing
    one = 1 << shift

    def project(points, c):
        r = points - c
        x = width / 2 + (r @ right) * scale
        y = height / 2 - (r @ up) * scale
        return np.clip(np.stack([x, y], axis=-1), -4 * width, 4 * width)

    def pt(p):
        return (int(round(p[0] * one)), int(round(p[1] * one)))

    out = np.empty((n_frames, height, width, 3), dtype=np.uint8)
    for f in range(n_frames):
        img = np.empty((height, width, 3), dtype=np.uint8)
        img[:] = BG
        c = center[f]
        # 0.5 m floor grid fixed in world space
        gx, gz = math.floor(c[0] * 2) / 2, math.floor(c[2] * 2) / 2
        for k in range(-6, 7):
            for a, b in (((gx + k * 0.5, floor, gz - 3.0), (gx + k * 0.5, floor, gz + 3.0)),
                         ((gx - 3.0, floor, gz + k * 0.5), (gx + 3.0, floor, gz + k * 0.5))):
                p = project(np.array([a, b]), c)
                cv2.line(img, pt(p[0]), pt(p[1]), GRID, 1, cv2.LINE_AA, shift)
        p = project(joints[f], c)
        depth = (joints[f] - c) @ back  # larger = nearer to the camera
        for a, b, color in sorted(bones, key=lambda s: depth[s[0]] + depth[s[1]]):
            cv2.line(img, pt(p[a]), pt(p[b]), color, thick, cv2.LINE_AA, shift)
        cv2.circle(img, pt(p[head]), int(round(0.1 * scale * one)), CENTER, thick, cv2.LINE_AA, shift)
        if show_prompt:
            text = f"{f + 1}/{n_frames}  " + motion["prompt"].encode("ascii", "replace").decode()
            cv2.putText(img, text, (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1,
                        cv2.LINE_AA)
        out[f] = img
        if progress is not None:
            progress.step()
    return out
