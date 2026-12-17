"""Pose-only refresh at camera cadence, without a second constraint solve."""

import mujoco
import torch

from ..math3d import matmul3, matvec, normalize_quat, quat_matrix
from ..model import Data, Model, check_layout


@torch.no_grad()
def refresh_poses(m: Model, d: Data) -> None:
    """Only update xpos and xmat, including after a partial reset."""
    check_layout(m, d)
    tree = m.dynamics
    p = [torch.zeros_like(d.xpos[:, 0])]
    r = [tree._eye3.expand(d.nworld, 3, 3)]
    kind = mujoco.mjtJoint
    for i, body in enumerate(tree._bodies[1:], 1):
        slot = tree._mocap[i]
        if slot >= 0:
            pos = d.mocap_pos[:, slot]
            rot = quat_matrix(normalize_quat(d.mocap_quat[:, slot]))
        else:
            pos = p[body.parent]
            rot = r[body.parent]
            if body.has_offset:
                pos = pos + matvec(rot, tree._pos[i])
            if body.has_rotation:
                rot = matmul3(rot, tree._rot[i])
        for j in body.joints:
            joint = tree._joints[j]
            q = joint.q
            if joint.kind == kind.mjJNT_FREE:
                pos = d.qpos[:, q : q + 3]
                rot = quat_matrix(normalize_quat(d.qpos[:, q + 3 : q + 7]))
                continue
            delta = d.qpos[:, q : q + 1] - tree._ref[q : q + 1]
            if joint.kind == kind.mjJNT_SLIDE:
                pos = pos + matvec(rot, tree._axis[j]) * delta
                continue
            if joint.kind == kind.mjJNT_BALL:
                quat = normalize_quat(d.qpos[:, q : q + 4])
            else:
                half = 0.5 * delta
                quat = torch.cat((half.cos(), half.sin() * tree._axis[j]), -1)
            new = matmul3(rot, quat_matrix(quat))
            if joint.offset:
                pos = pos + matvec(rot - new, tree._anchor[j])
            rot = new
        p.append(pos)
        r.append(rot)
    d.xpos.copy_(torch.stack(p, 1))
    d.xmat.copy_(torch.stack(r, 1))
