"""Generate scripted grasp demonstrations and distill them into the RGB-D actor."""

from __future__ import annotations

import math

import torch

from ..environments import VisualEnv
from .ppo import PPO


def grasp_teacher(env: VisualEnv) -> torch.Tensor:
    """Position feedback with distinct reach, descend, close, lift and hold phases."""
    if env.task != "grasp":
        raise ValueError("grasp teacher requires the Cartesian gripper")
    q = env.data.qpos
    t = env.data.time
    return grasp_sequence(q[:, :2], q[:, 2], t, q[:, 5:7])


def grasp_sequence(wrist_xy, wrist_z, t, target_xy):
    """A timed reach, close and lift controller with lateral position feedback."""
    xy = ((target_xy - wrist_xy) * 22).clamp(-1, 1)
    # Freeze lateral control before contact to avoid chasing a rolling object.
    xy = torch.where((t < 0.38)[:, None], xy, 0.0)
    goal_z = torch.where(t < 0.38, 0.18, torch.where(t < 0.94, 0.054, 0.205))
    z = ((goal_z - wrist_z) * 28.0).clamp(-1, 0.62)
    close = torch.where(t < 0.67, -1.0, 1.0)
    return torch.cat((xy, z[:, None], close[:, None]), 1)


def _collect(trainer: PPO, round_id: int):
    """Query the expert on expert states initially, then on states visited by the student."""
    env = trainer.env
    if env.task != "grasp" or trainer.updates:
        raise ValueError("use positive cloning epochs on a new grasp policy")
    dt = env.cfg.substeps * env.model.timestep
    length = math.ceil(1.43 / dt)
    if env.cfg.horizon < length or dt > 0.012:
        raise ValueError("demonstrations need >=1.43 seconds and a control interval <=12 ms")
    c = env.cfg
    shape = (length, c.worlds)
    count = len(c.views)
    rgb = torch.empty(*shape, count * 3, c.size, c.size, device=env.device, dtype=torch.uint8)
    depth = torch.empty(*shape, count, c.size, c.size, device=env.device, dtype=torch.float16)
    proprio = torch.empty(*shape, env.proprio_size, device=env.device)
    actions = torch.empty(*shape, env.actions, device=env.device)
    valid = torch.empty(shape, device=env.device, dtype=torch.bool)
    active = torch.ones_like(env.age, dtype=torch.bool)
    won = torch.zeros_like(active)
    env.reset()
    with torch.no_grad():
        for t in range(length):
            obs = env.observe()
            valid[t].copy_(active)
            rgb[t].copy_(obs.rgb)
            depth[t].copy_(obs.depth)
            proprio[t].copy_(obs.proprio)
            actions[t].copy_(grasp_teacher(env))
            controls = actions[t]
            if round_id:
                controls = trainer.model.actor(obs.rgb, obs.depth, obs.proprio)
            result = env.advance(controls)
            won.logical_or_(active & result.success)
            active.logical_and_(~(result.terminated | result.truncated))
    data = [x.flatten(0, 1) for x in (rgb, depth, proprio, actions, valid)]
    env.reset()
    return data, won.sum().item()


def pretrain(trainer: PPO, epochs: int, rounds: int = 0) -> dict:
    """Fit the actor to privileged labels, optionally aggregating student rollouts."""
    if epochs < 1 or rounds < 0:
        raise ValueError("expected positive epochs and nonnegative rounds")
    env = trainer.env
    history = []
    success = []
    summaries = []
    for i in range(rounds + 1):
        samples, won = _collect(trainer, i)
        history.append(samples)
        success.append(won)
        data = [torch.cat(parts) for parts in zip(*history, strict=True)] if i else samples
        summaries.append(_fit(trainer, data, epochs, 0.001 if i == 0 else 0.0003))
        del data
    return {
        "worlds": env.cfg.worlds,
        "teacher_success": success[0],
        "student_before_relabel": success[1:],
        "length": len(history[0][0]) // env.cfg.worlds,
        "losses": summaries,
    }


def _fit(trainer: PPO, data: list[torch.Tensor], epochs: int, learning_rate: float):
    actor = trainer.model.actor
    samples = len(data[0])
    env = trainer.env
    optimizer = torch.optim.Adam(actor.parameters(), lr=learning_rate, foreach=False)
    losses = []
    for _ in range(epochs):
        epoch = []
        for ids in torch.randperm(samples, device=env.device).split(trainer.cfg.minibatch):
            color, z, sensors, goal, mask = (x.index_select(0, ids) for x in data)
            predicted = actor(color, z, sensors)
            loss = (
                (predicted - goal).square().mean(1) * mask
            ).sum() / mask.float().sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                actor.parameters(), 1.0, error_if_nonfinite=True, foreach=False
            )
            optimizer.step()
            epoch.append(loss.detach())
        losses.append(torch.stack(epoch).mean())
    return {"initial": losses[0].item(), "final": losses[-1].item()}
