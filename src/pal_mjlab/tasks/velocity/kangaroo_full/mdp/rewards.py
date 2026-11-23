from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch
from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp.rewards import variable_posture
from mjlab.utils.lab_api.string import resolve_matching_names_values
from mjlab.utils.string import resolve_expr

from pal_mjlab.robots.pal_kangaroo.kangaroo_constants import (
  KANGAROO_TIBIA_PITCH_OFFSET,
)
from pal_mjlab.robots.pal_kangaroo_full.kangaroo_full_constants import (
  load_transmission_maps,
)
from pal_mjlab.tasks.velocity.kangaroo_full.mdp.observations import (
  _leg_length_and_slope,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class _MappedLegLength:
  """The knee-to-leg-length map, resolved once against an entity.

  ``mapped_joints`` pairs each absent leg length joint with the knee that
  stands in for it, exactly as the observation term takes it.
  """

  def __init__(
    self,
    asset: Entity,
    mapped_joints: Sequence[tuple[str, str]],
    device: str,
  ) -> None:
    self.names = [length for length, _ in mapped_joints]
    self.leg = load_transmission_maps().leg_length.to(device)
    self.knee_ids = torch.as_tensor(
      [asset.joint_names.index(knee) for _, knee in mapped_joints],
      device=device,
      dtype=torch.long,
    )
    default = asset.data.default_joint_pos
    assert default is not None
    self.length_default, _ = _leg_length_and_slope(self.leg, default[:, self.knee_ids])
    # The slider's zero is the fully extended leg, which is the knee at zero:
    # its range tops out at 0.0 exactly where the knee's bottoms out.
    self.length_at_zero, _ = _leg_length_and_slope(
      self.leg, torch.zeros(1, device=device)
    )

  def length(self, asset: Entity) -> torch.Tensor:
    """Leg length in the slider's own coordinate: zero fully extended."""
    length, _ = _leg_length_and_slope(self.leg, asset.data.joint_pos[:, self.knee_ids])
    return length - self.length_at_zero

  def length_rel(self, asset: Entity) -> torch.Tensor:
    """Leg length relative to its default, as the observation reports it."""
    length, _ = _leg_length_and_slope(self.leg, asset.data.joint_pos[:, self.knee_ids])
    return length - self.length_default

  def velocity(self, asset: Entity) -> torch.Tensor:
    """Leg length rate: the map's local slope carrying the knee rate."""
    _, slope = _leg_length_and_slope(self.leg, asset.data.joint_pos[:, self.knee_ids])
    return slope * asset.data.joint_vel[:, self.knee_ids]


class variable_posture_with_mapped_leg_length(variable_posture):
  """``variable_posture`` with the leg length joints read through the knee map.

  Same reward -- ``exp(-mean(error² / std²))`` over every joint in
  ``asset_cfg`` plus one entry per mapped leg length -- so the ``std_*``
  dicts take the same ``leg_.*_length_.*`` keys the baseline sets, and a
  variant without the joint holds its leg length to the same tolerance as
  one with it.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    self.mapped = _MappedLegLength(asset, cfg.params["mapped_joints"], env.device)
    # The base resolves each std dict against the entity's joint names; do
    # the same here against those names plus the mapped ones, in the order
    # the error vector is assembled below (present joints, then mapped).
    _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
    names = list(joint_names) + self.mapped.names
    for regime in ("std_standing", "std_walking", "std_running"):
      _, _, std = resolve_matching_names_values(
        data=cfg.params[regime], list_of_strings=names
      )
      setattr(self, regime, torch.tensor(std, device=env.device, dtype=torch.float32))
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    self.default_joint_pos = default_joint_pos

  def __call__(  # type: ignore[override]
    self,
    env: ManagerBasedRlEnv,
    std_standing,
    std_walking,
    std_running,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    mapped_joints: Sequence[tuple[str, str]],
    walking_threshold: float = 0.5,
    running_threshold: float = 1.5,
  ) -> torch.Tensor:
    del std_standing, std_walking, std_running, mapped_joints

    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None

    total_speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    standing_mask = (total_speed < walking_threshold).float()
    walking_mask = (
      (total_speed >= walking_threshold) & (total_speed < running_threshold)
    ).float()
    running_mask = (total_speed >= running_threshold).float()
    std = (
      self.std_standing * standing_mask.unsqueeze(1)
      + self.std_walking * walking_mask.unsqueeze(1)
      + self.std_running * running_mask.unsqueeze(1)
    )

    error = torch.cat(
      [
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - self.default_joint_pos[:, asset_cfg.joint_ids],
        self.mapped.length_rel(asset),
      ],
      dim=1,
    )
    return torch.exp(-torch.mean(torch.square(error) / (std**2), dim=1))


class mapped_leg_length_pos_limits:
  """``joint_pos_limits`` for a leg length read through the knee map.

  ``joint_range`` is the slider's range on the variants that have it, and
  ``soft_limit_factor`` the articulation's ``soft_joint_pos_limit_factor``,
  so the soft limits come out as the entity would have computed them.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    self.mapped = _MappedLegLength(asset, cfg.params["mapped_joints"], env.device)
    lo, hi = cfg.params["joint_range"]
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * cfg.params["soft_limit_factor"]
    self.soft_limits = (mid - half, mid + half)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    mapped_joints: Sequence[tuple[str, str]],
    joint_range: tuple[float, float],
    soft_limit_factor: float,
  ) -> torch.Tensor:
    del mapped_joints, joint_range, soft_limit_factor
    length = self.mapped.length(env.scene[asset_cfg.name])
    out_of_limits = -(length - self.soft_limits[0]).clip(max=0.0)
    out_of_limits += (length - self.soft_limits[1]).clip(min=0.0)
    return torch.sum(out_of_limits, dim=1)


class mapped_leg_length_vel_limits:
  """``joint_vel_limits`` for a leg length read through the knee map.

  Same 0.9 soft factor and the same ``Metrics/joint_vel_*`` log keys as the
  baseline term, so the two variants' curves line up.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    self.mapped = _MappedLegLength(asset, cfg.params["mapped_joints"], env.device)
    lo, hi = cfg.params["velocity_limits"]
    self.soft_vel_limits = (0.9 * lo, 0.9 * hi)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    mapped_joints: Sequence[tuple[str, str]],
    velocity_limits: tuple[float, float],
  ) -> torch.Tensor:
    del mapped_joints, velocity_limits
    vel = self.mapped.velocity(env.scene[asset_cfg.name])
    out_of_limits = -(vel - self.soft_vel_limits[0]).clip(max=0.0)
    out_of_limits += (vel - self.soft_vel_limits[1]).clip(min=0.0)
    penalty = torch.sum(out_of_limits, dim=1)

    env.extras["log"]["Metrics/joint_vel_max"] = torch.max(torch.abs(vel)).item()
    env.extras["log"]["Metrics/joint_vel_limit_violation"] = torch.mean(penalty).item()
    return penalty


class sided_joint_pos_limits:
  """``joint_pos_limits`` on chosen sides of chosen joints.

  ``sides`` maps joint regexes to ``"both"``, ``"lower"`` or ``"upper"``. With
  ``margin`` [rad] the limits are the joints' hard ranges moved inwards by it
  (the simple model's envelope rule); with ``margin=None`` they are the
  entity's soft limits (the ``dof_pos_limits`` rule).
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    asset: Entity = env.scene[asset_cfg.name]
    self.joint_ids = torch.as_tensor(
      asset_cfg.joint_ids, device=env.device, dtype=torch.long
    )
    names = tuple(asset.joint_names[i] for i in self.joint_ids.tolist())
    sides = resolve_expr(cfg.params["sides"], names)
    if any(s not in ("both", "lower", "upper") for s in sides):
      raise ValueError(f"sides must be both / lower / upper, got {sides} for {names}")
    self.lower = torch.as_tensor(
      [s in ("both", "lower") for s in sides], device=env.device
    )
    self.upper = torch.as_tensor(
      [s in ("both", "upper") for s in sides], device=env.device
    )
    margin = cfg.params["margin"]
    self.limits = None
    if margin is not None:
      hard = asset.data.default_joint_pos_limits[0, self.joint_ids].to(torch.float32)
      self.limits = torch.stack((hard[:, 0] + margin, hard[:, 1] - margin), dim=-1)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    sides: dict[str, str],
    margin: float | None,
  ) -> torch.Tensor:
    del sides, margin  # Resolved in __init__.
    data = env.scene[asset_cfg.name].data
    pos = data.joint_pos[:, self.joint_ids]
    limits = (
      data.soft_joint_pos_limits[:, self.joint_ids]
      if self.limits is None
      else self.limits
    )
    below = (limits[..., 0] - pos).clip(min=0.0) * self.lower
    above = (pos - limits[..., 1]).clip(min=0.0) * self.upper
    return torch.sum(below + above, dim=1)


def _stroke_scales(
  names: Sequence[str],
  stroke_per_rad: dict[str, float],
  stroke_margin: dict[str, float],
  device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Per-name ``stroke_per_rad`` and ``stroke_margin``, resolved from regexes."""
  out = []
  for label, table in (
    ("stroke_per_rad", stroke_per_rad),
    ("stroke_margin", stroke_margin),
  ):
    values = resolve_expr(table, tuple(names))
    missing = [n for n, v in zip(names, values, strict=True) if v is None]
    if missing:
      raise ValueError(f"no {label} for {missing}")
    out.append(torch.as_tensor(values, device=device, dtype=torch.float32))
  return out[0], out[1]


class tendon_pos_limits:
  """Actuator-stroke limits on the tendon model's actuator tendons, scored like
  the simple model's envelope actuator rows.

  Each tendon's MJCF ``range`` is moved inwards by its ``stroke_margin`` [m]
  (the envelope's actuator shrink) and the overshoot [m] divided by its
  ``stroke_per_rad`` [m/rad] (the envelope's row normalization), so a violation
  costs the same, in joint-space radians, as the envelope charges for it.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    asset: Entity = env.scene[asset_cfg.name]
    self.tendon_ids = torch.as_tensor(
      asset_cfg.tendon_ids, device=env.device, dtype=torch.long
    )
    global_ids = asset.indexing.tendon_ids[self.tendon_ids].cpu().numpy()
    mj_model = env.sim.mj_model
    if not mj_model.tendon_limited[global_ids].all():
      raise ValueError(
        f"tendon_pos_limits needs limited tendons, got {asset_cfg.tendon_names}"
      )
    names = tuple(asset.tendon_names[i] for i in self.tendon_ids.tolist())
    self.stroke_per_rad, margin = _stroke_scales(
      names, cfg.params["stroke_per_rad"], cfg.params["stroke_margin"], env.device
    )
    tendon_range = torch.as_tensor(
      mj_model.tendon_range[global_ids], device=env.device, dtype=torch.float32
    )
    self.limits = torch.stack(
      (tendon_range[:, 0] + margin, tendon_range[:, 1] - margin), dim=-1
    )

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    stroke_per_rad: dict[str, float],
    stroke_margin: dict[str, float],
  ) -> torch.Tensor:
    del stroke_per_rad, stroke_margin  # Resolved in __init__.
    length = env.scene[asset_cfg.name].data.tendon_len[:, self.tendon_ids]
    out_of_limits = (self.limits[:, 0] - length).clip(min=0.0)
    out_of_limits += (length - self.limits[:, 1]).clip(min=0.0)
    return torch.sum(out_of_limits / self.stroke_per_rad, dim=1)


class actuator_joint_pos_limits:
  """Actuator-stroke limits on full-full's actuator (screw) slide joints, scored
  exactly as ``tendon_pos_limits`` scores the tendon model's actuator tendons:
  each joint's range moved inwards by ``stroke_margin`` [m], the overshoot
  divided by ``stroke_per_rad`` [m/rad]."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    asset: Entity = env.scene[asset_cfg.name]
    self.joint_ids = torch.as_tensor(
      asset_cfg.joint_ids, device=env.device, dtype=torch.long
    )
    names = tuple(asset.joint_names[i] for i in self.joint_ids.tolist())
    self.stroke_per_rad, margin = _stroke_scales(
      names, cfg.params["stroke_per_rad"], cfg.params["stroke_margin"], env.device
    )
    hard = asset.data.default_joint_pos_limits[0, self.joint_ids].to(torch.float32)
    self.limits = torch.stack((hard[:, 0] + margin, hard[:, 1] - margin), dim=-1)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    stroke_per_rad: dict[str, float],
    stroke_margin: dict[str, float],
  ) -> torch.Tensor:
    del stroke_per_rad, stroke_margin  # Resolved in __init__.
    pos = env.scene[asset_cfg.name].data.joint_pos[:, self.joint_ids]
    out_of_limits = (self.limits[:, 0] - pos).clip(min=0.0)
    out_of_limits += (pos - self.limits[:, 1]).clip(min=0.0)
    return torch.sum(out_of_limits / self.stroke_per_rad, dim=1)


class ankle_collision_limits:
  """Penalize the two ankle collisions the full models no longer have geoms
  for: the sloped foot-tibia collision and the crank-bar collision.

  These are rows 3/4 and 9/10 of the simple model's ``ankle_envelope_limits``,
  in its coordinates and with its ``KANGAROO_ANKLE_ENVELOPE_LIMITS`` fit; every
  other edge of that envelope (joint 4 / 5 ranges, actuator strokes) is a plain
  joint, actuator-joint or tendon limit in the full models' own space. Each
  edge is a signed distance [rad] in the (ankle pitch, ankle roll) plane, and
  each +-j5 pair counts once, as its larger side:

    foot-tibia: j4n >= b0j5 +- dj4ndj5 * j5
    crank-bar:  j4 <= b0l + dj4dl * L -+ dj4dj5 * j5

  j4n (tibia-relative) and j4 (femur-relative) come from
  ``ankle_pitch_joints``: j4n is the full models' own leg_*_4_joint and
  j4 = j4n + KANGAROO_TIBIA_PITCH_OFFSET + femur - knee, the conversion
  ``ankle_femur_normalized`` uses too; j5 is ``ankle_roll_joints``; L is
  ``leg_length_joints`` or, when ``mapped_joints`` is given, the knee-map
  reading, as ``mapped_leg_length_pos_limits`` takes it. Every list is left then
  right. ``shrink`` moves each edge inwards by a margin [rad]: keys
  ``foot_tibia`` and ``crank``.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    params = cfg.params
    asset: Entity = env.scene[params["asset_cfg"].name]
    names = list(asset.joint_names)
    ankles, femurs, knees = zip(*params["ankle_pitch_joints"], strict=True)
    self.ankle_ids, self.femur_ids, self.knee_ids = (
      torch.as_tensor([names.index(n) for n in group], device=env.device)
      for group in (ankles, femurs, knees)
    )
    self.roll_ids = torch.as_tensor(
      [names.index(n) for n in params["ankle_roll_joints"]],
      device=env.device,
      dtype=torch.long,
    )

    mapped_joints = params.get("mapped_joints") or ()
    self.mapped = (
      _MappedLegLength(asset, mapped_joints, env.device) if mapped_joints else None
    )
    if self.mapped is None:
      self.length_ids = torch.as_tensor(
        [names.index(n) for n in params["leg_length_joints"]],
        device=env.device,
        dtype=torch.long,
      )

    limits = params["limits"]
    foot_tibia = limits["foot_tibia_collision"]
    crank = limits["crank_bar_collision"]
    shrink = params.get("shrink") or {}
    self.ft_b0j5 = foot_tibia["b0j5"]
    self.ft_slope = foot_tibia["dj4ndj5"]
    self.cb_b0l = crank["b0l"]
    self.cb_dl = crank["dj4dl"]
    self.cb_dj5 = crank["dj4dj5"]
    self.ft_norm = (1.0 + self.ft_slope**2) ** 0.5
    self.cb_norm = (1.0 + self.cb_dj5**2) ** 0.5
    self.ft_margin = shrink.get("foot_tibia", 0.0)
    self.cb_margin = shrink.get("crank", 0.0)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    limits: dict[str, dict[str, float]],
    ankle_pitch_joints: Sequence[tuple[str, str, str]],
    ankle_roll_joints: Sequence[str],
    leg_length_joints: Sequence[str] = (),
    mapped_joints: Sequence[tuple[str, str]] = (),
    shrink: dict[str, float] | None = None,
  ) -> torch.Tensor:
    del limits, ankle_pitch_joints, ankle_roll_joints  # Resolved in __init__.
    del leg_length_joints, mapped_joints, shrink
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos
    j4n = joint_pos[:, self.ankle_ids]  # each (num_envs, 2)
    j4 = (
      j4n
      + KANGAROO_TIBIA_PITCH_OFFSET
      + joint_pos[:, self.femur_ids]
      - joint_pos[:, self.knee_ids]
    )
    j5 = joint_pos[:, self.roll_ids]
    if self.mapped is None:
      leg_length = joint_pos[:, self.length_ids]
    else:
      leg_length = self.mapped.length(asset)

    # Signed distances past each edge [rad], positive when violated.
    foot_tibia = (
      self.ft_b0j5 + self.ft_slope * j5.abs() - j4n
    ) / self.ft_norm + self.ft_margin
    crank_bar = (
      j4 + self.cb_dj5 * j5.abs() - self.cb_b0l - self.cb_dl * leg_length
    ) / self.cb_norm + self.cb_margin
    foot_tibia, crank_bar = foot_tibia.clamp(min=0.0), crank_bar.clamp(min=0.0)

    log = env.extras["log"]
    for name, v in (("foot_tibia", foot_tibia), ("crank_bar", crank_bar)):
      worst = v.amax(dim=1)
      log[f"Metrics/ankle_collision_{name}_violation_mean"] = worst.mean()
      log[f"Metrics/ankle_collision_{name}_violation_max"] = worst.max()
    return (foot_tibia + crank_bar).sum(dim=1)
