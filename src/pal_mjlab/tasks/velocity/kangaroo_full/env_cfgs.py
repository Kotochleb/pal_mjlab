import math
import re
from dataclasses import replace
from typing import Literal, Mapping

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg, TendonLengthActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains.config import (
  TerrainGeneratorCfg,
  flat,
  pyramid_stairs,
  pyramid_stairs_inv,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.utils.string import resolve_expr

from pal_mjlab.robots import (
  HIP_XY_TENDON_NAMES,
  KANGAROO_TENDON_LENGTHS,
  LOWER_BODY_JOINT_ORDER,
  REGEX_SIMPLE_MODEL_ACTUATED_JOINTS_ONLY,
  REGEX_SIMPLE_MODEL_OBSERVABLE_JOINTS_ONLY,
  SIMPLE_MODEL_JOINT_ORDER,
  ActuatorModel,
  FemurClosure,
  Friction,
  LowerBody,
  MjcfVariant,
  Transmission,
  get_kangaroo_full_model,
  simple_model_action_names,
)
from pal_mjlab.robots.pal_kangaroo_full.actuator_space import (
  ACTUATOR_ORDER,
  LOWER_BODY_ACTUATOR_ORDER,
)
from pal_mjlab.robots.pal_kangaroo_full.kangaroo_full_constants import (
  ANKLE_TENDON_NAMES,
  INIT_STATE,
  load_transmission_maps,
)
from pal_mjlab.tasks.velocity.kangaroo.env_cfgs import (
  configure_kangaroo_rough_env,
  pal_kangaroo_baseline_env_cfg,
)
from pal_mjlab.tasks.velocity.kangaroo_full import mdp
from pal_mjlab.tasks.velocity.kangaroo_full.mdp.dr.actuator_friction import (
  configure_actuator_friction_dr,
)
from pal_mjlab.tasks.velocity.kangaroo_full.mdp.dr.encoder_bias import (
  configure_simple_model_encoder_bias,
)
from pal_mjlab.tasks.velocity.kangaroo_full.mdp.dr.leg_joint_friction import (
  configure_leg_joint_friction_dr,
)
from pal_mjlab.tasks.velocity.kangaroo_full.mdp.dr.tendon import enforce_tendon_lengths
from pal_mjlab.tasks.velocity.mdp.lp_acrl import (
  Curriculum,
  configure_lp_acrl,
  configure_top_speed,
)

# (ankle pitch, femur, knee) per leg, left then right: joint 4 conversion.
ANKLE_PITCH_JOINTS: tuple[tuple[str, str, str], ...] = tuple(
  (f"leg_{side}_4_joint", f"leg_{side}_femur_joint", f"leg_{side}_knee_joint")
  for side in ("left", "right")
)
ANKLE_ROLL_JOINTS: tuple[str, ...] = ("leg_left_5_joint", "leg_right_5_joint")

LEG_LENGTH_FROM_KNEE_JOINTS: tuple[tuple[str, str], ...] = (
  ("leg_left_length_joint", "leg_left_knee_joint"),
  ("leg_right_length_joint", "leg_right_knee_joint"),
)


# The simple model's hip / ankle envelope rewards. The full models replace them
# (configure_full_model_limits) with limits in their own space that charge the
# same as the envelope for every limit the envelope has a row for.
SIMPLE_MODEL_ENVELOPE_REWARDS = ("joint_envelope_hip", "joint_envelope_ankle")
ENVELOPE_JOINT_LIMIT_REWARD = "hip_ankle_joint_limits"
ANKLE_PITCH_UPPER_LIMIT_REWARD = "ankle_pitch_upper_limit"
TENDON_LIMIT_REWARD = "tendon_pos_limits"
ACTUATOR_JOINT_LIMIT_REWARD = "dof_pos_limits_actuators"
ANKLE_COLLISION_REWARD = "ankle_collisions"
# Rewards scored like the envelopes (weight included); the joint-4 upper bound
# has no envelope row and stays a standard joint limit.
ENVELOPE_EQUIVALENT_REWARDS = (
  ENVELOPE_JOINT_LIMIT_REWARD,
  TENDON_LIMIT_REWARD,
  ACTUATOR_JOINT_LIMIT_REWARD,
  ANKLE_COLLISION_REWARD,
)
_HIP_ANKLE_JOINTS = r"leg_.*_[2-5]_joint"
# The envelopes bound joints 2, 3 and 5 on both sides but joint 4 only from
# below (j4n_min; the full models' joint 4 is j4n).
_ENVELOPE_JOINT_SIDES = {r"leg_.*_[235]_joint": "both", r"leg_.*_4_joint": "lower"}
_HIP_STROKES = r"leg_.*_[23]_actuator"
_ANKLE_STROKES = r"leg_.*_[45]_actuator"


def configure_full_model_limits(
  cfg: ManagerBasedRlEnvCfg,
  *,
  has_leg_length_joint: bool,
  strokes: Literal["tendons", "actuator_joints"] | None,
) -> None:
  """Replaces the simple model's hip / ankle envelopes with limits in the full
  model's own space, charging what the envelope charges for every limit it has
  a row for: weight, margins and fitted constants are read off the envelope
  terms themselves.

  - joints 2, 3, 5 (both sides) and 4 (lower, j4n_min): hard range moved in by
    the envelope's joint shrink, at the envelope weight;
  - joint 4's upper bound (no envelope row): soft limit at the joint-limit weight;
  - hip XY / ankle strokes on the actuator tendons (``strokes="tendons"``) or
    actuator joints (``"actuator_joints"``): range moved in by the envelope's
    actuator shrink, overshoot in joint-space rad (the envelope's row norm);
  - foot-tibia / crank-bar collisions: ``ankle_collision_limits``.

  Joints 2-5 leave ``dof_pos_limits``, which keeps every other joint.
  """
  hip = cfg.rewards.pop("joint_envelope_hip")
  ankle = cfg.rewards.pop("joint_envelope_ankle")
  weight = hip.weight
  hip_shrink, ankle_shrink = hip.params["shrink"], ankle.params["shrink"]
  assert ankle.weight == weight and ankle_shrink["joint"] == hip_shrink["joint"]

  joint_limits = cfg.rewards["dof_pos_limits"]
  names = joint_limits.params["asset_cfg"].joint_names
  names = (names,) if isinstance(names, str) else tuple(names)
  joint_limits.params["asset_cfg"] = SceneEntityCfg(
    "robot",
    joint_names=tuple(
      f"^(?!{_HIP_ANKLE_JOINTS}$)" + n.removeprefix("^") for n in names
    ),
  )
  cfg.rewards[ENVELOPE_JOINT_LIMIT_REWARD] = RewardTermCfg(
    func=mdp.sided_joint_pos_limits,
    weight=weight,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(_HIP_ANKLE_JOINTS,)),
      "sides": _ENVELOPE_JOINT_SIDES,
      "margin": hip_shrink["joint"],
    },
  )
  cfg.rewards[ANKLE_PITCH_UPPER_LIMIT_REWARD] = RewardTermCfg(
    func=mdp.sided_joint_pos_limits,
    weight=joint_limits.weight,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(r"leg_.*_4_joint",)),
      "sides": {r"leg_.*_4_joint": "upper"},
      "margin": None,
    },
  )

  hip_act = hip.params["limits"]["actuator"]
  ankle_act = ankle.params["limits"]["actuator"]
  stroke_params = {
    # |d stroke / d (j2, j3)| and |d stroke / d (j4, j5)| [m/rad].
    "stroke_per_rad": {
      _HIP_STROKES: math.hypot(hip_act["dadj2"], hip_act["dadj3"]),
      _ANKLE_STROKES: math.hypot(ankle_act["dadj4"], ankle_act["dadj5"]),
    },
    "stroke_margin": {
      _HIP_STROKES: hip_shrink["actuator"],
      _ANKLE_STROKES: ankle_shrink["actuator"],
    },
  }
  if strokes == "tendons":
    cfg.rewards[TENDON_LIMIT_REWARD] = RewardTermCfg(
      func=mdp.tendon_pos_limits,
      weight=weight,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", tendon_names=HIP_XY_TENDON_NAMES + ANKLE_TENDON_NAMES
        ),
        **stroke_params,
      },
    )
  elif strokes == "actuator_joints":
    cfg.rewards[ACTUATOR_JOINT_LIMIT_REWARD] = RewardTermCfg(
      func=mdp.actuator_joint_pos_limits,
      weight=weight,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(r"leg_.*_[2-5]_actuator",)),
        **stroke_params,
      },
    )

  leg_length = (
    {"leg_length_joints": tuple(length for length, _ in LEG_LENGTH_FROM_KNEE_JOINTS)}
    if has_leg_length_joint
    else {"mapped_joints": LEG_LENGTH_FROM_KNEE_JOINTS}
  )
  cfg.rewards[ANKLE_COLLISION_REWARD] = RewardTermCfg(
    func=mdp.ankle_collision_limits,
    weight=ankle.weight,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "limits": ankle.params["limits"],
      "ankle_pitch_joints": ANKLE_PITCH_JOINTS,
      "ankle_roll_joints": ANKLE_ROLL_JOINTS,
      "shrink": {"foot_tibia": ankle_shrink["joint"], "crank": ankle_shrink["crank"]},
      **leg_length,
    },
  )


def pal_kangaroo_full_baseline_env_cfg(
  play: bool = False,
  transmission: Transmission = "actuator",
  femur_closure: FemurClosure = "prismatic",
  mjcf: MjcfVariant = "tendons",
  lower_body: LowerBody = False,
  ankle_normalized: bool = False,
  actuator_model: ActuatorModel = "builtin",
  friction: Friction = "nominal",
) -> ManagerBasedRlEnvCfg:
  cfg = pal_kangaroo_baseline_env_cfg(play)

  model = get_kangaroo_full_model(
    transmission=transmission,
    femur_closure=femur_closure,
    mjcf=mjcf,
    lower_body=lower_body,
    actuator_model=actuator_model,
    friction=friction,
  )
  cfg.scene.entities = {"robot": model["robot_cfg"]}

  joint_order = (
    LOWER_BODY_JOINT_ORDER if model["lower_body"] else SIMPLE_MODEL_JOINT_ORDER
  )
  leg_length_action = model["leg_length_action"]
  if leg_length_action is None:
    cfg.actions = {
      "joint_pos": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=model["joint_actuator_names"],
        scale=model["joint_action_scale"],
        use_default_offset=True,
      )
    }
  else:
    cfg.actions = {
      "joint_pos": mdp.MappedLegLengthPositionActionCfg(
        entity_name="robot",
        actuator_names=simple_model_action_names(
          joint_order,
          model["joint_actuator_names"],
          leg_length_action,
          LEG_LENGTH_FROM_KNEE_JOINTS,
        ),
        preserve_order=True,
        scale={**model["joint_action_scale"], **leg_length_action["scale"]},
        use_default_offset=True,
        mapped_joints=LEG_LENGTH_FROM_KNEE_JOINTS,
      )
    }
  for name, tendon_action in (
    ("hip_z_pos", model["hip_z_tendon_action"]),
    ("hip_xy_pos", model["hip_xy_tendon_action"]),
    ("ankle_pos", model["ankle_tendon_action"]),
  ):
    if tendon_action is None:
      continue
    cfg.actions[name] = TendonLengthActionCfg(
      entity_name="robot",
      actuator_names=tendon_action["actuator_names"],
      preserve_order=True,
      scale=tendon_action["scale"],
      offset=tendon_action["offset"],
    )
  configure_simple_model_encoder_bias(cfg, joint_order, model["has_leg_length_joint"])
  configure_leg_joint_friction_dr(cfg, transmission)
  configure_actuator_friction_dr(cfg, transmission, friction)

  for group in ("actor", "critic"):
    for term, mode in (("joint_pos", "pos"), ("joint_vel", "vel")):
      term_cfg = cfg.observations[group].terms[term]
      if term_cfg.func is mdp.ankle_femur_normalized:
        continue  # Term object shared by actor and critic, already converted.
      if model["has_leg_length_joint"]:
        term_cfg.params["asset_cfg"] = SceneEntityCfg(
          "robot",
          joint_names=joint_order,
          preserve_order=True,
        )
      else:
        params = {
          "asset_cfg": SceneEntityCfg("robot"),
          "joint_order": joint_order,
          "mapped_joints": LEG_LENGTH_FROM_KNEE_JOINTS,
          "mode": mode,
        }
        if "biased" in term_cfg.params:
          params["biased"] = term_cfg.params["biased"]
        term_cfg.func = mdp.joint_state_with_mapped_leg_length
        term_cfg.params = params

      if ankle_normalized:
        inner_cfg = ObservationTermCfg(func=term_cfg.func, params=term_cfg.params)
        term_cfg.func = mdp.ankle_femur_normalized
        term_cfg.params = {
          "asset_cfg": SceneEntityCfg("robot"),
          "joint_order": joint_order,
          "ankle_pitch_joints": ANKLE_PITCH_JOINTS,
          "inner": inner_cfg,
          "mode": mode,
        }

  if not model["has_leg_length_joint"]:
    cfg.rewards.pop("joint_vel_limits", None)
    for pose_type in ("std_walking", "std_running"):
      cfg.rewards["pose"].params[pose_type].pop(r"leg_.*_length_.*", None)

  if model["lower_body"]:
    for pose_type in ("std_walking", "std_running"):
      cfg.rewards["pose"].params[pose_type].pop(r"arm_.*_1_.*", None)
      cfg.rewards["pose"].params[pose_type].pop(r"arm_.*_4_.*", None)
      cfg.rewards["pose"].params[pose_type].pop(r"arm_.*_(?![14]_joint)\d+_joint", None)

  cfg.rewards["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=REGEX_SIMPLE_MODEL_OBSERVABLE_JOINTS_ONLY
  )
  cfg.rewards["pose"].params["asset_cfg"].joint_names = (
    REGEX_SIMPLE_MODEL_ACTUATED_JOINTS_ONLY,
  )
  cfg.rewards["pose"].params["std_standing"] = {
    REGEX_SIMPLE_MODEL_ACTUATED_JOINTS_ONLY: 0.05
  }

  # Hip / ankle limits in the tendon model's own space, charged like the
  # envelopes; "joint" deletes the actuator tendons, so it has no stroke limits.
  configure_full_model_limits(
    cfg,
    has_leg_length_joint=model["has_leg_length_joint"],
    strokes=None if transmission == "joint" else "tendons",
  )

  entity_cfg = SceneEntityCfg("robot")

  def _add_tendon_eq_metrics(prefix: str, tendon_names: tuple[str, ...]) -> None:
    asset_cfg = SceneEntityCfg("robot", tendon_names=tendon_names)
    for reduction in ("mean", "max"):
      cfg.metrics[f"{prefix}_eq_{reduction}_violation"] = MetricsTermCfg(
        func=mdp.tendon_equality_constraint_violation,
        params={
          "asset_cfg": asset_cfg,
          "mode": "violation",
          "reduction": reduction,
        },
      )

  def _add_joint_eq_metrics(prefix: str, constraint_names: tuple[str, ...]) -> None:
    for reduction in ("mean", "max"):
      cfg.metrics[f"{prefix}_eq_{reduction}_violation"] = MetricsTermCfg(
        func=mdp.joint_equality_constraint_violation,
        params={
          "asset_cfg": entity_cfg,
          "constraint_names": constraint_names,
          "reduction": reduction,
        },
      )

  def _add_connect_eq_metrics(prefix: str, constraint_names: tuple[str, ...]) -> None:
    for axis in ("x", "y", "z"):
      cfg.metrics[f"{prefix}_eq_mean_violation_{axis}"] = MetricsTermCfg(
        func=mdp.connect_equality_constraint_violation,
        params={
          "asset_cfg": entity_cfg,
          "constraint_names": constraint_names,
          "axis": axis,
          "reduction": "mean",
        },
      )
    for reduction in ("mean", "max"):
      cfg.metrics[f"{prefix}_eq_{reduction}_violation"] = MetricsTermCfg(
        func=mdp.connect_equality_constraint_violation,
        params={
          "asset_cfg": entity_cfg,
          "constraint_names": constraint_names,
          "axis": None,
          "reduction": reduction,
        },
      )

  if model["has_ankle_tibia_bar_tendons"]:
    _add_tendon_eq_metrics("ankle_tibia_bars", (r"(left|right)_ankle_tibia_bar_(l|r)",))
  if model["has_butterfly_decoupler_coupling"]:
    _add_joint_eq_metrics(
      "butterfly_decoupler", (r"(left|right)_butterfly_decoupler_coupling",)
    )

  if model["has_femur_linkage_tendons"]:
    _add_tendon_eq_metrics("hip_xy_link", (r"(left|right)_hip_xy_link",))
    _add_tendon_eq_metrics("femur_rod", (r"(left|right)_femur_rod",))
  else:
    _add_connect_eq_metrics("leg_length_connect", (r"leg_(left|right)_length_connect",))

  if model["has_joint_equalities"]:
    for metric_name, reduction in (
      ("joint_eq_mean_violation", "mean"),
      ("joint_eq_max_violation", "max"),
    ):
      cfg.metrics[metric_name] = MetricsTermCfg(
        func=mdp.joint_equality_constraint_violation,
        params={
          "asset_cfg": entity_cfg,
          "constraint_names": (r".*",),
          "reduction": reduction,
        },
      )

  if model["has_knee_rod_tendons"]:
    cfg.events["tendon_lengths"] = EventTermCfg(
      mode="reset",
      func=enforce_tendon_lengths,
      params={"lengths": KANGAROO_TENDON_LENGTHS},
    )
    knee_rods_cfg = SceneEntityCfg("robot", tendon_names=(r"(left|right)_knee_rods",))
    for metric_name, reduction in (
      ("knee_rods_eq_mean_violation", "mean"),
      ("knee_rods_eq_max_violation", "max"),
    ):
      cfg.metrics[metric_name] = MetricsTermCfg(
        func=mdp.tendon_equality_constraint_violation,
        params={
          "asset_cfg": knee_rods_cfg,
          "mode": "violation",
          "reduction": reduction,
        },
      )

  return cfg


def pal_kangaroo_full_rough_env_cfg(
  play: bool = False,
  transmission: Transmission = "actuator",
  femur_closure: FemurClosure = "prismatic",
  mjcf: MjcfVariant = "tendons",
  lower_body: LowerBody = False,
  ankle_normalized: bool = False,
  actuator_model: ActuatorModel = "builtin",
  friction: Friction = "nominal",
  curriculum: Curriculum = "default",
) -> ManagerBasedRlEnvCfg:
  cfg = pal_kangaroo_full_baseline_env_cfg(
    play=play,
    transmission=transmission,
    femur_closure=femur_closure,
    mjcf=mjcf,
    lower_body=lower_body,
    ankle_normalized=ankle_normalized,
    actuator_model=actuator_model,
    friction=friction,
  )
  cfg = configure_kangaroo_rough_env(cfg, play=play)
  return configure_lp_acrl(cfg, curriculum, play=play)


_STAIRS_TILE_SIZE = 8.0
_STAIRS_PLATFORM_WIDTH = 1.5
"""Side of the flat square on top of every peak and at the bottom of every pit [m]."""
_STAIRS_MIN_WIDTH_TO_HEIGHT = 1.5
"""Every tread is at least this many times as deep as the tallest step of its
staircase's height range."""


def _platform_pyramid_stairs(
  *,
  proportion: float,
  step_height_range: tuple[float, float],
  step_width: float,
  border_width: float = 0.5,
  inverted: bool = False,
):
  """Pyramid stairs whose summit is a ``_STAIRS_PLATFORM_WIDTH`` square.

  With ``inverted=True`` the pyramid goes down into the ground instead, ending in
  a pit bottom of the same size.

  mjlab fits ``int((inner - platform_width) / (2 * step_width))`` steps and turns
  the leftover into the top platform. The border is grown (from ``border_width``)
  so the inner width is the platform plus a whole number of tread pairs, leaving
  exactly ``_STAIRS_PLATFORM_WIDTH`` on top; passing ``platform_width`` half a
  tread smaller keeps the step count stable against float round-off.

  ``step_width`` is raised to ``_STAIRS_MIN_WIDTH_TO_HEIGHT`` times the top of
  ``step_height_range`` when it is shallower than that (one width serves every
  difficulty row).
  """
  step_width = max(step_width, _STAIRS_MIN_WIDTH_TO_HEIGHT * step_height_range[1])
  inner = _STAIRS_TILE_SIZE - 2 * border_width
  num_steps = int((inner - _STAIRS_PLATFORM_WIDTH) / (2 * step_width))
  make = pyramid_stairs_inv if inverted else pyramid_stairs
  return make(
    proportion=proportion,
    step_height_range=step_height_range,
    step_width=step_width,
    platform_width=_STAIRS_PLATFORM_WIDTH - 0.5 * step_width,
    border_width=0.5
    * (_STAIRS_TILE_SIZE - _STAIRS_PLATFORM_WIDTH - 2 * num_steps * step_width),
  )


def pal_kangaroo_full_stairs_rough_env_cfg(
  play: bool = False,
  transmission: Transmission = "actuator",
  femur_closure: FemurClosure = "prismatic",
  mjcf: MjcfVariant = "tendons",
  lower_body: LowerBody = False,
  ankle_normalized: bool = False,
  actuator_model: ActuatorModel = "builtin",
  friction: Friction = "nominal",
  curriculum: Curriculum = "default",
) -> ManagerBasedRlEnvCfg:
  cfg = pal_kangaroo_full_baseline_env_cfg(
    play=play,
    transmission=transmission,
    femur_closure=femur_closure,
    mjcf=mjcf,
    lower_body=lower_body,
    ankle_normalized=ankle_normalized,
    actuator_model=actuator_model,
    friction=friction,
  )
  cfg = configure_kangaroo_rough_env(cfg, play=play)
  cfg.observations["actor"].terms["height_scan"] = ObservationTermCfg(
    func=mdp.height_scan,
    params={"sensor_name": "terrain_scan"},
    scale=1 / 2.0,
  )
  cfg.rewards.pop("foot_swing_height", None)
  # Stepping up and down stairs needs fast leg-length strokes; drop the
  # leg-length joint velocity penalty.
  cfg.rewards.pop("joint_vel_limits", None)
  cfg.rewards["pose"].weight *= 0.75
  # Robots spawn on the summit (or pit-bottom) platform, _STAIRS_PLATFORM_WIDTH wide.
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.2, 0.2),
    "y": (-0.2, 0.2),
    "z": (0.01, 0.05),
    "yaw": (-3.14, 3.14),
  }
  # (proportion, step_height_range, step_width, border_width) per staircase, with
  # step_width raised to 1.5x the tallest step where needed; each
  # one is generated both as a peak and, under "inv_<name>", as a pit.
  stairs = {
    "easy_stairs": (0.35, (0.02, 0.05), 0.40, 1.0),
    "moderate_stairs": (0.25, (0.05, 0.08), 0.35, 0.8),
    "challenging_stairs": (0.15, (0.08, 0.10), 0.30, 0.5),
    "very_challenging_stairs": (0.15, (0.10, 0.20), 0.30, 0.5),
    "more_very_challenging_stairs": (0.15, (0.20, 0.30), 0.30, 0.5),
    "more_more_very_challenging_stairs": (0.15, (0.30, 0.40), 0.30, 0.5),
    "more_more_more_very_challenging_stairs": (0.15, (0.40, 0.50), 0.30, 0.5),
  }
  sub_terrains = {"flat": flat(proportion=0.5)}
  for inverted in (False, True):
    for name, (proportion, heights, step_width, border_width) in stairs.items():
      sub_terrains[f"inv_{name}" if inverted else name] = _platform_pyramid_stairs(
        proportion=proportion,
        step_height_range=heights,
        step_width=step_width,
        border_width=border_width,
        inverted=inverted,
      )
  cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    size=(_STAIRS_TILE_SIZE, _STAIRS_TILE_SIZE),
    border_width=20.0,
    num_rows=10,
    num_cols=4,
    curriculum=True,
    sub_terrains=sub_terrains,
    add_lights=True,
  )
  return configure_lp_acrl(cfg, curriculum, play=play)


def pal_kangaroo_full_flat_env_cfg(
  play: bool = False,
  transmission: Transmission = "actuator",
  femur_closure: FemurClosure = "prismatic",
  mjcf: MjcfVariant = "tendons",
  lower_body: LowerBody = False,
  ankle_normalized: bool = False,
  actuator_model: ActuatorModel = "builtin",
  friction: Friction = "nominal",
  curriculum: Curriculum = "default",
) -> ManagerBasedRlEnvCfg:
  cfg = pal_kangaroo_full_baseline_env_cfg(
    play=play,
    transmission=transmission,
    femur_closure=femur_closure,
    mjcf=mjcf,
    lower_body=lower_body,
    ankle_normalized=ankle_normalized,
    actuator_model=actuator_model,
    friction=friction,
  )

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = 64

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  assert cfg.curriculum is not None
  assert "terrain_levels" in cfg.curriculum
  del cfg.curriculum["terrain_levels"]

  if play:
    assert "command_vel" in cfg.curriculum
    del cfg.curriculum["command_vel"]

    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-1.5, 2.0)
    twist_cmd.ranges.ang_vel_z = (-0.7, 0.7)

  return configure_lp_acrl(cfg, curriculum, play=play)


# Actor noise half-widths as (leg screw, direct-drive joint), from the
# KangarooFullEnv-JointToAct branch of pal-robotics/pal_mjlab.
ACTUATOR_OBS_NOISE: dict[str, tuple[float, float]] = {
  "pos": (0.001, 0.01),
  "vel": (0.05, 0.5),
}
# Encoder bias half-widths per actuator, from the same branch.
ACTUATOR_ENCODER_BIAS: dict[str, float] = {
  r"leg_(left|right)_1_actuator": 0.0006,
  r"leg_(left|right)_[23]_actuator": 0.0007,
  r"leg_(left|right)_[45]_actuator": 0.0004,
  r"leg_(left|right)_length_actuator": 0.00133,
  r"(pelvis|arm)_.*_joint": 0.015,
}


def configure_actuator_space(
  cfg: ManagerBasedRlEnvCfg,
  lower_body: bool,
  reference_positions: Mapping[str, float],
) -> ManagerBasedRlEnvCfg:
  """Makes a flat "actuator" transmission cfg's actor observe actuators only,
  on either full model.

  The actor's joint terms read screws instead, and the passive femur and knee
  joints drop out. Its noise is ``ACTUATOR_OBS_NOISE`` and its encoder bias
  ``ACTUATOR_ENCODER_BIAS``. Its ``actions`` term already is actuator space
  under this transmission. The critic keeps its joint terms and gains the
  actuator ones, and rewards are left untouched.

  ``reference_positions`` overrides the zero of relative readings wherever the
  entity's default joint position is not the stance.
  """
  names = LOWER_BODY_ACTUATOR_ORDER if lower_body else ACTUATOR_ORDER
  reader_params = {
    "asset_cfg": SceneEntityCfg("robot"),
    "reference_positions": dict(reference_positions),
  }

  # -- Encoder bias.
  del cfg.events["leg_length_encoder_bias"]
  cfg.events["encoder_bias"] = EventTermCfg(
    mode="startup",
    func=mdp.actuator_encoder_bias,
    params={
      **reader_params,
      "bias_half_ranges": {
        name: next(
          half_range
          for expr, half_range in ACTUATOR_ENCODER_BIAS.items()
          if re.fullmatch(expr, name)
        )
        for name in names
      },
    },
  )
  for name in ("hip_z_pos", "hip_xy_pos", "ankle_pos"):
    action = cfg.actions[name]
    if isinstance(action, TendonLengthActionCfg):
      cfg.actions[name] = mdp.ActuatorBiasedTendonLengthActionCfg(
        entity_name=action.entity_name,
        actuator_names=action.actuator_names,
        preserve_order=action.preserve_order,
        scale=action.scale,
        offset=action.offset,
      )

  # -- Observations.
  def _actuator_term(
    mode: str, noisy: bool = False, biased: bool = False
  ) -> ObservationTermCfg:
    noise = None
    if noisy:
      screw, direct_drive = ACTUATOR_OBS_NOISE[mode]
      half_widths = tuple(
        screw if name.startswith("leg_") else direct_drive for name in names
      )
      noise = Unoise(n_min=tuple(-x for x in half_widths), n_max=half_widths)
    params = {**reader_params, "actuator_names": names, "mode": mode}
    if biased:
      params["biased"] = True
    return ObservationTermCfg(func=mdp.actuator_state, params=params, noise=noise)

  actor_terms: dict = {}
  for key, term in cfg.observations["actor"].terms.items():
    if key == "joint_pos":
      actor_terms["actuator_pos"] = _actuator_term(
        "pos", noisy=True, biased=term.params.get("biased", False)
      )
    elif key == "joint_vel":
      actor_terms["actuator_vel"] = _actuator_term("vel", noisy=True)
    else:
      actor_terms[key] = term
  cfg.observations["actor"].terms = actor_terms

  critic_terms: dict = {}
  for key, term in cfg.observations["critic"].terms.items():
    critic_terms[key] = term
    if key == "joint_vel":
      critic_terms["actuator_pos"] = _actuator_term("pos")
      critic_terms["actuator_vel"] = _actuator_term("vel")
  cfg.observations["critic"].terms = critic_terms
  return cfg


def pal_kangaroo_full_flat_actuator_space_env_cfg(
  play: bool = False,
  femur_closure: FemurClosure = "prismatic",
  mjcf: MjcfVariant = "tendons",
  lower_body: LowerBody = False,
  actuator_model: ActuatorModel = "builtin",
  friction: Friction = "nominal",
  curriculum: Curriculum = "default",
) -> ManagerBasedRlEnvCfg:
  """Flat walking with an actor that observes actuators only.

  Only the "actuator" transmission acts in that space too, so it is the only
  one offered, and there is no ankle observation variant to choose.
  """
  cfg = pal_kangaroo_full_flat_env_cfg(
    play=play,
    transmission="actuator",
    femur_closure=femur_closure,
    mjcf=mjcf,
    lower_body=lower_body,
    actuator_model=actuator_model,
    friction=friction,
    curriculum=curriculum,
  )
  model = get_kangaroo_full_model(
    transmission="actuator",
    femur_closure=femur_closure,
    mjcf=mjcf,
    lower_body=lower_body,
    actuator_model=actuator_model,
    friction=friction,
  )
  # This model's INIT_STATE leaves the leg-length screw at zero, the fully
  # extended leg, and its stance is stated as a leg length instead.
  leg_length = load_transmission_maps().leg_length
  sides = ("left", "right")
  # INIT_STATE keys may be regexes (e.g. "leg_.*_length_joint").
  stance_lengths = resolve_expr(
    INIT_STATE.joint_pos, tuple(f"leg_{side}_length_joint" for side in sides)
  )
  stance_screws = {
    f"leg_{side}_length_actuator": float(
      leg_length.slider_of_distance(torch.tensor(length))
    )
    for side, length in zip(sides, stance_lengths, strict=True)
  }
  return configure_actuator_space(
    cfg,
    lower_body=model["lower_body"],
    reference_positions={
      **stance_screws,
      **model["hip_z_tendon_action"]["offset"],
      **model["hip_xy_tendon_action"]["offset"],
      **model["ankle_tendon_action"]["offset"],
    },
  )


# Steps are env steps (common_step_counter); iterations * num_steps_per_env.
_STEPS_PER_ITERATION = 24
FLAT_FORWARD_LIN_VEL_X_MAX = 7.0
FLAT_FORWARD_LIN_VEL_X_BUCKET = 1.0
# Consecutive buckets start this far apart, so each overlaps the previous one
# by three quarters of its width: 0-1, 0.25-1.25, 0.5-1.5, ...
FLAT_FORWARD_LIN_VEL_X_STRIDE = 0.25
# (bucket upper bound <= limit, iterations spent in that bucket); faster
# buckets are held longer.
FLAT_FORWARD_BUCKET_ITERATIONS = ((1.5, 250), (3.0, 500), (math.inf, 1000))
# Yaw rate is kept at a quarter of the flat task's (-0.7, 0.7) range.
FLAT_FORWARD_ANG_VEL_Z = (-0.7 / 4, 0.7 / 4)
# Commands with |vx| at or above this are held for FLAT_FORWARD_HOLD_TIME_RANGE
# seconds (instead of the default 3-8 s) and never turned into standing.
FLAT_FORWARD_HOLD_SPEED_THRESHOLD = 2.5
FLAT_FORWARD_HOLD_TIME_RANGE = (10.0, 20.0)


def flat_forward_velocity_stages() -> list[dict]:
  """Forward vx is sampled from overlapping 1 m/s buckets: 0-1, 0.25-1.25, ...

  Each bucket replaces the previous one (no backward commands), but shares
  three quarters of its range with it. A bucket with upper bound <= 1.5 m/s
  lasts 250 iterations, <= 3.0 m/s 500, and faster ones 1000, up to
  FLAT_FORWARD_LIN_VEL_X_MAX. Lateral vy is zero and yaw rate stays at
  FLAT_FORWARD_ANG_VEL_Z throughout.
  """
  num_buckets = (
    round(
      (FLAT_FORWARD_LIN_VEL_X_MAX - FLAT_FORWARD_LIN_VEL_X_BUCKET)
      / FLAT_FORWARD_LIN_VEL_X_STRIDE
    )
    + 1
  )
  stages: list[dict] = []
  iteration = 0
  for k in range(num_buckets):
    lower = k * FLAT_FORWARD_LIN_VEL_X_STRIDE
    upper = lower + FLAT_FORWARD_LIN_VEL_X_BUCKET
    stage: dict = {
      "step": iteration * _STEPS_PER_ITERATION,
      "lin_vel_x": (lower, upper),
    }
    if k == 0:
      stage["lin_vel_y"] = (0.0, 0.0)
      stage["ang_vel_z"] = FLAT_FORWARD_ANG_VEL_Z
    stages.append(stage)
    iteration += next(
      n for limit, n in FLAT_FORWARD_BUCKET_ITERATIONS if upper <= limit + 1e-9
    )
  return stages


def pal_kangaroo_full_flat_high_speed_env_cfg(
  play: bool = False,
  transmission: Transmission = "actuator",
  femur_closure: FemurClosure = "prismatic",
  mjcf: MjcfVariant = "tendons",
  lower_body: LowerBody = False,
  ankle_normalized: bool = False,
  actuator_model: ActuatorModel = "builtin",
  friction: Friction = "nominal",
  curriculum: Curriculum = "default",
) -> ManagerBasedRlEnvCfg:
  """Flat task whose default curriculum steps forward vx buckets to 7 m/s."""
  if curriculum != "default":
    raise ValueError("FlatHighSpeed is only defined with the default curriculum")
  cfg = pal_kangaroo_full_flat_env_cfg(
    play=play,
    transmission=transmission,
    femur_closure=femur_closure,
    mjcf=mjcf,
    lower_body=lower_body,
    ankle_normalized=ankle_normalized,
    actuator_model=actuator_model,
    friction=friction,
    curriculum=curriculum,
  )
  return configure_flat_high_speed(cfg, play=play)


def configure_flat_high_speed(
  cfg: ManagerBasedRlEnvCfg, play: bool = False
) -> ManagerBasedRlEnvCfg:
  """Turns a flat default-curriculum cfg into the FlatHighSpeed task.

  Shared by pal_kangaroo_full and pal_kangaroo_full_full.
  """
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  cfg.scene.entities["robot"] = replace(
    robot,
    articulation=replace(robot.articulation, soft_joint_pos_limit_factor=0.995),
  )

  cfg.rewards.pop("joint_vel_limits", None)
  cfg.rewards.pop("foot_swing_height", None)
  for reward_name in (
    "upright",
    # "angular_momentum",
    "body_ang_vel",
    "foot_clearance",
    "soft_landing",
  ):
    cfg.rewards.pop(reward_name, None)
  cfg.rewards["pose"].weight *= 1.0
  # Above 0.75 m/s the pose reward is effectively off: variance 1e5 on every joint.
  cfg.rewards["pose"].params["running_threshold"] = 0.75
  cfg.rewards["pose"].params["std_running"] = {".*": math.sqrt(1e5)}
  cfg.rewards["track_linear_velocity"].weight *= 1.25
  cfg.rewards["action_rate_l2"].weight *= 0.5

  cfg.episode_length_s *= 2
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  cfg.commands["twist"] = mdp.HighSpeedHoldVelocityCommandCfg.from_uniform(
    twist_cmd,
    hold_speed_threshold=FLAT_FORWARD_HOLD_SPEED_THRESHOLD,
    hold_time_range=FLAT_FORWARD_HOLD_TIME_RANGE,
  )

  assert cfg.curriculum is not None
  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (0.0, FLAT_FORWARD_LIN_VEL_X_MAX)
    twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
    twist_cmd.ranges.ang_vel_z = FLAT_FORWARD_ANG_VEL_Z
  else:
    cfg.curriculum["command_vel"].params["velocity_stages"] = (
      flat_forward_velocity_stages()
    )
  return cfg


def pal_kangaroo_full_top_speed_env_cfg(
  play: bool = False,
  transmission: Transmission = "actuator",
  femur_closure: FemurClosure = "prismatic",
  mjcf: MjcfVariant = "tendons",
  lower_body: LowerBody = False,
  ankle_normalized: bool = False,
  actuator_model: ActuatorModel = "builtin",
  friction: Friction = "nominal",
  curriculum: Curriculum = "lp_acrl",
) -> ManagerBasedRlEnvCfg:
  """Flat LP-ACRL task with vx up to 10 m/s and doubled vy/yaw-rate ranges."""
  if curriculum != "lp_acrl":
    raise ValueError("TopSpeed is only defined with the LP-ACRL curriculum")
  cfg = pal_kangaroo_full_flat_env_cfg(
    play=play,
    transmission=transmission,
    femur_closure=femur_closure,
    mjcf=mjcf,
    lower_body=lower_body,
    ankle_normalized=ankle_normalized,
    actuator_model=actuator_model,
    friction=friction,
    curriculum=curriculum,
  )
  return configure_top_speed(cfg)
