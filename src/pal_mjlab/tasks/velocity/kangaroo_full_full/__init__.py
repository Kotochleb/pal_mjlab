from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from pal_mjlab.tasks.velocity.kangaroo_full.rl_cfg import (
  pal_kangaroo_full_ppo_runner_cfg,
)
from pal_mjlab.tasks.velocity.lp_acrl_runner import LpAcrlVelocityOnPolicyRunner

from .env_cfgs import (
  pal_kangaroo_full_full_flat_actuator_space_env_cfg,
  pal_kangaroo_full_full_flat_env_cfg,
  pal_kangaroo_full_full_flat_high_speed_env_cfg,
  pal_kangaroo_full_full_rough_env_cfg,
  pal_kangaroo_full_full_top_speed_env_cfg,
)

# One task per actuation variant, on flat and on rough terrain, plus the flat
# "TopSpeed" task (vx up to 10 m/s, doubled vy/yaw rate) and "FlatHighSpeed"
# (default curriculum stepping forward-only, overlapping 1 m/s vx buckets up
# to 7 m/s -- see pal_kangaroo_full's configure_flat_high_speed). Unlike
# pal_kangaroo_full this has no femur_closure or mjcf axis (this MJCF only
# has the one four-bar femur closure and the one XML -- see the module
# docstring on kangaroo_full_full_constants.py), so four model axes --
# transmission, lower_body, ankle_normalized and actuator_model -- plus the
# curriculum identify each task (the legacy default has no curriculum suffix).
# No "Joint" here: this MJCF has no leg_.*_length_joint for it to servo, so
# kangaroo_full_full_constants.py's Transmission only allows "actuator"/"lut"
# (see its module docstring).
_TRANSMISSION_VARIANTS = {"Actuator": "actuator", "Lut": "lut"}
_BODY_VARIANTS = {"FullBody": False, "LowerBody": True}
_ANKLE_OBS_VARIANTS = {"AnkleRaw": False, "AnkleNormalized": True}
# Both "Actuator" and "Lut" read this -- see pal_kangaroo_full's __init__.py.
_ACTUATOR_MODEL_VARIANTS = {"Builtin": "builtin", "DcMotor": "dc_motor"}
# See pal_kangaroo_full's __init__.py.
_FRICTION_VARIANTS = {"": "nominal", "High": "high"}

# Keep existing ids for the default curriculum; add an independent LP-ACRL axis.
_CURRICULUM_VARIANTS = {"": "default", "LpAcrl": "lp_acrl"}
# TopSpeed only exists with LP-ACRL, so its ids carry no curriculum suffix.
_TOP_SPEED_CURRICULUM_VARIANTS = {"": "lp_acrl"}
# FlatHighSpeed's forward-vx ramp lives in the default curriculum only.
_FLAT_HIGH_SPEED_CURRICULUM_VARIANTS = {"": "default"}

for _terrain, _env_cfg_fn, _curriculum_variants in (
  ("Flat", pal_kangaroo_full_full_flat_env_cfg, _CURRICULUM_VARIANTS),
  (
    "FlatHighSpeed",
    pal_kangaroo_full_full_flat_high_speed_env_cfg,
    _FLAT_HIGH_SPEED_CURRICULUM_VARIANTS,
  ),
  ("Rough", pal_kangaroo_full_full_rough_env_cfg, _CURRICULUM_VARIANTS),
  (
    "TopSpeed",
    pal_kangaroo_full_full_top_speed_env_cfg,
    _TOP_SPEED_CURRICULUM_VARIANTS,
  ),
):
  for _transmission_name, _transmission in _TRANSMISSION_VARIANTS.items():
    for _body_name, _lower_body in _BODY_VARIANTS.items():
      for _ankle_obs_name, _ankle_normalized in _ANKLE_OBS_VARIANTS.items():
        for _actuator_model_name, _actuator_model in _ACTUATOR_MODEL_VARIANTS.items():
          for _friction_name, _friction in _FRICTION_VARIANTS.items():
            _variant = {
              "transmission": _transmission,
              "lower_body": _lower_body,
              "ankle_normalized": _ankle_normalized,
              "actuator_model": _actuator_model,
              "friction": _friction,
            }
            _friction_suffix = f"-Friction-{_friction_name}" if _friction_name else ""
            for _curriculum_name, _curriculum in _curriculum_variants.items():
              _curriculum_suffix = (
                f"-Curriculum-{_curriculum_name}" if _curriculum_name else ""
              )
              register_mjlab_task(
                task_id=(
                  f"Mjlab-Velocity-{_terrain}-Pal-Kangaroo-Full-Full"
                  f"-Transmission-{_transmission_name}"
                  f"-Body-{_body_name}"
                  f"-AnkleObs-{_ankle_obs_name}"
                  f"-ActuatorModel-{_actuator_model_name}"
                  f"{_friction_suffix}"
                  f"{_curriculum_suffix}"
                ),
                env_cfg=_env_cfg_fn(curriculum=_curriculum, **_variant),
                play_env_cfg=_env_cfg_fn(play=True, curriculum=_curriculum, **_variant),
                rl_cfg=pal_kangaroo_full_ppo_runner_cfg(),
                runner_cls=(
                  LpAcrlVelocityOnPolicyRunner
                  if _curriculum == "lp_acrl"
                  else VelocityOnPolicyRunner
                ),
              )

# Flat walking with an actor that observes actuators only -- see
# pal_kangaroo_full's __init__.py.
for _body_name, _lower_body in _BODY_VARIANTS.items():
  for _actuator_model_name, _actuator_model in _ACTUATOR_MODEL_VARIANTS.items():
    for _friction_name, _friction in _FRICTION_VARIANTS.items():
      _variant = {
        "lower_body": _lower_body,
        "actuator_model": _actuator_model,
        "friction": _friction,
      }
      _friction_suffix = f"-Friction-{_friction_name}" if _friction_name else ""
      for _curriculum_name, _curriculum in _CURRICULUM_VARIANTS.items():
        _curriculum_suffix = (
          f"-Curriculum-{_curriculum_name}" if _curriculum_name else ""
        )
        register_mjlab_task(
          task_id=(
            "Mjlab-Velocity-FlatActuatorSpace-Pal-Kangaroo-Full-Full"
            "-Transmission-Actuator"
            f"-Body-{_body_name}"
            f"-ActuatorModel-{_actuator_model_name}"
            f"{_friction_suffix}"
            f"{_curriculum_suffix}"
          ),
          env_cfg=pal_kangaroo_full_full_flat_actuator_space_env_cfg(
            curriculum=_curriculum, **_variant
          ),
          play_env_cfg=pal_kangaroo_full_full_flat_actuator_space_env_cfg(
            play=True, curriculum=_curriculum, **_variant
          ),
          rl_cfg=pal_kangaroo_full_ppo_runner_cfg(),
          runner_cls=(
            LpAcrlVelocityOnPolicyRunner
            if _curriculum == "lp_acrl"
            else VelocityOnPolicyRunner
          ),
        )
