from __future__ import annotations

import mujoco


def delete_tendons(spec: mujoco.MjSpec, names: tuple[str, ...]) -> None:
  """Delete spatial tendons and any equality constraint that references them."""
  targets = set(names)
  for eq in list(spec.equalities):
    if eq.type == mujoco.mjtEq.mjEQ_TENDON and eq.name1 in targets:
      spec.delete(eq)
  for tendon in list(spec.tendons):
    if tendon.name in targets:
      spec.delete(tendon)


def delete_equalities(spec: mujoco.MjSpec, names: tuple[str, ...]) -> None:
  targets = set(names)
  for eq in list(spec.equalities):
    if eq.name in targets:
      spec.delete(eq)


def delete_joints(spec: mujoco.MjSpec, names: tuple[str, ...]) -> None:
  """Delete joints by name, welding their body to its parent."""
  targets = set(names)
  for joint in list(spec.joints):
    if joint.name in targets:
      spec.delete(joint)


def delete_subtrees(spec: mujoco.MjSpec, body_names: tuple[str, ...]) -> None:
  for name in body_names:
    body = spec.body(name)
    if body is None:
      raise ValueError(f"MJCF has no body '{name}' to delete")
    spec.delete(body)

