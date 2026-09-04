"""Single entry point for configuration loading and MuJoCo model composition."""

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import mujoco
import numpy as np
import yaml

from .paths import (
    get_description_mesh_path,
    get_description_meshes,
    get_drawing_scene_path,
    get_robot_mjcf,
)


ConfigInput = str | Path | Mapping[str, Any]


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if (
            isinstance(value, Mapping)
            and isinstance(result.get(key), Mapping)
        ):
            result[key] = _deep_merge(dict(result[key]), value)
        else:
            result[key] = deepcopy(value)
    return result


def _load_yaml(path: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if path in stack:
        chain = " -> ".join(str(item) for item in (*stack, path))
        raise ValueError(f"cyclic config inheritance: {chain}")
    if not path.is_file():
        raise FileNotFoundError(f"configuration does not exist: {path}")

    with path.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"configuration root must be a mapping: {path}")

    parents = loaded.pop("extends", [])
    if isinstance(parents, (str, Path)):
        parents = [parents]
    if not isinstance(parents, list):
        raise ValueError(f"extends must be a filename or list in {path}")

    merged: dict[str, Any] = {}
    for parent in parents:
        parent_path = (path.parent / str(parent)).resolve()
        merged = _deep_merge(merged, _load_yaml(parent_path, (*stack, path)))
    return _deep_merge(merged, loaded)


def load_config(config: ConfigInput) -> dict[str, Any]:
    """Load a mapping or recursively extended YAML configuration."""
    if isinstance(config, Mapping):
        result = deepcopy(dict(config))
    else:
        result = _load_yaml(Path(config), ())
    _validate_common_config(result)
    return result


def _vector(config: Mapping[str, Any], key: str, length: int) -> np.ndarray:
    value = config.get(key)
    if value is None:
        raise ValueError(f"required calibrated configuration is null: {key}")
    array = np.asarray(value, dtype=float)
    if array.shape != (length,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{key} must contain {length} finite values")
    return array


def _positive(config: Mapping[str, Any], key: str) -> float:
    value = config.get(key)
    if value is None or not np.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{key} must be a finite value greater than zero")
    return float(value)


def _unit_quaternion(config: Mapping[str, Any], key: str) -> np.ndarray:
    quaternion = _vector(config, key, 4)
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError(f"{key} must have non-zero norm")
    return quaternion / norm


def _mapping(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = config.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be a mapping")
    return value


def _validate_common_config(config: Mapping[str, Any]) -> None:
    simulation = config.get("simulation")
    surface = config.get("surface")
    robot = config.get("robot")
    if not isinstance(simulation, Mapping):
        raise ValueError("configuration requires a simulation mapping")
    if not isinstance(surface, Mapping):
        raise ValueError("configuration requires a surface mapping")
    if not isinstance(robot, Mapping):
        raise ValueError("configuration requires a robot mapping")
    _positive(simulation, "timestep")
    axes = _vector(surface, "axes_m", 3)
    if np.any(axes <= 0.0):
        raise ValueError("surface.axes_m values must be greater than zero")


def _configure_tool(robot_spec: mujoco.MjSpec, config: Mapping[str, Any]) -> None:
    if not bool(config.get("use_placeholder_geometry", False)):
        if config.get("mount") is None or config.get("geometry") is None:
            raise ValueError(
                "paper tool parameters are not calibrated; provide tool.mount "
                "and tool.geometry before loading this configuration"
            )

    mount = config.get("mount")
    geometry = config.get("geometry")
    contact = config.get("contact")
    if not isinstance(mount, Mapping) or not isinstance(geometry, Mapping):
        raise ValueError("tool.mount and tool.geometry must be mappings")
    if not isinstance(contact, Mapping):
        raise ValueError("tool.contact must be a mapping")

    mesh_scale = _vector(geometry, "mesh_scale", 3)
    if np.any(mesh_scale <= 0.0):
        raise ValueError("tool.geometry.mesh_scale values must be greater than zero")
    pen_config = _mapping(geometry, "pen")
    holder_config = _mapping(geometry, "holder")
    tcp_position = _vector(geometry, "tcp_position_m", 3)
    tip_radius = _positive(geometry, "pen_tip_radius_m")

    tool_body = robot_spec.body("rigid_pen")
    if tool_body is None:
        raise ValueError("soarm101_new.xml must define body 'rigid_pen'")
    tool_body.pos = _vector(mount, "position_m", 3)
    tool_body.quat = _unit_quaternion(mount, "quaternion_wxyz")

    pen_mesh = robot_spec.mesh("pen_mesh")
    holder_mesh = robot_spec.mesh("pen_holder_mesh")
    pen = robot_spec.geom("pen_visual")
    holder = robot_spec.geom("pen_holder_visual")
    tip = robot_spec.geom("pen_tip_geom")
    tip_site = robot_spec.site("pen_tip")
    if any(
        element is None
        for element in (pen_mesh, holder_mesh, pen, holder, tip, tip_site)
    ):
        raise ValueError("soarm101_new.xml is missing a canonical tool element")

    pen_mesh.scale = mesh_scale
    holder_mesh.scale = mesh_scale
    pen.pos = _vector(pen_config, "position_m", 3)
    pen.quat = _unit_quaternion(pen_config, "quaternion_wxyz")
    holder.pos = _vector(holder_config, "position_m", 3)
    holder.quat = _unit_quaternion(holder_config, "quaternion_wxyz")
    holder.density = _positive(holder_config, "density_kg_m3")

    tip.size = [tip_radius, 0.0, 0.0]
    tip.pos = tcp_position + np.array([0.0, 0.0, tip_radius])
    tip.friction = _vector(contact, "friction", 3)
    tip.solref = _vector(contact, "solref", 2)
    tip_site.size = [tip_radius * 0.35, 0.0, 0.0]
    tip_site.pos = tcp_position


def _configure_surface(
    scene_spec: mujoco.MjSpec,
    config: Mapping[str, Any],
) -> None:
    pose = config.get("pose")
    chart_pose = config.get("chart_pose")
    contact = config.get("contact")
    if not isinstance(pose, Mapping):
        raise ValueError(
            "surface.pose is not calibrated; provide a position and quaternion"
        )
    if not isinstance(chart_pose, Mapping):
        raise ValueError(
            "surface.chart_pose is not calibrated; provide a position and "
            "quaternion"
        )
    if not isinstance(contact, Mapping):
        raise ValueError("surface.contact must be a mapping")

    body = scene_spec.body("test_subject_body")
    geom = scene_spec.geom("test_subject")
    mesh = scene_spec.mesh("test_subject_mesh")
    if body is None or geom is None or mesh is None:
        raise ValueError(
            "drawing_scene.xml must define test_subject_body/test_subject"
        )

    # The scene XML has a source-space meshdir for direct inspection. Resolve
    # the package-owned STL explicitly so installed composition is portable.
    mesh.file = str(get_description_mesh_path("test_subject.STL"))
    body_position = _vector(pose, "position_m", 3)
    body_quaternion = _unit_quaternion(pose, "quaternion_wxyz")
    chart_position = _vector(chart_pose, "position_m", 3)
    chart_quaternion = _unit_quaternion(chart_pose, "quaternion_wxyz")
    body.pos = body_position
    body.quat = body_quaternion

    # Keep the collision primitive identical to the manifold embedding even
    # when the configured workpiece body pose is not the world-frame identity.
    body_rotation = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(body_rotation, body_quaternion)
    body_rotation = body_rotation.reshape(3, 3)
    geom.pos = body_rotation.T @ (chart_position - body_position)
    inverse_body_quaternion = body_quaternion.copy()
    inverse_body_quaternion[1:] *= -1.0
    relative_quaternion = np.empty(4, dtype=float)
    mujoco.mju_mulQuat(
        relative_quaternion,
        inverse_body_quaternion,
        chart_quaternion,
    )
    geom.quat = relative_quaternion
    geom.size = _vector(config, "axes_m", 3)
    geom.friction = _vector(contact, "friction", 3)
    geom.solref = _vector(contact, "solref", 2)


def _load_scene_spec() -> mujoco.MjSpec:
    """Load the standalone scene with installed package asset paths."""
    scene_path = get_drawing_scene_path()
    root = ElementTree.parse(scene_path).getroot()

    compiler = root.find("compiler")
    robot_model = root.find("./asset/model[@name='soarm101_new_model']")
    if compiler is None or robot_model is None:
        raise ValueError(
            "drawing_scene.xml must define its compiler and soarm101 model"
        )

    compiler.set("meshdir", str(get_description_meshes()))
    robot_model.set("file", str(get_robot_mjcf()))
    return mujoco.MjSpec.from_string(
        ElementTree.tostring(root, encoding="unicode")
    )


def _validate_compiled_surface(model: mujoco.MjModel) -> None:
    """Prevent visual STL geometry from silently re-entering physics."""
    collision_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "test_subject"
    )
    visual_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "test_subject_visual"
    )
    if collision_id < 0 or visual_id < 0:
        raise ValueError(
            "drawing scene requires test_subject analytical collision and "
            "test_subject_visual STL appearance geoms"
        )
    if model.geom_type[collision_id] != mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        raise ValueError("test_subject must be an analytical ellipsoid geom")
    if model.geom_contype[collision_id] == 0 or model.geom_conaffinity[collision_id] == 0:
        raise ValueError("test_subject analytical ellipsoid must enable collision")
    if model.geom_contype[visual_id] != 0 or model.geom_conaffinity[visual_id] != 0:
        raise ValueError(
            "test_subject_visual STL must remain visualization-only"
        )


def load_drawing_model(config: ConfigInput):
    """Compose the read-only robot with the new tool/surface and return model/data."""
    resolved = load_config(config)

    scene_spec = _load_scene_spec()

    scene_spec.option.timestep = float(resolved["simulation"]["timestep"])

    _configure_tool(scene_spec, resolved.get("tool", {}))

    robot_mount = scene_spec.body("robot_mount")
    mount = resolved["robot"].get("mount")
    if robot_mount is None or not isinstance(mount, Mapping):
        raise ValueError("drawing scene or robot.mount is invalid")
    robot_mount.pos = _vector(mount, "position_m", 3)
    robot_mount.quat = _unit_quaternion(mount, "quaternion_wxyz")

    _configure_surface(scene_spec, resolved["surface"])

    model = scene_spec.compile()
    _validate_compiled_surface(model)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data
