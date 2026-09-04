"""Resolve configuration and model assets bundled with the Python package."""

from pathlib import Path


_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_ASSET_ROOT = _PACKAGE_ROOT / "assets"
_CONFIG_ROOT = _ASSET_ROOT / "config"
_MODEL_ROOT = _ASSET_ROOT / "models"
_ROBOT_ROOT = _ASSET_ROOT / "robot"
_ROBOT_MJCF = "soarm101_new.xml"


def _require_file(path: Path, purpose: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{purpose} does not exist: {path}")
    return path


def get_description_share() -> Path:
    """Return the package-owned robot asset directory.

    The historical function name is retained so downstream experiment code keeps
    the same public API after the robot assets became package-local.
    """
    if not _ROBOT_ROOT.is_dir():
        raise FileNotFoundError(f"bundled SO-ARM101 assets do not exist: {_ROBOT_ROOT}")
    return _ROBOT_ROOT


def get_robot_mjcf() -> Path:
    """Return the bundled five-joint flange-and-pen robot MJCF."""
    return _require_file(
        get_description_share() / "mjcf" / _ROBOT_MJCF,
        "five-joint SO-ARM101 MJCF",
    )


def get_description_meshes() -> Path:
    """Return the package-owned robot mesh directory."""
    path = get_description_share() / "meshes"
    if not path.is_dir():
        raise FileNotFoundError(f"SO-ARM101 mesh directory does not exist: {path}")
    return path


def get_description_mesh_path(filename: str) -> Path:
    """Resolve one bundled robot or workpiece mesh."""
    if not filename or Path(filename).name != filename:
        raise ValueError("description mesh filename must be a plain filename")
    return _require_file(
        get_description_meshes() / filename,
        "SO-ARM101 description mesh",
    )


def get_mujoco_share() -> Path:
    """Return the root of package-owned runtime assets."""
    return _ASSET_ROOT


def get_model_path(relative_path: str | Path) -> Path:
    """Resolve one bundled model below the model asset directory."""
    return _require_file(
        _MODEL_ROOT / Path(relative_path),
        "MuJoCo component model",
    )


def get_config_path(name: str = "dev.yaml") -> Path:
    """Resolve one bundled configuration by filename."""
    if not name or Path(name).name != name:
        raise ValueError("configuration name must be a plain filename")
    return _require_file(_CONFIG_ROOT / name, "MuJoCo configuration")


def get_drawing_scene_path() -> Path:
    """Return the bundled drawing-scene model path."""
    return get_model_path("scene/drawing_scene.xml")
