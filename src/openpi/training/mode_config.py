"""Resolved MoDE configuration and checkpoint compatibility checks."""

import dataclasses
import json
from pathlib import Path
import subprocess

from openpi.models.mode_vla import MoDEVLAConfig
from openpi.models.mode_vla_with_trigger import MoDEVLAWithTriggerConfig
from openpi.training import config as configs
from openpi.training import weight_loaders

MANIFEST_NAME = "mode_vla_config.json"
TRAINING_FIELDS = (
    "exp_name",
    "checkpoint_base_dir",
    "assets_base_dir",
    "num_train_steps",
    "batch_size",
    "seed",
    "fsdp_devices",
    "num_workers",
    "save_interval",
    "keep_period",
    "log_interval",
    "wandb_enabled",
    "project_name",
    "resume",
    "overwrite",
    "ema_decay",
)


def load_config(path: str | Path):
    return config_from_dict(json.loads(Path(path).read_text()))


def config_from_dict(spec: dict):
    allowed = {"variant", "dataset", "model", "training", "pretrained_params", "optimizer", "lr_schedule"}
    variant = spec.get("variant", "mode_vla")
    if variant not in {"mode_vla", "mode_vla_rl"}:
        raise ValueError("variant must be mode_vla or mode_vla_rl")
    if unknown := set(spec) - allowed:
        raise ValueError(f"Unknown top-level configuration fields: {sorted(unknown)}")
    data_options = dict(spec["dataset"])
    if data_options.get("base_config") is not None:
        raise ValueError("MoDE JSON does not support custom base_config transforms")
    if assets := data_options.pop("assets", None):
        data_options["assets"] = configs.AssetsConfig(**assets)
    for key in ("image_keys", "episodes"):
        if data_options.get(key) is not None:
            data_options[key] = tuple(data_options[key])
    model_options = dict(spec.get("model", {}))
    for key in ("force_action_indices", "tactile_action_indices"):
        if model_options.get(key) is not None:
            model_options[key] = tuple(model_options[key])
    model_class = MoDEVLAWithTriggerConfig if variant == "mode_vla_rl" else MoDEVLAConfig
    base = configs.get_config(variant)
    model = model_class(**model_options)
    training = dict(spec.get("training", {}))
    if unknown := set(training) - set(TRAINING_FIELDS):
        raise ValueError(f"Unknown training fields: {sorted(unknown)}")
    cfg = dataclasses.replace(base, model=model, data=dataclasses.replace(base.data, **data_options), **training)
    cfg = dataclasses.replace(
        cfg,
        lr_schedule=dataclasses.replace(
            cfg.lr_schedule,
            decay_steps=cfg.num_train_steps,
            **{k: v for k, v in spec.get("lr_schedule", {}).items() if k != "decay_steps"},
        ),
        optimizer=dataclasses.replace(cfg.optimizer, **spec.get("optimizer", {})),
        weight_loader=(
            weight_loaders.NoOpWeightLoader()
            if spec.get("pretrained_params", "default") is None
            else weight_loaders.MoDEWeightLoader(
                spec.get("pretrained_params", "gs://openpi-assets/checkpoints/pi0_base/params")
            )
        ),
    )
    if "decay_steps" in spec.get("lr_schedule", {}) and spec["lr_schedule"]["decay_steps"] != cfg.num_train_steps:
        raise ValueError("lr_schedule.decay_steps must equal num_train_steps")
    if min(cfg.num_train_steps, cfg.batch_size, cfg.fsdp_devices, cfg.save_interval, cfg.log_interval) <= 0:
        raise ValueError("Training steps, batch size, device count and intervals must be positive")
    if cfg.num_workers < 0:
        raise ValueError("num_workers must be nonnegative")
    return cfg


def config_to_dict(config):
    """Serialize all public recipe fields, including values omitted in input JSON."""
    if not isinstance(config.model, MoDEVLAConfig) or not isinstance(config.data, configs.LeRobotMoDEDataConfig):
        raise TypeError("Expected a MoDE model and data configuration")
    if config.data.base_config is not None:
        raise ValueError("Cannot serialize custom base_config transforms")
    if not isinstance(config.weight_loader, (weight_loaders.MoDEWeightLoader, weight_loaders.NoOpWeightLoader)):
        raise TypeError("Unsupported MoDE initialization loader")
    spec = {
        "variant": "mode_vla_rl" if isinstance(config.model, MoDEVLAWithTriggerConfig) else "mode_vla",
        "model": dataclasses.asdict(config.model),
        "dataset": dataclasses.asdict(config.data),
        "training": {key: getattr(config, key) for key in TRAINING_FIELDS},
        "optimizer": dataclasses.asdict(config.optimizer),
        "lr_schedule": dataclasses.asdict(config.lr_schedule),
        "pretrained_params": getattr(config.weight_loader, "params_path", None),
    }
    # JSON canonicalization also makes tuple/list comparison unambiguous.
    return json.loads(json.dumps(spec))


def make_manifest(config):
    root = Path(__file__).resolve().parents[3]
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain", "--ignore-submodules=all"], cwd=root, text=True)
        )
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return {"schema_version": 2, "config": config_to_dict(config), "source": {"git_commit": revision, "dirty": dirty}}


def load_manifest(checkpoint_dir):
    path = Path(checkpoint_dir) / "assets" / MANIFEST_NAME
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; legacy inference requires the original explicit training config")
    manifest = json.loads(path.read_text())
    version = manifest.get("schema_version")
    if version not in {1, 2}:
        raise ValueError("Unsupported MoDE checkpoint configuration schema")
    if version == 1:
        # Version 1 predates the paper architecture. Never reinterpret its weights.
        model = manifest["config"]["model"]
        if model.get("architecture", "legacy_v1") != "legacy_v1":
            raise ValueError("Schema 1 checkpoints must use legacy_v1")
        model["architecture"] = "legacy_v1"
    elif "architecture" not in manifest["config"]["model"]:
        raise ValueError("Schema 2 checkpoints must record their architecture")
    return manifest


def checkpoint_config(checkpoint_dir):
    return config_from_dict(load_manifest(checkpoint_dir)["config"])


def validate_checkpoint_config(config, checkpoint_dir, *, for_resume=False):
    """Reject architectural/semantic drift before parameter restore or robot inference."""
    saved = load_manifest(checkpoint_dir)["config"]
    current = config_to_dict(config)
    sections = (
        ("variant", "model", "dataset", "optimizer", "lr_schedule", "training")
        if for_resume
        else ("variant", "model", "dataset")
    )
    for section in sections:
        a, b = saved[section], current[section]
        if section == "dataset":
            a, b = dict(a), dict(b)
            # Dataset/storage locations can move without changing observation/action semantics.
            skip = {"dataset_root"}
            for value in (a, b):
                value["assets"] = {"asset_id": value["assets"].get("asset_id")}
            if not for_resume:
                skip |= {"repo_id", "episodes", "rl_control_key", "rl_control_threshold"}
            a = {k: v for k, v in a.items() if k not in skip}
            b = {k: v for k, v in b.items() if k not in skip}
        if section == "training":
            keys = ("num_train_steps", "batch_size", "seed", "ema_decay")
            a, b = ({k: value[k] for k in keys} for value in (a, b))
        if a != b:
            raise ValueError(f"Checkpoint {section} differs from the requested config; use the saved recipe")
