"""Protect checkpoint architecture/action semantics across new defaults and refactors."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from openpi.policies.mode_vla_policy import DecodeMoDEActions
from openpi.training import mode_config


@pytest.fixture(params=["train.json", "train_rl.json"])
def recipe(request):
    return mode_config.load_config(Path(__file__).resolve().parents[3] / "examples/mode_vla" / request.param)


def save_manifest(path, cfg):
    (path / "assets").mkdir(exist_ok=True)
    (path / "assets" / mode_config.MANIFEST_NAME).write_text(json.dumps(mode_config.make_manifest(cfg)))


def test_resolved_roundtrip_and_explicit_legacy_architecture(recipe, tmp_path):
    legacy = dataclasses.replace(
        recipe,
        model=dataclasses.replace(recipe.model, architecture="legacy_v1", limoe_num_experts=4),
        num_train_steps=100_000,
        lr_schedule=dataclasses.replace(recipe.lr_schedule, decay_steps=100_000),
    )
    save_manifest(tmp_path, legacy)
    restored = mode_config.checkpoint_config(tmp_path)
    assert mode_config.config_to_dict(restored) == mode_config.config_to_dict(legacy)
    assert restored.model.limoe_num_experts == 4
    assert restored.num_train_steps == 100_000
    with pytest.raises(ValueError, match="model differs"):
        mode_config.validate_checkpoint_config(recipe, tmp_path)


@pytest.mark.parametrize("change", ["delta", "episodes", "horizon", "budget", "optimizer"])
def test_resume_rejects_semantic_drift(recipe, tmp_path, change):
    save_manifest(tmp_path, recipe)
    if change == "delta":
        changed = dataclasses.replace(
            recipe, data=dataclasses.replace(recipe.data, delta_actions=not recipe.data.delta_actions)
        )
    elif change == "episodes":
        changed = dataclasses.replace(recipe, data=dataclasses.replace(recipe.data, episodes=(1,)))
    elif change == "horizon":
        changed = dataclasses.replace(recipe, model=dataclasses.replace(recipe.model, action_horizon=16))
    elif change == "budget":
        changed = dataclasses.replace(recipe, num_train_steps=100_000)
    else:
        changed = dataclasses.replace(recipe, optimizer=dataclasses.replace(recipe.optimizer, b1=0.8))
    with pytest.raises(ValueError, match="differs"):
        mode_config.validate_checkpoint_config(changed, tmp_path, for_resume=True)


def test_resume_can_relocate_storage_but_keeps_recipe(recipe, tmp_path):
    save_manifest(tmp_path, recipe)
    moved = dataclasses.replace(
        recipe,
        resume=True,
        num_workers=0,
        checkpoint_base_dir="/new/checkpoints",
        data=dataclasses.replace(recipe.data, dataset_root="/new/dataset"),
    )
    mode_config.validate_checkpoint_config(moved, tmp_path, for_resume=True)


def test_missing_manifest_never_guesses_architecture(tmp_path):
    with pytest.raises(FileNotFoundError, match="original explicit"):
        mode_config.checkpoint_config(tmp_path)


def test_delta_decode_uses_single_request_anchor_and_drops_padding():
    raw = {"state": np.array([10, 20, 0]), "actions": np.array([[1, 2, 9], [3, 4, 9]])}
    np.testing.assert_array_equal(DecodeMoDEActions(2)(raw)["actions"], [[11, 22], [13, 24]])
    np.testing.assert_array_equal(DecodeMoDEActions(2, delta_actions=False)(raw)["actions"], [[1, 2], [3, 4]])


@pytest.mark.parametrize(("variant", "delta"), [("mode_vla", True), ("mode_vla_rl", True)])
def test_minimal_json_keeps_registered_variant_defaults(variant, delta):
    cfg = mode_config.config_from_dict({"variant": variant, "dataset": {"repo_id": "test/data"}})
    assert cfg.data.delta_actions is delta
    assert cfg.model.limoe_num_experts == 8
    assert cfg.lr_schedule.decay_steps == cfg.num_train_steps == 60_000
