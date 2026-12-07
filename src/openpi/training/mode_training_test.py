"""Public dataset boundary, initialization and end-to-end training regressions."""

import dataclasses
import functools
import json
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import gemma
from openpi.models import mode_vla
from openpi.models import tokenizer
from openpi.models.mode_vla_rl import MoDEVLAWithRLConfig
from openpi.policies import policy_config
from openpi.policies.mode_vla_policy import create_trained_policy
from openpi.shared import normalize
from openpi.training import checkpoints
from openpi.training import config
from openpi.training import data_loader
from openpi.training import mode_config
from openpi.training import sharding
from openpi.training import weight_loaders
from openpi.training.mode_data import MoDEInputs
from scripts import compute_norm_stats
from scripts import serve_policy
from scripts import train
from scripts import train_mode_vla


def tiny_config():
    return mode_vla.MoDEVLAConfig(
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        siglip_variant="mu/16",
        dtype="float32",
        action_dim=8,
        action_horizon=3,
        max_token_len=4,
        force_dim=2,
        tactile_dim=3,
        force_action_indices=(0, 1),
        tactile_action_indices=(2, 3),
    )


def inputs():
    return {
        "q": np.array([1, 2, 3, 4], np.float32),
        "targets": np.array([[2, 3, 4, 5], [3, 4, 5, 6], [3, 4, 5, 6]], np.float32),
        "targets_is_pad": np.array([False, False, True]),
        "load": np.ones(2, np.float32),
        "touch": np.ones(3, np.float32),
        "rgb": np.ones((3, 8, 8), np.float32),
        "prompt": "move the object",
    }


def adapter(**kwargs):
    return MoDEInputs(
        action_dim=8,
        action_horizon=3,
        force_dim=2,
        tactile_dim=3,
        image_keys=("rgb", None, None),
        state_key="q",
        action_key="targets",
        force_key="load",
        tactile_key="touch",
        **kwargs,
    )


def test_generic_feature_mapping_and_request_state_delta():
    value = adapter()(inputs())
    np.testing.assert_array_equal(value["actions"], [[1] * 4, [2] * 4, [2] * 4])
    np.testing.assert_array_equal(value["action_valid_mask"], [True, True, False])
    assert value["image"]["base_0_rgb"].shape == (8, 8, 3)
    assert value["image"]["base_0_rgb"].dtype == np.uint8
    assert not value["image_mask"]["left_wrist_0_rgb"]
    np.testing.assert_array_equal(adapter(delta_actions=False)(inputs())["actions"], inputs()["targets"])
    np.testing.assert_array_equal(mode_vla.valid_loss_weights(jnp.array([[1, 1, 0]], bool)), [[1.5, 1.5, 0]])


@pytest.mark.parametrize(
    ("field", "value"),
    [("targets_is_pad", None), ("targets", np.zeros((2, 4))), ("touch", np.zeros(4)), ("rgb", np.full((3, 8, 8), 2.0))],
)
def test_invalid_training_samples_fail(field, value):
    sample = inputs()
    if value is None:
        del sample[field]
    else:
        sample[field] = value
    with pytest.raises(ValueError, match=r"must|Expected|LeRobot"):
        adapter()(sample)


def test_pi0_initialization_is_strict_and_preserves_new_parameters():
    reference = {
        "action_out_proj": {"bias": jax.ShapeDtypeStruct((128,), jnp.float32)},
        "state_proj": {"bias": jax.ShapeDtypeStruct((8,), jnp.float32)},
        "PaliGemma": {"kernel": jax.ShapeDtypeStruct((2, 2), jnp.float32)},
        "limoe": {"kernel": jax.ShapeDtypeStruct((2,), jnp.float32)},
    }
    loader = weight_loaders.MoDEWeightLoader("unused")
    loaded = {"PaliGemma": {"kernel": np.ones((2, 2), np.float32)}, "state_proj": {"bias": np.full(8, 9, np.float32)}}
    result = loader.merge(loaded, reference)
    np.testing.assert_array_equal(result["PaliGemma"]["kernel"], loaded["PaliGemma"]["kernel"])
    assert isinstance(result["limoe"]["kernel"], jax.ShapeDtypeStruct)
    assert isinstance(result["state_proj"]["bias"], jax.ShapeDtypeStruct)
    with pytest.raises(ValueError, match="missing pretrained parameter"):
        loader.merge({}, reference)
    with pytest.raises(ValueError, match="shape mismatch"):
        loader.merge({"PaliGemma": {"kernel": np.ones((1, 2))}}, reference)


def test_public_json_and_model_layout_validation(tmp_path):
    example = Path(__file__).resolve().parents[3] / "examples/mode_vla/train.json"
    cfg = train_mode_vla.load_config(example)
    assert cfg.model.action_horizon == 50
    assert cfg.model.action_dim == 128
    assert cfg.model.limoe_num_experts == 8
    assert cfg.num_train_steps == 60_000
    assert cfg.lr_schedule.decay_steps == cfg.num_train_steps
    spec = json.loads(example.read_text())
    spec["training"]["num_train_step"] = 2
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Unknown training"):
        train_mode_vla.load_config(path)
    with pytest.raises(ValueError, match="disjoint"):
        dataclasses.replace(tiny_config(), force_action_indices=(0, 1), tactile_action_indices=(1, 2))


class _TinyTokenizer:
    def __init__(self, max_len=4, **kwargs):
        self.max_len = max_len

    def tokenize(self, prompt, state=None):
        return np.ones(self.max_len, np.int32), np.ones(self.max_len, bool)


@pytest.fixture(params=[(False, "paper_v1"), (True, "paper_v1"), (False, "legacy_v1"), (True, "legacy_v1")])
def dataset_config(tmp_path, monkeypatch, request):
    import datasets  # noqa: PLC0415
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415

    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "hf-cache")

    # Only language tokenization is stubbed: tests do not download a tokenizer.
    monkeypatch.setattr(tokenizer, "PaligemmaTokenizer", _TinyTokenizer)
    root = tmp_path / "dataset"
    features = {
        key: {"dtype": "float32", "shape": (size,), "names": None}
        for key, size in [("q", 4), ("targets", 4), ("load", 2), ("touch", 3)]
    }
    features["rgb"] = {"dtype": "image", "shape": (16, 16, 3), "names": ["height", "width", "channel"]}
    with_rl, architecture = request.param
    if with_rl:
        features["control"] = {"dtype": "float32", "shape": (1,), "names": None}
    dataset = LeRobotDataset.create("test/mode", fps=10, root=root, features=features, use_videos=False)
    for episode in range(2):
        for frame in range(5):
            offset = episode * 1000 + frame
            dataset.add_frame(
                {
                    "q": np.full(4, offset, np.float32),
                    "targets": np.full(4, offset + 1, np.float32),
                    "load": np.full(2, offset, np.float32),
                    "touch": np.full(3, offset, np.float32),
                    "rgb": np.full((16, 16, 3), 25 + frame, np.uint8),
                    "task": "move the object",
                    **({"control": np.array([frame % 2], np.float32)} if with_rl else {}),
                }
            )
        dataset.save_episode()
    factory_class = config.LeRobotMoDERLDataConfig if with_rl else config.LeRobotMoDEDataConfig
    factory = factory_class(
        **({"rl_control_key": "control"} if with_rl else {}),
        repo_id="test/mode",
        dataset_root=str(root),
        episodes=(1,),
        assets=config.AssetsConfig(assets_dir=str(tmp_path / "assets"), asset_id="train"),
        image_keys=("rgb", None, None),
        state_key="q",
        action_key="targets",
        force_key="load",
        tactile_key="touch",
    )
    return dataclasses.replace(
        config.get_config("mode_vla_rl" if with_rl else "mode_vla"),
        model=(
            MoDEVLAWithRLConfig(
                **dataclasses.asdict(dataclasses.replace(tiny_config(), architecture=architecture)), rl_control_index=4
            )
            if with_rl
            else dataclasses.replace(tiny_config(), architecture=architecture)
        ),
        data=factory,
        batch_size=2,
        num_workers=0,
        num_train_steps=3,
        lr_schedule=dataclasses.replace(config.get_config("mode_vla").lr_schedule, warmup_steps=1, decay_steps=3),
        weight_loader=weight_loaders.NoOpWeightLoader(),
        checkpoint_base_dir=str(tmp_path / "checkpoints"),
        exp_name="smoke",
        save_interval=1,
        log_interval=1,
        wandb_enabled=False,
    )


def test_real_lerobot_subset_valid_targets_stats_and_observation(dataset_config):
    cfg = dataset_config
    compute_norm_stats.compute(cfg)
    stats = normalize.load(Path(cfg.data.assets.assets_dir) / "train")
    # Five frames (batch=2 has a partial final batch), only selected episode 1 (absolute ID != subset index).
    np.testing.assert_allclose(stats["state"].mean, np.full(4, 1002.0))
    np.testing.assert_allclose(stats["force"].mean, np.full(2, 1002.0))
    # Valid deltas: [1,2,3], [1,2,3], [1,2,3], [1,2], [1].
    expected = np.full(4, 22 / 12)
    if isinstance(cfg.model, MoDEVLAWithRLConfig):
        expected = np.append(expected, 5 / 12)
    np.testing.assert_allclose(stats["actions"].mean, expected)
    data = cfg.data.create(cfg.assets_dirs, cfg.model)
    raw = data_loader.create_torch_dataset(data, cfg.model.action_horizon, cfg.model)
    assert len(raw) == 5
    last = data.data_transforms.inputs[0](raw[4])
    np.testing.assert_array_equal(last["action_valid_mask"], [True, False, False])
    assert last["prompt"] == "move the object"
    observation, actions = next(iter(data_loader.create_data_loader(cfg, num_batches=1)))
    assert observation.force.shape == (2, 2)
    assert observation.tactile.shape == (2, 3)
    assert observation.action_valid_mask.shape == (2, 3)
    assert actions.shape == (2, 3, 8)
    assert np.isfinite(actions).all()


def test_real_network_update_checkpoint_optimizer_and_resume(dataset_config, monkeypatch):
    cfg = dataset_config
    compute_norm_stats.compute(cfg)
    # Reduce vocabulary only; exercise real Gemma, SigLIP, LIMoE and flow matching.
    embedder = gemma.Embedder
    monkeypatch.setattr(gemma, "Embedder", lambda *args, **kwargs: embedder(*args, **dict(kwargs, vocab_size=2048)))
    loader = data_loader.create_data_loader(cfg, num_batches=1)
    batch = next(iter(loader))
    mesh = sharding.make_mesh(1)
    state, _ = train.init_train_state(cfg, jax.random.key(0), mesh, resume=False)
    before = state.params.to_pure_dict()
    step = jax.jit(functools.partial(train.train_step, cfg))
    with sharding.set_mesh(mesh):
        state, info = step(jax.random.key(1), state, batch)
    assert int(state.step) == 1
    assert np.isfinite(info["loss"])
    assert float(info["grad_norm"]) > 0
    after = state.params.to_pure_dict()
    assert any(not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(after), strict=True))
    network = nnx.merge(state.model_def, state.params)
    masked = dataclasses.replace(batch[0], action_valid_mask=jnp.zeros_like(batch[0].action_valid_mask))
    loss = jax.jit(lambda obs: network.compute_loss(jax.random.key(2), obs, batch[1]))(masked)
    np.testing.assert_array_equal(loss, np.zeros((2, 3)))
    if isinstance(cfg.model, MoDEVLAWithRLConfig):
        index = cfg.model.rl_control_index
        head = "action_out_proj" if cfg.model.architecture == "legacy_v1" else "other_out_proj"
        if head == "other_out_proj":
            index = tuple(
                i for i in range(cfg.model.action_dim) if i not in sum(cfg.model.residual_indices(), ())
            ).index(index)
        assert before[head]["bias"][index] != after[head]["bias"][index]
    sample = jax.jit(lambda obs: network.sample_actions(jax.random.key(2), obs, num_steps=2))(batch[0])
    assert sample.shape == batch[1].shape
    assert np.isfinite(sample).all()

    manager, _ = checkpoints.initialize_checkpoint_dir(
        cfg.checkpoint_dir, keep_period=None, overwrite=False, resume=False
    )
    checkpoints.save_state(
        manager, state, loader, step=0, metadata={**mode_config.make_manifest(cfg), "update_count": 1}
    )
    manager.wait_until_finished()
    manager.close()
    manager, resuming = checkpoints.initialize_checkpoint_dir(
        cfg.checkpoint_dir, keep_period=None, overwrite=False, resume=True
    )
    assert resuming
    shape, _ = train.init_train_state(cfg, jax.random.key(0), mesh, resume=True)
    restored = checkpoints.restore_state(manager, shape, loader)
    assert int(restored.step) == 1
    for actual, expected in zip(jax.tree.leaves(restored.opt_state), jax.tree.leaves(state.opt_state), strict=True):
        np.testing.assert_array_equal(actual, expected)
    with sharding.set_mesh(mesh):
        continued, _ = step(jax.random.key(1), restored, batch)
        expected, _ = step(jax.random.key(1), state, batch)
    assert int(continued.step) == 2
    for actual, reference in zip(jax.tree.leaves(continued.params), jax.tree.leaves(expected.params), strict=True):
        np.testing.assert_array_equal(actual, reference)
    checkpoint = cfg.checkpoint_dir / "0"
    mode_config.validate_checkpoint_config(cfg, checkpoint, for_resume=True)
    assert mode_config.load_manifest(checkpoint)["update_count"] == 1
    policy = create_trained_policy(checkpoint, num_steps=2)
    dataset = data_loader.create_torch_dataset(loader.data_config(), cfg.model.action_horizon, cfg.model)
    raw = dict(dataset[0])
    for key in ("targets", "targets_is_pad", "control", "control_is_pad"):
        raw.pop(key, None)
    output = policy.infer(raw, noise=np.zeros((3, 8), np.float32))
    with_trigger = isinstance(cfg.model, MoDEVLAWithRLConfig)
    # Exercise both public routes on a real saved network without target labels.
    served = serve_policy.create_policy(
        serve_policy.Args(policy=serve_policy.ModeCheckpoint(str(checkpoint), num_steps=2))
    )
    generic = policy_config.create_trained_policy(cfg, checkpoint, sample_kwargs={"num_steps": 2})
    for loaded in (served, generic):
        actual = loaded.infer(raw, noise=np.zeros((3, 8), np.float32))
        np.testing.assert_array_equal(actual["actions"], output["actions"])
    assert output["actions"].shape == (3, 5 if with_trigger else 4)
    assert np.isfinite(output["actions"]).all()
    if with_trigger:
        assert np.all((output["rl_control"] >= 0) & (output["rl_control"] <= 1))
    with pytest.raises(ValueError, match="State dimension"):
        policy.infer({**raw, "q": np.ones(5, np.float32)})
    saved = normalize.load(cfg.checkpoint_dir / "0/assets/train")
    assert set(saved) == {"state", "actions", "force", "tactile"}
    manager.close()
