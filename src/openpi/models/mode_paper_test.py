"""Paper structure, masking and both public inference entry points."""

import dataclasses
import json

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import gemma
from openpi.models import limoe
from openpi.models.mode_block import MoDEBlock
from openpi.policies import imcopilot
from openpi.policies import mode_vla_policy
from openpi.policies import policy_config
from openpi.training import mode_config
from openpi.training import weight_loaders
from openpi.training.mode_training_test import tiny_config
from scripts import serve_policy


@pytest.fixture
def network(monkeypatch):
    embedder = gemma.Embedder
    monkeypatch.setattr(gemma, "Embedder", lambda *a, **kw: embedder(*a, **dict(kw, vocab_size=2048)))
    config = tiny_config()
    return config, config.create(jax.random.key(42))


def test_only_sensor_tokens_are_dispatched_and_masked_context_is_irrelevant():
    block = MoDEBlock(num_heads=2, num_experts=8, num_top_k=1, horizon=3)
    tokens = jax.random.normal(jax.random.key(0), (1, 12, 8))
    mask = jnp.array([[True, False, True] + [True] * 9])
    variables = block.init(jax.random.key(1), tokens, mask)
    output, captured = block.apply(
        variables,
        tokens,
        mask,
        capture_intermediates=lambda module, _: isinstance(module, limoe.MoeLayer),
        mutable=["intermediates"],
    )
    # Six sensors plus two zero dispatcher slots; context never enters the MoE.
    assert captured["intermediates"]["experts"]["__call__"][0].shape == (1, 8, 8)
    changed = tokens.at[:, 1].set(1000)
    np.testing.assert_array_equal(block.apply(variables, changed, mask), output)
    assert output.shape == (1, 6, 8)


def test_paper_prefix_and_shared_residual_heads(network):
    config, model = network
    observation = config.fake_obs()
    prefix, _, _ = model.embed_prefix(observation)
    suffix, _, _, _, _ = model.embed_suffix(observation, config.fake_act(), jnp.ones(1))
    assert prefix.shape[1] == 3 * (224 // 16) ** 2 + config.max_token_len + 1
    assert suffix.shape[1] == config.action_horizon
    z = jax.random.normal(jax.random.key(3), (1, config.action_horizon, 64))
    force, tactile = z * 2, z * 3
    projected = model.suffix_to_mode_proj(z)
    actual = model._compute_v_t(force, tactile, z)  # noqa: SLF001
    np.testing.assert_allclose(actual[..., :2], model.force_out_proj(projected + force), rtol=1e-6)
    np.testing.assert_allclose(actual[..., 2:4], model.tactile_out_proj(projected + tactile), rtol=1e-6)
    np.testing.assert_allclose(actual[..., 4:], model.other_out_proj(projected), rtol=1e-6)


def test_pi0_initialization_rebuilds_paper_heads_but_requires_backbone(network):
    _, model = network
    parameters = nnx.state(model, nnx.Param).to_pure_dict()
    reference = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), parameters)
    # Simulate the shared pi0 modules only; paper projections do not exist in pi0.
    shared = {
        name: value
        for name, value in parameters.items()
        if name in {"PaliGemma", "action_time_mlp_in", "action_time_mlp_out"}
    }
    loader = weight_loaders.MoDEWeightLoader("unused")
    initialized = loader.merge(shared, reference)
    assert isinstance(initialized["force_out_proj"]["kernel"], jax.ShapeDtypeStruct)
    assert isinstance(initialized["state_proj"]["kernel"], jax.ShapeDtypeStruct)
    for actual, expected in zip(
        jax.tree.leaves(initialized["PaliGemma"]), jax.tree.leaves(parameters["PaliGemma"]), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="missing pretrained parameter"):
        loader.merge({}, reference)


def test_masked_prompt_and_camera_do_not_affect_actions_or_loss(network):
    config, model = network
    obs = config.fake_obs()
    obs = dataclasses.replace(
        obs,
        image_masks={key: jnp.array([index == 0]) for index, key in enumerate(obs.images)},
        tokenized_prompt=jnp.array([[1, 2, 0, 0]]),
        tokenized_prompt_mask=jnp.array([[True, True, False, False]]),
    )
    images = dict(obs.images)
    key = list(images)[1]
    images[key] = jax.random.uniform(jax.random.key(9), images[key].shape, minval=-1, maxval=1)
    changed = dataclasses.replace(obs, images=images, tokenized_prompt=jnp.array([[1, 2, 31, 42]]))
    sample = nnx.jit(lambda model, x: model.sample_actions(jax.random.key(5), x, num_steps=2))
    loss = nnx.jit(lambda model, x: model.compute_loss(jax.random.key(6), x, config.fake_act()))
    np.testing.assert_allclose(sample(model, obs), sample(model, changed), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(loss(model, obs), loss(model, changed), atol=1e-6, rtol=1e-6)


def test_old_manifest_selects_legacy_and_new_manifest_requires_architecture(tmp_path):
    cfg = mode_config.config_from_dict({"dataset": {"repo_id": "test/data"}, "training": {"exp_name": "contract-test"}})
    manifest = mode_config.make_manifest(cfg)
    manifest["schema_version"] = 1
    del manifest["config"]["model"]["architecture"]
    path = tmp_path / "assets" / mode_config.MANIFEST_NAME
    path.parent.mkdir()
    path.write_text(json.dumps(manifest))
    assert mode_config.checkpoint_config(tmp_path).model.architecture == "legacy_v1"
    with pytest.raises(ValueError, match="model differs"):
        mode_config.validate_checkpoint_config(cfg, tmp_path)
    manifest["schema_version"] = 2
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="record their architecture"):
        mode_config.checkpoint_config(tmp_path)


def test_public_server_and_generic_loader_use_checkpoint_contract(monkeypatch, tmp_path):
    cfg = mode_config.config_from_dict({"dataset": {"repo_id": "test/data"}, "training": {"exp_name": "contract-test"}})
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / mode_config.MANIFEST_NAME).write_text(json.dumps(mode_config.make_manifest(cfg)))
    calls = []
    sentinel = object()

    def load(path, **kwargs):
        calls.append((path, kwargs))
        return sentinel

    monkeypatch.setattr(mode_vla_policy, "create_trained_policy", load)
    assert serve_policy.create_policy(serve_policy.Args(policy=serve_policy.ModeCheckpoint(str(tmp_path)))) is sentinel
    assert (
        serve_policy.create_policy(serve_policy.Args(policy=serve_policy.Checkpoint("mode_vla", str(tmp_path))))
        is sentinel
    )
    assert calls[-1][1]["train_config"].data.repo_id == "test/data"
    assert policy_config.create_trained_policy(cfg, tmp_path) is sentinel
    with pytest.raises(ValueError, match="variant differs"):
        serve_policy.create_policy(serve_policy.Args(policy=serve_policy.Checkpoint("mode_vla_rl", str(tmp_path))))
    with pytest.raises(ValueError, match="checkpoint transforms"):
        policy_config.create_trained_policy(cfg, tmp_path, norm_stats={})


def test_ambiguous_apple_alias_is_deprecated():
    with pytest.warns(DeprecationWarning, match="64-feature"):
        assert imcopilot.AppleRotationSkill is imcopilot.LegacyAppleRotationSkill
