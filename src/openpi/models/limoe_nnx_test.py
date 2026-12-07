"""Regression coverage for the production MoDE Linen/NNX boundary."""

from flax import nnx
from flax.nnx import bridge
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import limoe
from openpi.models import mode_vla


def _block(cls, num_experts=8):
    return cls(mlp_dim=8, num_heads=2, out_dim=4, num_experts=num_experts)


def test_nnx_limoe_preserves_linen_parameters_outputs_and_gradients():
    inputs = jax.random.normal(jax.random.key(1), (1, 8, 8))
    original = _block(limoe.LIMoEBlock)
    compatible = _block(limoe.NNXCompatibleLIMoEBlock)
    key = jax.random.key(42)
    old_vars = original.init(key, inputs, deterministic=True)
    variables = compatible.init(key, inputs, deterministic=True)
    assert "params_axes" in old_vars
    assert "params_axes" not in variables
    for old, new in zip(jax.tree.leaves(old_vars["params"]), jax.tree.leaves(variables["params"]), strict=True):
        np.testing.assert_array_equal(old, new)

    wrapped = bridge.ToNNX(compatible, rngs=nnx.Rngs(42)).lazy_init(inputs, deterministic=True)
    # Install identical weights, so this checks the bridge rather than RNG naming.
    graph, state = nnx.split(wrapped)
    state.replace_by_pure_dict(variables["params"])
    wrapped = nnx.merge(graph, state)
    expected, _ = original.apply(old_vars, inputs, deterministic=True)
    np.testing.assert_allclose(wrapped(inputs, deterministic=True)[0], expected, atol=1e-6, rtol=1e-6)

    def loss(module):
        return jnp.mean(module(inputs, deterministic=True)[0] ** 2)

    actual_loss, grads = nnx.jit(nnx.value_and_grad(loss))(wrapped)
    expected_loss, expected_grads = jax.jit(
        jax.value_and_grad(
            lambda params: jnp.mean(original.apply({"params": params}, inputs, deterministic=True)[0] ** 2)
        )
    )(old_vars["params"])
    np.testing.assert_allclose(actual_loss, expected_loss, atol=2e-6, rtol=2e-6)
    for actual, reference in zip(jax.tree.leaves(grads.to_pure_dict()), jax.tree.leaves(expected_grads), strict=True):
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, reference, atol=2e-5, rtol=2e-5)


class _GuidanceMoE(nnx.Module):
    """Small parameters exercising the actual guidance vmap and gradient path."""

    _run_limoe = mode_vla.MoDEVLA._run_limoe  # noqa: SLF001

    def __init__(self, num_experts):
        rngs = nnx.Rngs(42)
        self.limoe_num_experts = num_experts
        self.action_horizon = 2
        self.suffix_to_limoe_proj = nnx.Linear(4, 8, rngs=rngs)
        self.limoe = bridge.ToNNX(_block(limoe.NNXCompatibleLIMoEBlock, num_experts))
        self.limoe.lazy_init(jnp.ones((1, 2 * num_experts, 8)), deterministic=True, rngs=rngs)

    def preprocess_tactile_tokens(self, tokens):
        return tokens


@pytest.mark.parametrize("num_experts", [4, 8])
def test_guidance_limoe_jit_gradient_update_and_parameter_roundtrip(num_experts):
    model = _GuidanceMoE(num_experts)
    prefix_force = jax.random.normal(jax.random.key(2), (2, 5, 8))
    suffix = jax.random.normal(jax.random.key(3), (2, 2, 4))
    tactile = jax.random.normal(jax.random.key(4), (2, 2, 8))

    def predict(module):
        return module._run_limoe(prefix_force, suffix, tactile, train=True, rng=jax.random.key(5))  # noqa: SLF001

    def loss(module):
        force, hands = predict(module)
        return jnp.mean(force**2) + jnp.mean(hands**2)

    @nnx.jit
    def step(module):
        value, grads = nnx.value_and_grad(loss)(module)
        params = nnx.state(module, nnx.Param)
        nnx.update(module, jax.tree.map(lambda p, g: p - 1e-3 * g, params, grads))
        return value, grads

    before = nnx.state(model, nnx.Param).to_pure_dict()
    value, grads = step(model)
    assert np.isfinite(value)
    assert all(np.isfinite(g).all() for g in jax.tree.leaves(grads))
    after = nnx.state(model, nnx.Param).to_pure_dict()
    assert any(not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(after), strict=True))
    force, hands = predict(model)
    assert force.shape == hands.shape == (2, 2, 4)
    graph, state = nnx.split(model)
    state.replace_by_pure_dict(jax.tree.map(np.asarray, after))
    restored = nnx.merge(graph, state)
    for a, b in zip(predict(restored), (force, hands), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-6)


def test_limoe_initialization_does_not_depend_on_sequence_length():
    module = _block(limoe.NNXCompatibleLIMoEBlock)
    key = jax.random.key(42)
    small = module.init(key, jnp.zeros((1, 8, 8)), deterministic=True)["params"]
    original = module.init(key, jnp.zeros((32, 200, 8)), deterministic=True)["params"]
    for actual, expected in zip(jax.tree.leaves(small), jax.tree.leaves(original), strict=True):
        np.testing.assert_array_equal(actual, expected)
