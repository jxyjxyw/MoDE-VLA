"""MoDE-VLA network, flow-matching objective and Euler action sampler.

paper_v1 implements section III-D. legacy_v1 preserves historical parameter
names and numerical behavior; checkpoints always record the architecture.
"""

import dataclasses

import einops
from flax import nnx
from flax.nnx import bridge as nnx_bridge
import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import override

from openpi.models import gemma as _gemma
from openpi.models import limoe as _limoe
from openpi.models import mode_block
from openpi.models import model as _model
from openpi.models import siglip as _siglip
from openpi.models.pi0 import make_attn_mask
from openpi.models.pi0 import posemb_sincos
from openpi.shared import array_typing as at


@dataclasses.dataclass(frozen=True)
class MoDEVLAConfig(_model.BaseModelConfig):
    architecture: str = "paper_v1"
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"
    siglip_variant: str = "So400m/14"
    action_dim: int = 128
    action_horizon: int = 50
    max_token_len: int = 48
    force_dim: int = 14
    tactile_dim: int = 60
    # Default layout: [arm7, hand22] x 2, motor5, then padding.
    hand_dof: int = 22
    motor_dof: int = 5
    num_arms: int = 2
    # Supply BOTH index lists to use an arbitrary robot/sensor layout.
    force_action_indices: tuple[int, ...] | None = None
    tactile_action_indices: tuple[int, ...] | None = None
    limoe_num_experts: int = 8
    limoe_num_top_k: int = 1
    hand_loss_weight: float = 1.0

    def __post_init__(self):
        if self.architecture not in {"paper_v1", "legacy_v1"}:
            raise ValueError("architecture must be paper_v1 or legacy_v1")
        if min(self.action_dim, self.action_horizon, self.max_token_len, self.force_dim, self.tactile_dim) <= 0:
            raise ValueError("Model dimensions and horizon must be positive")
        if not 1 <= self.limoe_num_top_k <= self.limoe_num_experts:
            raise ValueError("Require 1 <= limoe_num_top_k <= limoe_num_experts")
        if not np.isfinite(self.hand_loss_weight) or self.hand_loss_weight < 0:
            raise ValueError("hand_loss_weight must be finite and nonnegative")
        self.residual_indices()

    def residual_indices(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if (self.force_action_indices is None) != (self.tactile_action_indices is None):
            raise ValueError("Set both force_action_indices and tactile_action_indices")
        if self.force_action_indices is not None:
            force, tactile = tuple(self.force_action_indices), tuple(self.tactile_action_indices)
        else:
            if self.num_arms <= 0 or self.force_dim % self.num_arms or self.hand_dof <= 0 or self.motor_dof < 0:
                raise ValueError("Invalid default arm/hand layout; use explicit residual index lists for other robots")
            arm_dof = self.force_dim // self.num_arms
            block = arm_dof + self.hand_dof
            force = tuple(i * block + j for i in range(self.num_arms) for j in range(arm_dof))
            force += tuple(range(self.num_arms * block, self.num_arms * block + self.motor_dof))
            tactile = tuple(i * block + j for i in range(self.num_arms) for j in range(arm_dof, block))
        if not force or not tactile:
            raise ValueError("Both residual heads need at least one output dimension")
        indices = force + tactile
        if len(set(indices)) != len(indices) or any(
            type(i) is not int or not 0 <= i < self.action_dim for i in indices
        ):
            raise ValueError("Residual index lists must be disjoint, unique and within action_dim")
        return force, tactile

    @property
    def model_type(self) -> _model.ModelType:
        return _model.ModelType.PI0

    def create(self, rng: at.KeyArrayLike) -> "MoDEVLA":
        return MoDEVLA(self, rngs=nnx.Rngs(rng))

    def inputs_spec(self, *, batch_size: int = 1):
        image = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask = jax.ShapeDtypeStruct([batch_size], jnp.bool_)
        with at.disable_typechecking():
            observation = _model.Observation(
                images=dict.fromkeys(_model.IMAGE_KEYS, image),
                image_masks=dict.fromkeys(_model.IMAGE_KEYS, image_mask),
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                force=jax.ShapeDtypeStruct([batch_size, self.force_dim], jnp.float32),
                tactile=jax.ShapeDtypeStruct([batch_size, self.tactile_dim], jnp.float32),
                action_valid_mask=jax.ShapeDtypeStruct([batch_size, self.action_horizon], jnp.bool_),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.bool_),
            )
        return observation, jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)


def valid_loss_weights(mask, dtype=jnp.float32):
    """Make horizon-mean loss equal the mean over each sample's valid targets."""
    count = jnp.sum(mask, axis=-1, keepdims=True)
    return mask.astype(dtype) * (mask.shape[-1] / jnp.maximum(count, 1))


class MoDEVLA(_model.BaseModel):
    def __init__(self, config: MoDEVLAConfig, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.architecture = config.architecture
        self.image_keys = _model.IMAGE_KEYS
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant=config.siglip_variant,
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.state_proj = nnx.Linear(
            config.action_dim,
            paligemma_config.width if self.architecture == "paper_v1" else action_expert_config.width,
            rngs=rngs,
        )
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        force_indices, tactile_indices = config.residual_indices()
        self._force_indices = force_indices
        self._hand_indices = tactile_indices
        self._other_indices = tuple(i for i in range(config.action_dim) if i not in force_indices + tactile_indices)
        if self.architecture == "legacy_v1":
            self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
        self.force_in_proj = nnx.Linear(config.force_dim, paligemma_config.width, rngs=rngs)
        self.tactile_in_proj = nnx.Linear(config.tactile_dim, paligemma_config.width, rngs=rngs)
        if self.architecture == "paper_v1":
            self.suffix_to_mode_proj = nnx.Linear(action_expert_config.width, paligemma_config.width, rngs=rngs)
            self.force_out_proj = nnx.Linear(paligemma_config.width, len(force_indices), rngs=rngs)
            self.tactile_out_proj = nnx.Linear(paligemma_config.width, len(tactile_indices), rngs=rngs)
            if self._other_indices:
                self.other_out_proj = nnx.Linear(paligemma_config.width, len(self._other_indices), rngs=rngs)
        else:
            # Preserve historical RNG construction order and parameter shapes.
            self._initialize_legacy_projections(config, paligemma_config, action_expert_config, rngs)
        self._loss_weight_mask = None
        if config.hand_loss_weight != 1.0:
            weights = np.ones(config.action_dim, dtype=np.float32)
            weights[list(tactile_indices)] = config.hand_loss_weight
            self._loss_weight_mask = weights.tolist()
        self.limoe_num_experts = config.limoe_num_experts
        self.limoe_num_top_k = config.limoe_num_top_k
        if self.architecture == "paper_v1":
            self.mode_block = nnx_bridge.ToNNX(
                mode_block.MoDEBlock(
                    num_heads=paligemma_config.num_heads,
                    num_experts=config.limoe_num_experts,
                    num_top_k=config.limoe_num_top_k,
                    horizon=config.action_horizon,
                )
            )
            length = 3 * config.action_horizon + 1
            self.mode_block.lazy_init(
                jnp.zeros((1, length, paligemma_config.width)), jnp.ones((1, length), dtype=bool), rngs=rngs
            )
        else:
            self.limoe = nnx_bridge.ToNNX(
                _limoe.NNXCompatibleLIMoEBlock(
                    mlp_dim=paligemma_config.width,
                    num_experts=config.limoe_num_experts,
                    num_top_k=config.limoe_num_top_k,
                    num_heads=paligemma_config.num_heads,
                    out_dim=action_expert_config.width,
                )
            )
            self.limoe.lazy_init(
                jnp.zeros((1, 2 * config.limoe_num_experts, paligemma_config.width)), deterministic=True, rngs=rngs
            )

    def _initialize_legacy_projections(self, config, paligemma_config, action_expert_config, rngs):
        self.suffix_to_limoe_proj = nnx.Linear(action_expert_config.width, paligemma_config.width, rngs=rngs)
        self.force_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
        self.tactile_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
        for projection in (
            self.force_in_proj,
            self.tactile_in_proj,
            self.suffix_to_limoe_proj,
            self.force_out_proj,
            self.tactile_out_proj,
        ):
            projection.kernel.value = projection.kernel.value * 0.01
        force_mask, hand_mask = np.zeros(config.action_dim), np.zeros(config.action_dim)
        force_mask[list(self._force_indices)] = 1
        hand_mask[list(self._hand_indices)] = 1
        self._force_mask = force_mask.astype(np.float32).tolist()
        self._hand_mask = hand_mask.astype(np.float32).tolist()

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        # embed images
        for name in self.image_keys:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
        if self.architecture == "paper_v1":
            tokens.append(self.state_proj(obs.state)[:, None, :])
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=bool))
            ar_mask.append(False)
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b"]):
        if obs.force is None or obs.tactile is None:
            raise ValueError("MoDE-VLA training requires force and tactile observations")
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        action_tokens = self.action_in_proj(noisy_actions)
        time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
        tokens = self.action_time_mlp_out(
            nnx.swish(self.action_time_mlp_in(jnp.concatenate([action_tokens, time_tokens], axis=-1)))
        )
        if self.architecture == "legacy_v1":
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens = jnp.concatenate([state_token, tokens], axis=1)
        input_mask = jnp.ones(tokens.shape[:2], dtype=jnp.bool_)
        ar_mask = jnp.array(
            ([True] if self.architecture == "legacy_v1" else []) + [True] + [False] * (self.action_horizon - 1)
        )
        force_tokens = self.force_in_proj(obs.force)[:, None, :]
        tactile_tokens = self.tactile_in_proj(obs.tactile)[:, None, :]
        return tokens, input_mask, ar_mask, force_tokens, tactile_tokens

    def _compute_v_t(self, z_f, z_g, suffix_action_tokens):
        if self.architecture == "paper_v1":
            suffix = self.suffix_to_mode_proj(suffix_action_tokens)
            # Equation (5): each joint group shares its head for suffix and sensor features.
            velocity = jnp.zeros((*suffix.shape[:-1], self.action_dim), dtype=suffix.dtype)
            velocity = velocity.at[..., jnp.array(self._force_indices)].set(self.force_out_proj(suffix + z_f))
            velocity = velocity.at[..., jnp.array(self._hand_indices)].set(self.tactile_out_proj(suffix + z_g))
            if self._other_indices:
                velocity = velocity.at[..., jnp.array(self._other_indices)].set(self.other_out_proj(suffix))
            return velocity
        return (
            self.action_out_proj(suffix_action_tokens)
            + jnp.array(self._force_mask) * self.force_out_proj(z_f)
            + jnp.array(self._hand_mask) * self.tactile_out_proj(z_g)
        )

    @override
    def compute_loss(self, rng, observation, actions, *, train=False):
        preprocess_rng, noise_rng, time_rng, limoe_rng = jax.random.split(rng, 4)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, actions.shape[:-2]) * 0.999 + 0.001
        x_t = time[..., None, None] * noise + (1 - time[..., None, None]) * actions
        u_t = noise - actions
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, force_tokens, tactile_tokens = self.embed_suffix(
            observation, x_t, time
        )
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens],
            mask=make_attn_mask(input_mask, ar_mask),
            positions=jnp.cumsum(input_mask, axis=1) - 1,
        )
        action_features = suffix_out[:, -self.action_horizon :]
        z_f, z_g = self._sensor_features(
            prefix_out,
            prefix_mask,
            action_features,
            force_tokens,
            tactile_tokens,
            train=train,
            rng=limoe_rng,
        )
        v_t = self._compute_v_t(z_f, z_g, action_features)
        # Preserve the original objective, including model action padding dimensions.
        squared_error = jnp.square(v_t - u_t)
        if self._loss_weight_mask is not None:
            squared_error *= jnp.array(self._loss_weight_mask)
        loss = jnp.mean(squared_error, axis=-1)
        if observation.action_valid_mask is not None:
            loss *= valid_loss_weights(observation.action_valid_mask, actions.dtype)
        return loss

    @override
    def sample_actions(self, rng, observation, *, num_steps: int = 10, noise=None):
        """Return normalized actions; the policy adapter restores physical units.

        Uses the source MoDE sampler: request-local prefix KV, fresh action/MoDE
        features at each Euler step, and one observation throughout denoising.
        The public checkpoint factory validates num_steps before JIT compilation.
        """
        if not isinstance(num_steps, jax.core.Tracer) and (type(num_steps) is not int or num_steps <= 0):
            raise ValueError("num_steps must be a positive integer")
        observation = _model.preprocess_observation(None, observation, train=False)
        batch_size = observation.state.shape[0]
        shape = (batch_size, self.action_horizon, self.action_dim)
        if noise is None:
            noise = jax.random.normal(rng, shape)
        elif noise.shape != shape:
            raise ValueError(f"noise must have shape {shape}")
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        (prefix_out, _), kv_cache = self.PaliGemma.llm(
            [prefix_tokens, None],
            mask=make_attn_mask(prefix_mask, prefix_ar_mask),
            positions=jnp.cumsum(prefix_mask, axis=1) - 1,
        )
        dt = -1.0 / num_steps

        def step(index, x_t):
            time = jnp.broadcast_to(1.0 + index * dt, (batch_size,))
            suffix, suffix_mask, suffix_ar_mask, force, tactile = self.embed_suffix(observation, x_t, time)
            mask = jnp.concatenate(
                [
                    einops.repeat(prefix_mask, "b p -> b s p", s=suffix.shape[1]),
                    make_attn_mask(suffix_mask, suffix_ar_mask),
                ],
                axis=-1,
            )
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
            (_, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix],
                mask=mask,
                positions=positions,
                kv_cache=kv_cache,
            )
            features = suffix_out[:, -self.action_horizon :]
            z_f, z_g = self._sensor_features(
                prefix_out,
                prefix_mask,
                features,
                force,
                tactile,
                train=False,
            )
            return x_t + dt * self._compute_v_t(z_f, z_g, features)

        return jax.lax.fori_loop(0, num_steps, step, noise)

    def _sensor_features(self, prefix, prefix_mask, suffix, force, tactile, *, train=False, rng=None):
        if self.architecture == "legacy_v1":
            return self._run_limoe(
                jnp.concatenate([prefix, self.preprocess_force_tokens(force)], axis=1),
                suffix_action_tokens=suffix,
                tactile_tokens=tactile,
                train=train,
                rng=rng,
            )
        context = jnp.concatenate(
            [
                prefix,
                self.suffix_to_mode_proj(suffix),
                self.preprocess_force_tokens(force),
                self.preprocess_tactile_tokens(tactile),
            ],
            axis=1,
        )
        mask = jnp.concatenate([prefix_mask, jnp.ones((prefix.shape[0], 3 * self.action_horizon), dtype=bool)], axis=1)
        # Per-example dispatch keeps predictions independent of batch composition.
        sensors = jax.vmap(lambda x, m: self.mode_block(x[None], m[None])[0])(context, mask)
        return sensors[:, : self.action_horizon], sensors[:, self.action_horizon :]

    def _expand_sensor_tokens(self, tokens):
        repeated = einops.repeat(tokens, "b 1 d -> b t d", t=self.action_horizon)
        start = 1 if self.architecture == "paper_v1" else 0
        positions = jnp.arange(start, start + self.action_horizon, dtype=jnp.float32)
        pe = posemb_sincos(positions, repeated.shape[-1], min_period=1.0, max_period=100.0)
        return repeated + pe[None]

    def preprocess_force_tokens(self, force_tokens):
        return self._expand_sensor_tokens(force_tokens)

    def preprocess_tactile_tokens(self, tactile_tokens):
        return self._expand_sensor_tokens(tactile_tokens)

    def _run_limoe(self, limoe_input, suffix_action_tokens=None, tactile_tokens=None, *, train: bool = False, rng=None):
        if suffix_action_tokens is not None:
            # Project suffix action tokens (action_expert_width → paligemma_width)
            # and insert them before the force tokens (last action_horizon positions).
            # This lets force tokens attend to denoising-state-dependent features
            # through the Encoder1DBlock self-attention inside LIMoE.
            # Layout: [prefix | projected_suffix | tactile (optional) | force]
            # Force tokens remain last so that we can return them as step-wise corrections.
            projected_suffix = self.suffix_to_limoe_proj(suffix_action_tokens)
            parts = [
                limoe_input[:, : -self.action_horizon],  # prefix_out
                projected_suffix,  # denoising-state-dependent tokens
            ]
            if tactile_tokens is not None:
                parts.append(self.preprocess_tactile_tokens(tactile_tokens))  # tactile context tokens
            parts.append(limoe_input[:, -self.action_horizon :])  # force tokens (stay at end)
            limoe_input = jnp.concatenate(parts, axis=1)

        b, s, d = limoe_input.shape

        # Pad sequence to be divisible by num_experts (required by MoE routing).
        # Note: padding tokens participate in self-attention but the effect is
        # intentionally preserved for compatibility with the original model.
        pad_len = (self.limoe_num_experts - (s % self.limoe_num_experts)) % self.limoe_num_experts
        if pad_len > 0:
            padding = jnp.zeros((b, pad_len, d), dtype=limoe_input.dtype)
            limoe_input = jnp.concatenate([padding, limoe_input], axis=1)

        # Training-only multiplicative input jitter; internal dropout stays disabled.
        if train and rng is not None:
            jitter = jax.random.uniform(rng, limoe_input.shape, minval=1.0 - 0.01, maxval=1.0 + 0.01)
            limoe_input = limoe_input * jitter

        def per_sample(x):
            # x: [seq, d] → [1, seq, d]
            # deterministic=True keeps Dropout a no-op inside vmap, avoiding the
            # dropout-RNG-in-vmap problem. Routing randomness is handled via the
            # input jitter applied above.
            out, _ = self.limoe(x[None], deterministic=True)
            return out[0]  # [seq, out_dim]

        limoe_out = jax.vmap(per_sample)(limoe_input)  # [b, padded_seq, out_dim]

        # Output layout: [pad? | prefix | projected_suffix | tactile? | force]
        # Always return a (z_f, z_g) tuple.
        # z_f: force token outputs (last action_horizon positions) — used to correct arm dims.
        # z_g: tactile token outputs (second-to-last action_horizon positions, only when
        #       tactile_tokens were inserted) — used to correct hand dims.
        # z_g is None when no tactile tokens were present.
        if suffix_action_tokens is not None:
            z_f = limoe_out[:, -self.action_horizon :]
            z_g = limoe_out[:, -2 * self.action_horizon : -self.action_horizon] if tactile_tokens is not None else None
            return z_f, z_g
        if pad_len > 0:
            limoe_out = limoe_out[:, pad_len:]
        return limoe_out, None
