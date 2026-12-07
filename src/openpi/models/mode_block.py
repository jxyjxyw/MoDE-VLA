"""Masked context attention followed by sparse routing of sensor tokens only."""

import flax.linen as nn
from flaxformer.architectures.moe import routing
from flaxformer.components import dense
import jax.numpy as jnp

from openpi.models.limoe import MoeLayer


class MoDEBlock(nn.Module):
    """Paper section III-D: [prefix, suffix, force, tactile] -> [force, tactile].

    All valid tokens provide attention context. Only the final 2H sensor tokens
    enter the expert dispatcher. Dispatcher padding is added after attention and
    remains zero, so it cannot contaminate context or compete for expert slots.
    """

    num_heads: int
    num_experts: int
    num_top_k: int
    horizon: int

    @nn.compact
    def __call__(self, tokens, token_mask):
        tokens = jnp.where(token_mask[..., None], tokens, 0)
        normalized = nn.LayerNorm(name="attention_norm")(tokens)
        attended = nn.MultiHeadDotProductAttention(num_heads=self.num_heads, dropout_rate=0.0, name="attention")(
            normalized, mask=nn.make_attention_mask(token_mask, token_mask), deterministic=True
        )
        sensors = (tokens + attended)[:, -2 * self.horizon :]
        padding = (-sensors.shape[1]) % self.num_experts
        routed = jnp.pad(sensors, ((0, 0), (0, padding), (0, 0)))
        router = routing.TokensChooseScatterRouter(
            router_weights=routing.RouterWeights(),
            jitter_noise=0.0,
            dtype=jnp.float32,
            ignore_padding_tokens=True,
            num_selected_experts=self.num_top_k,
            batch_prioritized_routing=True,
        )
        refined = MoeLayer(
            num_experts=self.num_experts,
            max_group_size=16,
            train_capacity_factor=1.0,
            eval_capacity_factor=1.0,
            expert=dense.MlpBlock(use_bias=True, dtype=jnp.float32),
            router=router,
            dropout_rate=0.0,
            name="experts",
        )(routed, enable_dropout=False)
        return sensors + refined[:, : 2 * self.horizon]

    def init_with_output(self, *args, **kwargs):
        output, variables = super().init_with_output(*args, **kwargs)
        # Legacy Flaxformer axis annotations are not NNX variables.
        return output, {key: value for key, value in variables.items() if key != "params_axes"}
