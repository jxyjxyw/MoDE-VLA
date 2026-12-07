"""MoDE-VLA with the learned IMCopilot trigger from paper section III-C.

The trigger is an action coordinate learned by flow matching. The RL actor is
trained separately and is invoked by the executor, never by the VLA denoiser.
"""

import dataclasses

from flax import nnx

from openpi.models.mode_vla import MoDEVLA
from openpi.models.mode_vla import MoDEVLAConfig


@dataclasses.dataclass(frozen=True)
class MoDEVLAWithTriggerConfig(MoDEVLAConfig):
    # Physical joints precede c; c receives only the backbone output.
    rl_control_index: int = 63
    hand_loss_weight: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if type(self.rl_control_index) is not int or not 0 < self.rl_control_index < self.action_dim:
            raise ValueError("rl_control_index must leave room for physical joints and the trigger")
        if any(i >= self.rl_control_index for indices in self.residual_indices() for i in indices):
            raise ValueError("Residual indices must address physical joints before rl_control_index")

    def create(self, rng):
        return MoDEVLAWithTrigger(self, rngs=nnx.Rngs(rng))


class MoDEVLAWithTrigger(MoDEVLA):
    """MoDE actions with one FM-trained skill trigger, without an embedded RL actor."""
