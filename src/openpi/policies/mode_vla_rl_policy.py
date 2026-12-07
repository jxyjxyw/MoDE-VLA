"""Compatibility imports for the original trigger-only policy API."""

from openpi.policies.imcopilot import HandSkill
from openpi.policies.imcopilot import IMCopilotController
from openpi.policies.mode_vla_policy import DecodeMoDERLActions
from openpi.policies.mode_vla_policy import create_trained_policy as _create_trained_policy

__all__ = ["DecodeMoDERLActions", "HandSkill", "IMCopilotController", "create_trained_policy"]


def create_trained_policy(train_config, checkpoint_dir, *, num_steps=10):
    return _create_trained_policy(checkpoint_dir, train_config=train_config, num_steps=num_steps)
