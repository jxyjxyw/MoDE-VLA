"""Compatibility imports; the model learns a trigger, not an RL objective."""

from openpi.models.mode_vla_with_trigger import MoDEVLAWithTrigger as MoDEVLAWithRL
from openpi.models.mode_vla_with_trigger import MoDEVLAWithTriggerConfig as MoDEVLAWithRLConfig

__all__ = ["MoDEVLAWithRL", "MoDEVLAWithRLConfig"]
