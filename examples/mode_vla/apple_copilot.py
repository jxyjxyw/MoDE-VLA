"""Load VLA + apple student for a caller-owned robot loop; this module sends no commands."""

from openpi.policies.apple_rotation import AppleRotationSkill
from openpi.policies.imcopilot import IMCopilotController
from openpi.policies.mode_vla_policy import create_trained_policy


def load_copilot(vla_checkpoint, student_export, *, device="cpu", num_steps=10):
    vla = create_trained_policy(vla_checkpoint, num_steps=num_steps)
    if vla.metadata["variant"] != "mode_vla_rl" or vla.metadata["rl_control_index"] != 63:
        raise ValueError("This example requires the 63-joint VLA + c layout")
    skill = AppleRotationSkill.from_export(student_export, device=device)
    # [arm7, hand22, arm7, hand22, motor5]: newest apple policy is RIGHT-handed.
    controller = IMCopilotController(skill, rl_control_index=63, hand_indices=tuple(range(36, 58)))
    return vla, controller


# vla, controller = load_copilot(vla_checkpoint, student_export)
# prediction = vla.infer(current_vla_observation)
# Each execution tick uses a fresh right-hand observation and an explicit axis:
# joint_targets = controller.step(prediction["actions"][executed_index], hand_feedback)
# Application owns the arm/hand transport and the trained 20 Hz skill schedule.
