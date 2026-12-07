"""Native checkpoint, portable export and c-controlled 67-feature student regressions."""

import copy
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from openpi.policies.apple_rotation import AppleRotationSkill
from openpi.policies.imcopilot import IMCopilotController
from openpi.policies.mode_vla_policy import DecodeMoDERLActions

# This feature is optional in the default VLA environment; CI installs --extra apple-rl.
pytest.importorskip("rl_isaaclab")
from rl_isaaclab.algo.models.models import ActorCritic
from rl_isaaclab.algo.models.running_mean_std import RunningMeanStd
from rl_isaaclab.contracts import metadata_from_env
from rl_isaaclab.contracts import reference_metadata
from rl_isaaclab.contracts import validate_metadata
from rl_isaaclab.scripts.deploy import StudentController
from rl_isaaclab.student import export_student
from rl_isaaclab.student import load_export
from rl_isaaclab.student import load_student


@pytest.fixture
def student_run(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    config = {
        "algo": "ProprioAdapt",
        "network": {"mlp": {"units": [1024, 512, 256, 128]}, "priv_mlp": {"units": [256, 128, 8]}},
        "algorithm": {"normalize_input": True, "priv_info": True, "priv_info_dim": 15},
    }
    model = ActorCritic(
        {
            "actor_units": config["network"]["mlp"]["units"],
            "priv_mlp_units": config["network"]["priv_mlp"]["units"],
            "actions_num": 22,
            "input_shape": (201,),
            "hist_dim": 67,
            "priv_info": True,
            "proprio_adapt": True,
            "priv_info_dim": 15,
        }
    ).eval()
    obs_norm, history_norm = RunningMeanStd((201,)).eval(), RunningMeanStd((30, 67)).eval()
    for norm in (obs_norm, history_norm):
        norm.running_mean.copy_(torch.linspace(-0.3, 0.3, norm.running_mean.numel()).reshape(norm.running_mean.shape))
        norm.running_var.copy_(torch.linspace(0.2, 1.2, norm.running_var.numel()).reshape(norm.running_var.shape))
        norm.count.fill_(123)
    state = {
        "model": model.state_dict(),
        "running_mean_std": obs_norm.state_dict(),
        "sa_mean_std": history_norm.state_dict(),
    }
    checkpoint = tmp_path / "stage2_nn/last.pth"
    checkpoint.parent.mkdir()
    torch.save(state, checkpoint)
    (tmp_path / "agent.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "deployment.json").write_text(json.dumps(reference_metadata()))
    return checkpoint, config, state, model, obs_norm, history_norm


def feedback(step=0, *, raw=False):
    metadata = reference_metadata()
    q = ((np.array(metadata["joint_lower"]) + metadata["joint_upper"]) / 2)[metadata["sdk_order"]]
    result = {
        "hand_joint_position": (q + step * 0.001).astype(np.float32),
        "rotation_axis": np.array([(0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0)][step % 4], np.float32),
        "policy_fingertip_force": np.array([0, 0.3, 0.5, 0.8, 1.2], np.float32),
    }
    if raw:
        force = result.pop("policy_fingertip_force")
        result["fingertip_force"] = np.stack([force[::-1] * 1.5, np.zeros(5), np.zeros(5)], axis=-1)
    return result


def test_native_and_export_match_training_actor_with_both_normalizers(student_run, tmp_path):
    checkpoint, _, _, model, obs_norm, history_norm = student_run
    student, metadata = load_student(checkpoint)
    assert metadata["frame_dim"] == 67
    exported = export_student(checkpoint, tmp_path / "student.pt")
    portable, metadata = load_export(exported)
    assert len(metadata["checkpoint_sha256"]) == 64
    for batch in (1, 3):
        obs, history = torch.randn(batch, 201), torch.randn(batch, 30, 67)
        with torch.inference_mode():
            expected = model.act_inference({"obs": obs_norm(obs), "proprio_hist": history_norm(history)})
            torch.testing.assert_close(student(obs, history), expected, rtol=0, atol=0)
            torch.testing.assert_close(portable(obs, history), expected, rtol=1e-6, atol=1e-7)
    assert "isaaclab" not in sys.modules
    assert "sharpa" not in sys.modules


def test_c_handoffs_match_source_deploy_and_preserve_other_joints(student_run, tmp_path):
    checkpoint, config, *_ = student_run
    export_student(checkpoint, tmp_path / "student.pt")
    skill = AppleRotationSkill.from_export(tmp_path / "student.pt")
    with pytest.raises(ValueError, match="hand_indices"):
        IMCopilotController(skill)
    indices = list(range(36, 58))
    controller = IMCopilotController(skill, hand_indices=tuple(indices))
    reference = StudentController(checkpoint, config, "cpu")
    was_active = False
    controls = [0, 0.5, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0]
    for step, control in enumerate(controls):
        observation = feedback(step)
        joints = np.linspace(-0.1, 0.1, 63, dtype=np.float32)
        decoded = DecodeMoDERLActions()({"actions": np.array([np.append(joints, control)], np.float32)})["actions"][0]
        result = controller.step(decoded, observation)
        active = control > 0.5
        if active:
            with torch.inference_mode():
                if not was_active:
                    # Explicit VLA handoff semantics: measured pose, not standalone grasp lookahead.
                    reference.target = reference.joint_positions(observation["hand_joint_position"]).clone()
                    reference.observe(
                        observation["hand_joint_position"],
                        observation["policy_fingertip_force"],
                        observation["rotation_axis"],
                        reset=True,
                    )
                    np.testing.assert_allclose(
                        skill.history[0, :, 22:44].numpy(), np.broadcast_to(reference.target.numpy(), (30, 22))
                    )
                reference.observe(
                    observation["hand_joint_position"],
                    observation["policy_fingertip_force"],
                    observation["rotation_axis"],
                )
                expected = reference.next_command()
            np.testing.assert_allclose(result[indices], expected, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(skill.history.numpy(), reference.history.numpy(), rtol=1e-6, atol=1e-7)
            keep = [i for i in range(63) if i not in indices]
            np.testing.assert_array_equal(result[keep], joints[keep])
        else:
            np.testing.assert_array_equal(result, joints)
        was_active = active


def test_raw_forces_and_reactivation_reset(student_run):
    checkpoint, *_ = student_run
    skill = AppleRotationSkill.from_checkpoint(checkpoint)
    with pytest.raises(RuntimeError, match="Reset"):
        skill.act(feedback())
    skill.reset(feedback(raw=True))
    raw = skill.act(feedback(raw=True))
    skill.reset(feedback())
    processed = skill.act(feedback())
    np.testing.assert_allclose(raw, processed, rtol=0, atol=1e-7)
    skill.act(feedback(2))
    skill.reset(feedback(8))
    expected = np.asarray(feedback(8)["hand_joint_position"])[skill.policy_order]
    np.testing.assert_array_equal(skill.target.numpy(), expected)
    np.testing.assert_array_equal(skill.history[0, :, 22:44].numpy(), np.broadcast_to(expected, (30, 22)))
    np.testing.assert_array_equal(skill.history[0, :, 49:64].numpy(), np.zeros((30, 15)))


@pytest.mark.parametrize("bad", ["teacher", "legacy64", "negative_variance", "nonfinite"])
def test_invalid_checkpoints_are_rejected(student_run, bad):
    checkpoint, _, state, *_ = student_run
    state = copy.deepcopy(state)
    if bad == "teacher":
        del state["sa_mean_std"]
    elif bad == "legacy64":
        state["sa_mean_std"]["running_mean"] = torch.zeros(30, 64)
    elif bad == "negative_variance":
        state["running_mean_std"]["running_var"][0] = -1
    else:
        state["running_mean_std"]["running_mean"][0] = float("nan")
    torch.save(state, checkpoint)
    with pytest.raises((ValueError, RuntimeError), match=r"stage2|size mismatch|variance|Non-finite"):
        load_student(checkpoint)


def test_missing_metadata_never_silently_guesses_contract(student_run):
    checkpoint, *_ = student_run
    (checkpoint.parent.parent / "deployment.json").unlink()
    with pytest.raises(FileNotFoundError, match=r"deployment\.json"):
        load_student(checkpoint)
    _, metadata = load_student(checkpoint, use_reference_contract=True)
    assert metadata["provenance"] == "reference_deploy_constants"


@pytest.mark.parametrize("bad", ["axis", "force_shape", "force_negative", "both_force_formats", "joints"])
def test_feedback_validation(student_run, bad):
    skill = AppleRotationSkill.from_checkpoint(student_run[0])
    observation = feedback()
    if bad == "axis":
        observation["rotation_axis"] = [0, 0, 0]
    elif bad == "force_shape":
        observation["policy_fingertip_force"] = [1, 2]
    elif bad == "force_negative":
        observation["policy_fingertip_force"][0] = -1
    elif bad == "both_force_formats":
        observation["fingertip_force"] = np.zeros((5, 3))
    else:
        observation["hand_joint_position"][0] = float("nan")
    with pytest.raises(ValueError, match=r"rotation_axis|Expected|exactly one"):
        skill.reset(observation)


def test_training_metadata_uses_actual_limits_and_joint_order():
    metadata = reference_metadata()
    names = [f"joint_{i}" for i in range(22)]
    env = SimpleNamespace(
        cfg=SimpleNamespace(
            obs_his_dim=67,
            obs_his_len=3,
            prop_hist_len=30,
            action_space=22,
            actuated_joint_names=[names[i] for i in metadata["sdk_order"]],
            action_scale=1 / 24,
            rot_axis=[(0, 0, 1)],
            hand_init_pose=((0, 0, 0.5), (1, 0, 0, 0)),
        ),
        hand=SimpleNamespace(joint_names=names),
        actuated_dof_indices=list(range(22)),
        step_dt=0.05,
        hand_dof_lower_limits=torch.tensor([metadata["joint_lower"]] * 2),
        hand_dof_upper_limits=torch.tensor([metadata["joint_upper"]] * 2),
    )
    recorded = metadata_from_env(env)
    assert recorded["joint_lower"] == metadata["joint_lower"]
    assert recorded["sdk_order"] == metadata["sdk_order"]
    assert recorded["provenance"] == "training_environment"
    env.hand_dof_lower_limits[1, 0] -= 0.1
    with pytest.raises(ValueError, match="share deployment"):
        metadata_from_env(env)
    recorded["sdk_order"][0] = recorded["sdk_order"][1]
    with pytest.raises(ValueError, match="permutation"):
        validate_metadata(recorded)


def test_original_deploy_dry_run_without_sdk(student_run):
    result = subprocess.run(
        [sys.executable, "-m", "rl_isaaclab.scripts.deploy", "--checkpoint", str(student_run[0]), "--dry-run"],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert "Offline check passed" in result.stdout
