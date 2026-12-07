# RL Training and Deployment

[Overview and installation](../README.md) · [VLA training](mode_vla_training.md) · [VLA inference](mode_vla_inference.md)

The apple-rotation skill controls a 22-DoF **right** Sharpa Wave hand. PPO trains
a privileged teacher; ProprioAdapt freezes the teacher action network and learns
an 8-dimensional latent from observation history. The student runs from joint
and fingertip feedback plus a rotation axis. VLA and RL training are separate;
the learned IMCopilot signal `c` connects them during execution.

The RL implementation builds on Sharpa's official
[sharpa-rl-lab](https://github.com/sharpa-robotics/sharpa-rl-lab), adapted for apple
rotation and MoDE-VLA handoff. The bundled source is the `apple_rotation_rl`
adaptation recorded in [SOURCE.json](../third_party/apple_rotation_rl/SOURCE.json).

## Simulator Setup

Use a separate Linux environment with Python 3.11, Isaac Sim 5.0 and Isaac Lab 2.2.
Follow the [Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/v2.2.0/source/setup/installation/pip_installation.html).
From the repository root in that environment:

```bash
python -m pip install --no-build-isolation -e 'third_party/apple_rotation_rl[train]'
export SHARPA_HAND_USD=/path/to/SharpaWave/right_sharpa_wave.usda
```

Sharpa maintains robot descriptions (URDF, USD and MJCF/XML) and mesh assets in
the official [sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml)
repository. Credit that repository when using its models and retain its license
and attribution notices.

For the provided RL training recipe, obtain `right_sharpa_wave.usda` from
[Sharpa RL Lab's hand assets](https://github.com/sharpa-robotics/sharpa-rl-lab/tree/95ccda3d948801bb5da4cb7ffea766e03067a63b/assets/SharpaWave)
and retain its sibling geometry/physics layers. Keep the hand geometry and
dynamics consistent with the policy's training configuration. The apple assets,
grasp cache and standalone deployment trajectory are bundled separately. The
hand USD, SDK and trained student weights are supplied externally.

## Teacher and Student Training

Train the PPO teacher:

```bash
python -m rl_isaaclab.scripts.train \
  --algorithm PPO --headless --device cuda:0 --num_envs 16384 --seed 42 \
  agent.algorithm.experiment_name=apple/teacher
```

PPO starts at Z gravity −0.05 m/s² and increases its magnitude through a
stability-gated curriculum. Select a teacher evaluated at the intended deployment
gravity, then train the student:

```bash
python -m rl_isaaclab.scripts.train \
  --algorithm ProprioAdapt --headless --device cuda:0 --num_envs 16384 --seed 42 \
  --load_path /path/to/teacher/stage1_nn/last.pth --student-gravity-z -9.81 \
  agent.algorithm.experiment_name=apple/student
```

Set `--num_envs` to a positive multiple of 8 appropriate for GPU memory. The
default budgets are 300 million aggregate environment transitions for PPO and
1 billion for ProprioAdapt. `--max_agent_steps` overrides the selected stage's
budget; these counts are separate from VLA gradient updates.

Student training requires a finite negative `--student-gravity-z`. It sets fixed
downward gravity, disables the curriculum and takes precedence over
`env.sim.gravity`. Use −9.81 m/s² for normal downward gravity. The teacher's
weight file does not record final simulator gravity, and its `env.yaml` records
the initial configuration, so choose this value explicitly.

Runs are saved under `logs/<experiment_name>/<timestamp>/` with:

| Item | Contents |
| --- | --- |
| `agent.yaml` | Actor and training configuration |
| `env.yaml` | Simulator configuration, including student gravity |
| `deployment.json` | Articulation order, limits, axis frame and control interval |
| `stage1_nn` / `stage2_nn` | Teacher / student weights |

Keep the student's configuration and deployment metadata beside its `stage2_nn`
directory for export. PPO's `--resume` option initializes saved weights; it does
not restore full optimizer state.

## Export the Student

In the MoDE-VLA environment with the `apple-rl` extra installed, run:

```bash
uv run --no-sync python -m rl_isaaclab.scripts.export_student \
  --checkpoint /path/to/student/stage2_nn/last.pth \
  --output /path/to/apple_student.pt
```

The exporter reads `agent.yaml` and `deployment.json` from the run directory and
produces a portable TorchScript student containing weights, both observation
normalizers, joint ordering, limits and control period. Use `--agent-config` and
`--metadata` if the configuration files were moved. Choose a new output path;
the exporter refuses to overwrite an existing artifact.

A student observation frame has 67 features:
`[normalized_joints22, previous_target22, force5, zero_contact15, axis3]`.
The actor receives three flattened frames (201 features), and the adaptation
encoder receives 30 frames. Both inputs use checkpoint-specific normalizers.

## VLA-to-RL Handoff

Train a VLA with [train_rl.json](../examples/mode_vla/train_rl.json) and its
time-aligned skill labels, then attach the exported student:

```python
from openpi.policies.apple_rotation import AppleRotationSkill
from openpi.policies.imcopilot import IMCopilotController
from openpi.policies.mode_vla_policy import create_trained_policy

vla = create_trained_policy("checkpoints/mode_vla_rl/my-mode-rl-run/59999")
skill = AppleRotationSkill.from_export("/path/to/apple_student.pt", device="cpu")
controller = IMCopilotController(
    skill, rl_control_index=63, hand_indices=tuple(range(36, 58))
)
prediction = vla.infer(current_vla_observation)

# At each execution tick, use fresh feedback for the right hand.
feedback = {
    "hand_joint_position": right_hand_angles,  # [22], SDK order, radians
    "fingertip_force": right_hand_force_xyz,   # [5,3], SDK channel order
    "rotation_axis": target_axis,             # [3], unit vector in the training world frame
}
joint_targets = controller.step(prediction["actions"][executed_index], feedback)
```

The right hand occupies coordinates `36:58` in the default 63-joint layout.
Configure the mapping explicitly for the selected robot. The
[loading example](../examples/mode_vla/apple_copilot.py) binds these coordinates
and checks the VLA variant. When `c > 0.5`, the controller replaces only the
selected hand targets; the remaining joints follow the VLA. At `c ≤ 0.5`, all
physical targets follow the VLA. A rising edge resets previous targets and the
entire student history from current measurements.

### Feedback and Timing

Pass fresh feedback on every active skill tick:

| Field | Convention |
| --- | --- |
| `hand_joint_position` | 22 measured joint angles in SDK order, in radians |
| `fingertip_force` | Raw F6 force XYZ vectors `[5,3]`, little/ring/middle/index/thumb order |
| `rotation_axis` | Unit vector `[3]` in the training world frame |

The adapter converts raw fingertip vectors to magnitudes, reverses them into
thumb-to-pinky order, divides by 1.5 and zeros values below 0.2. If using
`WaveHardware.forces()`, pass its processed `[5]` result as
`policy_fingertip_force` instead of `fingertip_force`. Supply exactly one form.
Contact-position coordinates remain zero.

Each active tick integrates clipped student offsets with the recorded action
scale (1/24 in the provided recipe) and clips targets to the recorded limits.
Schedule these ticks at `skill.control_dt` (**0.05 s / 20 Hz** for this recipe).
Select `executed_index` from the VLA request time and training FPS, accounting
for inference latency; configure the FPS in the application as described in the
[inference guide](mode_vla_inference.md#execute-an-action-chunk).
Calling the skill at the VLA frame rate changes its dynamics if the rates differ.

The application owns observation acquisition, timing and robot transport.
`c` switches hand control; it does not specify the axis. Use a trained direction
(`+Z`, `−Z`, `+Y` or `−Y`) and the training coordinate frame. Handoff starts from
measured state without replaying the standalone grasp trajectory.

## Standalone Hand Deployment

For hand-only deployment, install the matching
[Sharpa Wave SDK](https://www.sharpa.com/pages/downloads), calibrate the right hand
with Sharpa Pilot and configure the device/tactile connection. Install this RL
package in the SDK Python environment, then use its native student checkpoint:

```bash
python -m pip install -e /path/to/MoDE-VLA/third_party/apple_rotation_rl
SDK_DIR=/path/to/SharpaWaveSDK
export PYTHONPATH="$SDK_DIR/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$SDK_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$SDK_DIR"
python -m rl_isaaclab.scripts.deploy \
  --checkpoint /path/to/student/stage2_nn/last.pth --tactile onboard
```

This launcher uses fixed joint/control constants from
[deploy.py](../third_party/apple_rotation_rl/rl_isaaclab/scripts/deploy.py), so
use the corresponding hand model and training recipe. It opens the hand,
replays the bundled grasp trajectory, then starts the student after contact.
It waits 50 ms per tick in addition to I/O and inference, and cycles
`+Z, −Z, +Y, −Y` every 300 ticks. `--tactile host` uses host callbacks;
`--serial` selects a device. Ctrl-C closes the SDK session.

The standalone launcher runs without VLA `c` and does not read deployment
metadata. Use the controller above for metadata-backed VLA-to-RL handoff.

## Relation to the Paper

The bundled RL implementation has the following differences from the paper's
IMCopilot experiment:

- It controls the right hand; the paper's peeling setup uses the left hand.
  A left-hand deployment requires a separately trained policy and matching model.
- Its reward adds object-position retention (`object_pos_reward_scale=0.003`)
  to the five reward terms described in the paper.
- PPO uses a stability-gated gravity curriculum; student training uses explicit
  fixed gravity. The paper describes sampling gravity across episodes.
- Rotation is axis-conditioned through the 67-feature observation above. The
  separate stable-grasp primitive and pedal/teleoperation acquisition system are
  outside this package.

## License and Attribution

Company-owned code and bundled assets are released under
[Apache-2.0](../third_party/apple_rotation_rl/LICENSE). The
[third-party NOTICE](../third_party/apple_rotation_rl/NOTICE) retains MIT/BSD
terms and copyright notices. [SOURCE.json](../third_party/apple_rotation_rl/SOURCE.json)
records source provenance. The external hand model, SDK, pretrained weights and
datasets retain their respective terms.
