# MoDE-VLA Inference

[Overview and installation](../README.md) · [Training](mode_vla_training.md) · [RL deployment](mode_vla_rl_deployment.md)

## Load a Checkpoint

Use the complete checkpoint directory produced by training:

```python
from openpi.policies.mode_vla_policy import create_trained_policy

policy = create_trained_policy(
    "checkpoints/mode_vla/my-mode-run/59999", num_steps=10
)
```

The loader restores weights, the saved model configuration and normalization
statistics. Sampling uses 10 Euler steps by default, holding the observation
fixed throughout denoising. `num_steps` changes the number of sampling steps.

## Construct an Observation

Provide current sensor values under the feature names used for training. For the
default configuration:

```python
current_observation = {
    "observation.images.front": front_rgb,
    "observation.images.left_wrist": left_wrist_rgb,
    "observation.images.right_wrist": right_wrist_rgb,
    "observation.state": joint_positions,      # [63], physical joint order
    "observation.force": arm_torques,          # [14]
    "observation.tactile": fingertip_wrenches, # [60]
    "prompt": task_instruction,
}
prediction = policy.infer(current_observation)
joint_targets = prediction["actions"]
```

Images use the [training input format](mode_vla_training.md#dataset). State,
force and tactile values are unnormalized and use the training units and order.
Omit camera keys configured as null. Supply `prompt` unless a default prompt
was configured. Target actions, trigger labels and padding masks are not inputs.

For the default layout, `actions` has shape `[50,63]` and contains absolute joint
targets with model padding removed. A `mode_vla_rl` checkpoint returns `[50,64]`:
the final coordinate is `c`, clipped to `[0,1]`. It also returns `rl_control` with
the clipped values and `raw_rl_control` before clipping. Send only the physical
joint coordinates to the robot; use the [RL controller](mode_vla_rl_deployment.md#vla-to-rl-handoff)
to apply the trigger.

## Remote Inference

On the inference machine, from the repository root:

```bash
uv run --no-sync python -m scripts.serve_policy --port 8000 policy:mode-checkpoint \
  --policy.dir checkpoints/mode_vla/my-mode-run/59999
```

Substitute a `mode_vla_rl` checkpoint to serve joint actions and `c`. On the
robot machine, install the client from a copy of this repository:

```bash
python -m pip install -e /path/to/MoDE-VLA/packages/openpi-client
```

Use the same observation dictionary as for local inference:

```python
from openpi_client import websocket_client_policy

client = websocket_client_policy.WebsocketClientPolicy(
    host="inference-host", port=8000
)
prediction = client.infer(current_observation)
```

The server handles model inference and action decoding. The robot-side
application handles observations, action scheduling and RL handoff.

## Execute an Action Chunk

The chunk is anchored to the state supplied with the inference request. Track
that request's observation time, account for inference latency and choose the
action index using the dataset FPS used for training. Replan before the chunk
expires. Configure the action FPS in the robot application: checkpoint metadata
does not currently store it.

When using the apple RL skill, schedule skill updates at `skill.control_dt` and
select the time-aligned VLA action and `c` at each update. See
[feedback and timing](mode_vla_rl_deployment.md#feedback-and-timing) for the hand
input format and 20 Hz control period. Robot I/O and scheduling belong to the
application.
