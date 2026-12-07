# Training MoDE-VLA

[Overview and installation](../README.md) · [Inference](mode_vla_inference.md) · [RL deployment](mode_vla_rl_deployment.md)

Run the following commands from the repository root after installation. MoDE-VLA
uses JAX/Flax for full fine-tuning of the π0 backbone and the force–tactile modules.

## Dataset

Prepare a LeRobot v2.1 dataset with synchronized images, state, joint targets,
arm torques, fingertip measurements and language instructions. Select the training
episode IDs before computing statistics. Data conversion and episode annotation
are performed outside this repository.

| Default feature | Per-frame value |
| --- | --- |
| `observation.images.front` | Front RGB image/video |
| `observation.images.left_wrist` | Left-wrist RGB image/video |
| `observation.images.right_wrist` | Right-wrist RGB image/video |
| `observation.state` | Physical joint positions `[D]` |
| `action` | Absolute joint targets `[D]`, same order and units as state |
| `observation.force` | Arm joint torques `[14]` |
| `observation.tactile` | Fingertip force/wrench measurements `[60]` |
| LeRobot task metadata | Instruction selected by `task_index` |
| `action.rl_control` | Optional scalar skill label: 0 = VLA, 1 = RL |

Images may be uint8 or floating-point RGB in `[0,1]`, in HWC or CHW format; they
are resized to 224×224. `image_keys` contains three slots (front/left/right). Use
null for an absent camera and retain at least one. Force and tactile readings
are required. Use `default_prompt` for a fixed instruction instead of task metadata.

The default 63-joint layout is `[arm7, hand22, arm7, hand22, motor5]`:

| Coordinates | Joint group |
| --- | --- |
| `0:7` | Left arm |
| `7:29` | Left hand |
| `29:36` | Right arm |
| `36:58` | Right hand |
| `58:63` | Torso/neck motors |

The force head decodes arms/motors, and the tactile head decodes hands. For a
different robot, configure sensor dimensions and provide both
`force_action_indices` and `tactile_action_indices`: disjoint, nonempty lists of
physical output coordinates. Model inputs/targets are padded to `action_dim`
(default 128); residual indices must address physical joints.

## Configuration

Choose [train.json](../examples/mode_vla/train.json) for joint actions or
[train_rl.json](../examples/mode_vla/train_rl.json) for joint actions plus the
IMCopilot trigger. Edit these fields:

| Field | Purpose |
| --- | --- |
| `dataset.repo_id` | LeRobot dataset identifier; required for local and hosted data |
| `dataset.dataset_root` | Local directory containing `meta/info.json`, or null for Hugging Face data |
| `dataset.episodes` | Training episode IDs; null selects all episodes |
| `dataset.assets.assets_dir` / `asset_id` | Directory and identifier for training statistics |
| `dataset.*_key` / `image_keys` | Dataset feature mapping |
| `model` | Sensor dimensions, joint layout and model settings |
| `pretrained_params` | π0 backbone parameter location; accepts a local parameter directory |
| `training.exp_name` | Run name used for checkpoint storage |
| `training.fsdp_devices` | Number of devices used by each FSDP group |

Targets span H=50 frames at offsets 0..H−1 using the dataset FPS. All observation
features come from the current request. LeRobot padding masks exclude targets
beyond episode ends from the objective and statistics.

With the default `delta_actions: true`, targets become
`action[t+k] - state[t]`, using one request-state anchor for the entire chunk.
Inference adds that anchor back. With false, targets remain absolute. The dataset
`action` field therefore always contains absolute joint targets. Record the
dataset FPS for use by the deployment scheduler.

For trigger training, provide time-aligned 0/1 labels under `rl_control_key`, with
the same horizon and padding mask as joint targets. Set `rl_control_index` to D
(63 by default). A configured `rl_control_threshold` can convert raw pedal values
to labels using `value > threshold`. The trigger is appended after the joint delta
transform and never enters the observation or has state subtracted from it.

## Normalization and Objective

Statistics use only the selected training episodes and valid future targets,
including the final incomplete batch. Mean/std normalization uses a standard
deviation floor of 0.1. The trigger has its own action-coordinate statistics.
Use a new `asset_id` and recompute statistics when changing the data, episode
selection, horizon or action semantics.

Flow matching samples times from Beta(1.5,1) with the π0 endpoint offset. Loss is
averaged over model action coordinates, including padding, and valid future
timesteps. The trigger is a flow-matching coordinate with hand-loss weight 1.0;
there is no separate trigger classification loss. Request-state deltas and the
normalization settings are implementation choices of the provided recipes.

## Train and Resume

Set `MODE_CONFIG` to the edited configuration. Use `train_rl.json` to learn `c`.

```bash
MODE_CONFIG=examples/mode_vla/train.json

uv run --no-sync python -m scripts.train_mode_vla \
  --config "$MODE_CONFIG" --compute-norm-stats

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run --no-sync python -m scripts.train_mode_vla \
  --config "$MODE_CONFIG"
```

The default `paper_v1` configuration uses 8 experts with top-1 routing, H50,
60,000 updates, global batch 32 and seed 42. AdamW uses gradient clipping and
cosine learning-rate decay; EMA and W&B are disabled by default. Initialization
loads π0 backbone weights and freshly initializes the added MoDE modules and
changed projections.

For one-host multi-GPU training, `fsdp_devices` must divide the visible device
count, and the global batch size must be divisible by that count.

To resume the same run:

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run --no-sync python -m scripts.train_mode_vla \
  --config "$MODE_CONFIG" --resume
```

Resume restores weights, optimizer state and checkpoint-local statistics, and
checks that the model, data and training recipe match. A changed recipe requires
a new experiment name. The shuffled data-iterator position is not checkpointed.

## Checkpoints

Runs write `checkpoint_base_dir/<variant>/<exp_name>/<step>/`:

| Item | Contents |
| --- | --- |
| `params` | Model weights |
| `train_state` | Optimizer state and completed update count |
| `assets/<asset_id>/norm_stats.json` | Effective normalization statistics |
| `assets/mode_vla_config.json` | Resolved model, feature mapping and training configuration |

Step directories use zero-based indexing: the default 60k run ends at `59999`
with a stored update count of 60000. Keep the complete checkpoint directory for
[inference](mode_vla_inference.md); the loader reads its configuration and
statistics without accessing the training dataset or original JSON file.
