# MoDE-VLA

**Towards Human-Like Manipulation through RL-Augmented Teleoperation and Mixture-of-Dexterous-Experts VLA**

[Project Page](https://jxyjxyw.github.io/project/MoDE-VLA/) · [Paper](https://arxiv.org/abs/2603.08122) · [Training](docs/mode_vla_training.md) · [Inference](docs/mode_vla_inference.md) · [RL Deployment](docs/mode_vla_rl_deployment.md)

MoDE-VLA integrates arm force and fingertip tactile feedback into a pretrained
vision-language-action model for dexterous manipulation. This repository provides
the JAX/Flax model, training and inference pipelines, and an RL hand-skill runtime
invoked through a learned control signal.

## Method

MoDE-VLA extends π0 with a force–tactile fusion pathway:

1. **Visual-language context.** SigLIP and PaliGemma encode camera images, the
   instruction and a projected robot-state token. The action expert processes
   noisy action tokens with flow-matching timestep embeddings.
2. **Mixture of dexterous experts.** Force and tactile snapshots are separately
   projected into tokens spanning the action horizon, with positional encodings
   from 1 to H. Context attention combines these tokens with backbone features;
   only the sensor tokens enter the sparse expert dispatcher.
3. **Residual action refinement.** Modality-specific heads project the sum of
   action features and refined sensor features. Force features refine arm/motor
   outputs; tactile features refine hand outputs.
4. **RL skill execution.** The optional IMCopilot trigger `c` is learned alongside
   joint actions. When `c > 0.5`, an independently trained RL skill controls the
   selected hand while the VLA controls the remaining joints.

| Default recipe | Value |
| --- | --- |
| Backbone | π0 with SigLIP / PaliGemma / Gemma action expert |
| Experts / routing | 8 / top-1 |
| Action horizon | 50 steps |
| Inference | 10 Euler steps |
| Training | 60,000 updates, batch size 32 |
| Optimizer | AdamW with cosine learning-rate decay |

The action features are projected to the fusion width before residual addition.
Context attention uses pre-normalization and a residual connection; expert routing
uses per-example capacity factor 1. Coordinates outside the force/tactile groups,
including `c` and model padding, use a suffix-only head. In the provided robot
layout, force features also refine five torso/neck motor coordinates. These
implementation choices supplement the paper's arm/hand formulation.

## Installation

Use Linux, Python 3.11, `uv`, and a CUDA 12 GPU environment for VLA training.
From the repository root:

```bash
git submodule update --init third_party/flaxformer
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --python 3.11
```

To include the apple RL student runtime and exporter:

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked --python 3.11 --extra apple-rl
```

Commands in the guides use `uv run --no-sync` with this installed environment.
RL simulation training uses a separate Isaac Lab environment.

## Training and Deployment

| Stage | Guide |
| --- | --- |
| Prepare synchronized LeRobot v2.1 data, configure the robot layout, compute statistics and train | [MoDE-VLA training](docs/mode_vla_training.md) |
| Load a checkpoint, construct observations and serve predictions over WebSocket | [MoDE-VLA inference](docs/mode_vla_inference.md) |
| Train the apple-rotation teacher/student, export the student and execute VLA-to-RL handoff | [RL training and deployment](docs/mode_vla_rl_deployment.md) |

Start with [train.json](examples/mode_vla/train.json) for joint-action learning or
[train_rl.json](examples/mode_vla/train_rl.json) to also learn the IMCopilot trigger.
The default robot has 63 physical joints, 14 arm-torque readings and 60 fingertip
measurements. VLA training uses request-state-relative joint deltas; inference
returns absolute joint targets.

The bundled RL skill controls a 22-DoF **right** Sharpa Wave hand. PPO teacher and
ProprioAdapt student training are separate from VLA training. The learned `c`
signal connects them during execution. The application supplies current sensor
feedback, scheduling and robot communication. Datasets, trained checkpoints, the
hand model and the robot SDK are supplied separately.

## Citation

If you use this work, please cite our IROS 2026 paper:

```bibtex
@inproceedings{modevla,
  title = {Towards Human-Like Manipulation through RL-Augmented Teleoperation and Mixture-of-Dexterous-Experts VLA},
  author = {Tang, Tutian and Ji, Xingyu and Xing, Wanli and Hao, Ce and Xu, Wenqiang and Shao, Lin and Lu, Cewu and Yu, Qiaojun and Pang, Jiangmiao and Zhang, Kaifeng},
  booktitle = {{IEEE/RSJ} International Conference on Intelligent Robots and Systems},
  year = {2026},
  organization = {IEEE},
}
```

## Acknowledgements and License

Built on [openpi](https://github.com/Physical-Intelligence/openpi), with expert
routing from [Flaxformer](https://github.com/google/flaxformer). The apple-rotation
RL implementation builds on Sharpa's official
[sharpa-rl-lab](https://github.com/sharpa-robotics/sharpa-rl-lab), adapted for apple
rotation and MoDE-VLA handoff. Sharpa's official
[sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml)
provides the robot descriptions (URDF, USD and MJCF/XML) and mesh assets; see the
[RL setup guide](docs/mode_vla_rl_deployment.md#simulator-setup) for the hand USD
used by this training recipe.

Source code is released under [Apache-2.0](LICENSE). See [NOTICE](NOTICE),
[Gemma license terms](LICENSE_GEMMA.txt) and the
[RL third-party notices](third_party/apple_rotation_rl/NOTICE) for attribution
and component-specific terms.
