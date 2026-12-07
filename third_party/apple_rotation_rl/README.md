# Sharpa Wave Apple Rotation RL

PPO teacher training, ProprioAdapt student training and deployment for
axis-conditioned rotation with a 22-DoF right Sharpa Wave hand. The package
includes apple assets, grasp and deployment caches, a student exporter and a
standalone hand controller.

Based on Sharpa's official
[sharpa-rl-lab](https://github.com/sharpa-robotics/sharpa-rl-lab), adapted for apple
rotation and MoDE-VLA handoff. Robot descriptions (URDF, USD and MJCF/XML) and
mesh assets are provided by Sharpa's official
[sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml).

See the [RL training and deployment guide](../../docs/mode_vla_rl_deployment.md)
for simulator setup, teacher/student training, export, SDK deployment and MoDE-VLA
handoff. Install the runtime through the `apple-rl` extra described in the
[repository installation guide](../../README.md#installation).

Company-owned code and bundled assets are released under [Apache-2.0](LICENSE).
Retain [NOTICE](NOTICE) for third-party MIT/BSD terms and copyright notices;
[SOURCE.json](SOURCE.json) records source provenance. The external hand model,
SDK and pretrained weights retain their respective terms.
