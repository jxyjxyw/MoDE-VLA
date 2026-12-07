"""Exercise the real RL launcher with simulator and trainer boundaries replaced."""

import copy
import json
from pathlib import Path
import runpy
import sys
from types import ModuleType
from types import SimpleNamespace

import pytest


@pytest.fixture
def launch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checkpoint = tmp_path / "teacher.pth"
    checkpoint.write_bytes(b"launcher test checkpoint")
    cfg = SimpleNamespace(
        scene=SimpleNamespace(num_envs=48),
        scale_range=(0.07, 0.08, 8),
        sim=SimpleNamespace(device="cpu", gravity=(0.0, 0.0, -0.05)),
        gravity_curriculum=True,
        clip_actions=1.0,
    )
    agent = {
        "algo": "PPO",
        "seed": 42,
        "device": "cpu",
        "load_path": str(checkpoint),
        "algorithm": {
            "experiment_name": "gravity-test",
            "horizon_length": 8,
            "minibatch_size": 32768,
            "max_agent_steps": 1536,
            "max_adapt_steps": 1536,
        },
    }
    events = {}
    modules = {}

    def install(name, **attributes):
        if name not in modules:
            module = ModuleType(name)
            module.__path__ = []
            module.__file__ = name
            modules[name] = module
            monkeypatch.setitem(sys.modules, name, module)
            if "." in name:
                parent, _, child = name.rpartition(".")
                setattr(install(parent), child, module)
        vars(modules[name]).update(attributes)
        return modules[name]

    class AppLauncher:
        @staticmethod
        def add_app_launcher_args(parser):
            parser.add_argument("--device", default="cpu")

        def __init__(self, args):
            self.app = SimpleNamespace(close=lambda: events.update(app_closed=True))

    def dump_yaml(path, value):
        # JSON is valid YAML; retain the actual resolved values written by main.
        Path(path).write_text(json.dumps(value, default=vars))

    def make_env(task, *, cfg):
        events["env_config"] = copy.deepcopy(cfg)
        env = SimpleNamespace(cfg=cfg, close=lambda: events.update(env_closed=True))
        env.unwrapped = env
        return env

    class Trainer:
        def __init__(self, env, *, output_dir, config):
            events["output_dir"] = Path(output_dir)
            events["algorithm"] = config["algo"]

        def restore_train(self, path):
            events["loaded"] = path

        def train(self):
            events["trained"] = True

    install("isaaclab.app", AppLauncher=AppLauncher)
    install("isaaclab.utils.io", dump_yaml=dump_yaml)
    install("isaaclab_tasks.utils.hydra", hydra_task_config=lambda *args: lambda fn: lambda: fn(cfg, agent))
    install("gymnasium", make=make_env)
    install(
        "torch",
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace()), cudnn=SimpleNamespace()),
    )
    install("rl_isaaclab.tasks.inhand_rotate")
    install("rl_isaaclab.algo.ppo.ppo", PPO=Trainer)
    install("rl_isaaclab.algo.padapt.padapt", ProprioAdapt=Trainer)
    install("rl_isaaclab.contracts", metadata_from_env=lambda env: {"format": "launcher-test"})
    install("rl_isaaclab.wrapper.sharpa_wave_env_wrapper", GymStyleEnvWrapper=lambda env, **kwargs: env)
    script = Path(__file__).resolve().parents[1] / "third_party/apple_rotation_rl/rl_isaaclab/scripts/train.py"

    def run(*arguments):
        monkeypatch.setattr(sys, "argv", [str(script), *arguments])
        runpy.run_path(str(script), run_name="__main__")
        return events

    return run, cfg, agent, events


@pytest.mark.parametrize("gravity", [-9.81, -10.0, -0.05])
@pytest.mark.parametrize("from_config", [False, True])
def test_student_uses_and_saves_explicit_gravity(launch, gravity, from_config, capsys):
    run, cfg, agent, _ = launch
    # Neither a teacher's initial setting nor a Hydra gravity override is inherited.
    cfg.sim.gravity = (1.0, 2.0, -0.05)
    arguments = [] if from_config else ["--algorithm", "ProprioAdapt"]
    if from_config:
        agent["algo"] = "ProprioAdapt"
    events = run(*arguments, f"--student-gravity-z={gravity}")
    resolved = events["env_config"]
    assert resolved.sim.gravity == (0.0, 0.0, gravity)
    assert resolved.gravity_curriculum is False
    saved = json.loads((events["output_dir"] / "env.yaml").read_text())
    assert saved["sim"]["gravity"] == [0.0, 0.0, gravity]
    assert saved["gravity_curriculum"] is False
    assert events["loaded"] == agent["load_path"]
    assert events["trained"]
    assert events["env_closed"]
    assert events["app_closed"]
    assert "Student fixed gravity:" in capsys.readouterr().out


@pytest.mark.parametrize("gravity", [None, "0", "9.81", "nan", "inf", "-inf"])
def test_student_rejects_missing_or_invalid_gravity_before_environment_creation(launch, gravity):
    run, _, _, events = launch
    arguments = [] if gravity is None else [f"--student-gravity-z={gravity}"]
    with pytest.raises(ValueError, match="--student-gravity-z"):
        run("--algorithm", "ProprioAdapt", *arguments)
    assert "env_config" not in events
    assert "output_dir" not in events
    assert events["app_closed"]


def test_ppo_preserves_its_gravity_and_curriculum(launch):
    run, cfg, _, _ = launch
    expected = copy.deepcopy(cfg)
    events = run("--algorithm", "PPO")
    assert events["env_config"].sim.gravity == expected.sim.gravity
    assert events["env_config"].gravity_curriculum == expected.gravity_curriculum
    assert events["trained"]
    assert "loaded" not in events


def test_ppo_rejects_student_only_option(launch):
    run, _, _, events = launch
    with pytest.raises(ValueError, match="only to ProprioAdapt"):
        run("--algorithm", "PPO", "--student-gravity-z=-9.81")
    assert "env_config" not in events
