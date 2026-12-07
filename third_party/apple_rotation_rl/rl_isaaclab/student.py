"""CPU-loadable ProprioAdapt student, including both checkpoint normalizers.

Imports no Isaac Sim, Isaac Lab or robot SDK. Actor architecture and normalization
are reused directly from the imported training implementation.
"""

import hashlib
import json
from pathlib import Path

import torch
import yaml

from rl_isaaclab.algo.models.models import ActorCritic
from rl_isaaclab.algo.models.running_mean_std import RunningMeanStd
from rl_isaaclab.contracts import reference_metadata
from rl_isaaclab.contracts import validate_metadata


class StudentPolicy(torch.nn.Module):
    def __init__(self, checkpoint, config):
        super().__init__()
        if config.get("algo") != "ProprioAdapt":
            raise ValueError("Use the student's saved ProprioAdapt agent.yaml")
        settings, network = config["algorithm"], config["network"]
        if not settings["normalize_input"] or not settings["priv_info"] or network["priv_mlp"]["units"][-1] != 8:
            raise ValueError("Expected the normalized privileged-teacher/8-D-adaptation recipe")
        if not {"model", "running_mean_std", "sa_mean_std"} <= checkpoint.keys():
            raise ValueError("Expected a stage2 student with both observation and history normalization statistics")
        self.model = ActorCritic(
            {
                "actor_units": network["mlp"]["units"],
                "priv_mlp_units": network["priv_mlp"]["units"],
                "actions_num": 22,
                "input_shape": (201,),
                "hist_dim": 67,
                "priv_info": True,
                "proprio_adapt": True,
                "priv_info_dim": settings["priv_info_dim"],
            }
        )
        self.obs_norm = RunningMeanStd((201,))
        self.history_norm = RunningMeanStd((30, 67))
        for module, key in (
            (self.model, "model"),
            (self.obs_norm, "running_mean_std"),
            (self.history_norm, "sa_mean_std"),
        ):
            module.load_state_dict(checkpoint[key], strict=True)
            if any(not value.isfinite().all() for value in module.state_dict().values()):
                raise ValueError(f"Non-finite {key} checkpoint values")
        for norm in (self.obs_norm, self.history_norm):
            if (norm.running_var < 0).any() or norm.count <= 0:
                raise ValueError("Invalid normalization variance/count")
        self.eval()
        self.requires_grad_(requires_grad=False)

    def forward(self, observation, history):
        return self.model.act_inference(
            {
                "obs": self.obs_norm(observation),
                "proprio_hist": self.history_norm(history),
            }
        )


def load_student(
    checkpoint_path, *, agent_config_path=None, metadata_path=None, use_reference_contract=False, device="cpu"
):
    """Load a native checkpoint with its saved config and explicit deployment contract."""
    checkpoint_path = Path(checkpoint_path)
    run = checkpoint_path.parent.parent
    config_path = Path(agent_config_path) if agent_config_path else run / "agent.yaml"
    if not config_path.is_file():
        raise FileNotFoundError("Keep the student's agent.yaml or supply agent_config_path")
    if metadata_path is not None and use_reference_contract:
        raise ValueError("Choose saved metadata or the reference contract, not both")
    if use_reference_contract:
        metadata = reference_metadata()
    else:
        path = Path(metadata_path) if metadata_path else run / "deployment.json"
        if not path.is_file():
            raise FileNotFoundError(
                "Missing deployment.json; explicitly select the reference contract only for matching older runs"
            )
        metadata = validate_metadata(json.loads(path.read_text()))
    config = yaml.safe_load(config_path.read_text())
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = StudentPolicy(checkpoint, config).to(device).eval()
    return model, metadata


def export_student(checkpoint_path, output_path, **load_kwargs):
    """Export normalized inference and embed its validated metadata in one artifact."""
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Export output already exists: {output_path}")
    model, metadata = load_student(checkpoint_path, device="cpu", **load_kwargs)
    examples = (torch.zeros(1, 201), torch.zeros(1, 30, 67))
    with torch.inference_mode():
        traced = torch.jit.freeze(torch.jit.trace(model, examples).eval())
        generator = torch.Generator().manual_seed(42)
        for batch in (1, 3):
            inputs = (torch.randn(batch, 201, generator=generator), torch.randn(batch, 30, 67, generator=generator))
            torch.testing.assert_close(traced(*inputs), model(*inputs))
    metadata = {**metadata, "checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(traced, str(output_path), _extra_files={"metadata.json": json.dumps(metadata)})
    return output_path


def load_export(path, *, device="cpu"):
    extra = {"metadata.json": ""}
    model = torch.jit.load(str(path), map_location=device, _extra_files=extra).eval()
    metadata = validate_metadata(json.loads(extra["metadata.json"]))
    return model, metadata
