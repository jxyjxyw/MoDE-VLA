import dataclasses
import logging
import re
from typing import Protocol, runtime_checkable

import flax.traverse_util
import numpy as np

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.download as download

logger = logging.getLogger(__name__)


@runtime_checkable
class WeightLoader(Protocol):
    def load(self, params: at.Params) -> at.Params:
        """Loads the model weights.

        Args:
            params: Parameters of the model. This is a nested structure of array-like objects that
                represent the model's parameters.

        Returns:
            Loaded parameters. The structure must be identical to `params`. If returning a subset of
            the parameters the loader must merge the loaded parameters with `params`.
        """


@dataclasses.dataclass(frozen=True)
class NoOpWeightLoader(WeightLoader):
    def load(self, params: at.Params) -> at.Params:
        return params


@dataclasses.dataclass(frozen=True)
class CheckpointWeightLoader(WeightLoader):
    """Loads an entire set of weights from a checkpoint.

    Compatible with:
      trained checkpoints:
        example: "./checkpoints/<config>/<exp>/<step>/params"
      released checkpoints:
        example: "gs://openpi-assets/checkpoints/<model>/params"
    """

    params_path: str

    def load(self, params: at.Params) -> at.Params:
        # We are loading np.ndarray and relying on the training code to properly convert and shard the params.
        loaded_params = _model.restore_params(download.maybe_download(self.params_path), restore_type=np.ndarray)
        # Add all missing LoRA weights.
        return _merge_params(loaded_params, params, missing_regex=".*lora.*")


@dataclasses.dataclass(frozen=True)
class MoDEWeightLoader(WeightLoader):
    """Strict pi0 initialization, with an explicit allowlist of MoDE additions.

    Returning reference ShapeDtypeStruct values for new modules lets the upstream
    trainer retain random initialization without weakening its tree validation.
    Full training resume uses the checkpoint manager, not this initializer.
    """

    params_path: str

    def load(self, params):
        loaded = _model.restore_params(download.maybe_download(self.params_path), restore_type=np.ndarray)
        return self.merge(loaded, params)

    def merge(self, loaded, params):
        reference = flax.traverse_util.flatten_dict(params, sep="/")
        checkpoint = flax.traverse_util.flatten_dict(loaded, sep="/")
        additions = {
            "force_in_proj",
            "tactile_in_proj",
            "suffix_to_limoe_proj",
            "force_out_proj",
            "tactile_out_proj",
            "limoe",
            "mode_block",
            "suffix_to_mode_proj",
            "other_out_proj",
        }
        projections = {"state_proj", "action_in_proj", "action_out_proj"}
        # Retain the original 128-D initialization behavior, including projection biases.
        rebuild_projections = "mode_block" in {key.split("/")[0] for key in reference} or reference[
            "action_out_proj/bias"
        ].shape != (32,)
        result, initialized, errors = {}, set(), []
        for key, value in reference.items():
            module = key.split("/")[0]
            if module in additions or (rebuild_projections and module in projections):
                result[key] = value
                initialized.add(module)
            elif key not in checkpoint:
                errors.append(f"missing pretrained parameter: {key}")
            elif checkpoint[key].shape != value.shape:
                errors.append(f"shape mismatch: {key}: {checkpoint[key].shape} != {value.shape}")
            else:
                result[key] = checkpoint[key].astype(value.dtype)
        if errors:
            raise ValueError("Invalid pi0 initialization:\n" + "\n".join(errors[:20]))
        logger.info(
            "MoDE initialization: loaded %d tensors; fresh modules: %s",
            len(result) - sum(key.split("/")[0] in initialized for key in result),
            sorted(initialized),
        )
        return flax.traverse_util.unflatten_dict(result, sep="/")


@dataclasses.dataclass(frozen=True)
class PaliGemmaWeightLoader(WeightLoader):
    """Loads weights from the official PaliGemma checkpoint.

    This will overwrite existing weights with similar names while keeping all extra weights intact.
    This allows us to support the action expert which is used by the Pi0 model.
    """

    def load(self, params: at.Params) -> at.Params:
        path = download.maybe_download(
            "gs://vertex-model-garden-paligemma-us/paligemma/pt_224.npz", gs={"token": "anon"}
        )
        with path.open("rb") as f:
            flat_params = dict(np.load(f, allow_pickle=False))
        loaded_params = {"PaliGemma": flax.traverse_util.unflatten_dict(flat_params, sep="/")["params"]}
        # Add all missing weights.
        return _merge_params(loaded_params, params, missing_regex=".*")


def _merge_params(loaded_params: at.Params, params: at.Params, *, missing_regex: str) -> at.Params:
    """Merges the loaded parameters with the reference parameters.

    Args:
        loaded_params: The parameters to merge.
        params: The reference parameters.
        missing_regex: A regex pattern for all missing keys that should be merged from the reference parameters.

    Returns:
        A new dictionary with the merged parameters.
    """
    flat_ref = flax.traverse_util.flatten_dict(params, sep="/")
    flat_loaded = flax.traverse_util.flatten_dict(loaded_params, sep="/")

    # First, take all weights that are a subset of the reference weights.
    result = {}
    for k, v in flat_loaded.items():
        if k in flat_ref:
            result[k] = v.astype(flat_ref[k].dtype) if v.dtype != flat_ref[k].dtype else v

    flat_loaded.clear()

    # Then, merge any missing weights as defined by the missing regex.
    pattern = re.compile(missing_regex)
    for k in {k for k in flat_ref if pattern.fullmatch(k)}:
        if k not in result:
            result[k] = flat_ref[k]

    return flax.traverse_util.unflatten_dict(result, sep="/")
