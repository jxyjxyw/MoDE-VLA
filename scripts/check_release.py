"""Offline checks for release documentation, tooling and vendored asset provenance."""

import ast
import hashlib
import json
from pathlib import Path
import re
import tomllib


def main():
    root = Path(__file__).resolve().parents[1]
    errors = []
    documents = sorted(root.glob("*.md"))
    for folder in ("docs", "examples", "third_party/apple_rotation_rl"):
        documents.extend((root / folder).rglob("*.md"))
    for path in documents:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            target = link.split("#")[0].split(" ")[0]
            if (
                target
                and "://" not in target
                and not target.startswith("mailto:")
                and not (path.parent / target).exists()
            ):
                errors.append(f"{path.relative_to(root)}: broken link {target}")

    project = tomllib.loads((root / "pyproject.toml").read_text())
    lock = tomllib.loads((root / "uv.lock").read_text())
    pin = next(
        value.removeprefix("ruff==") for value in project["dependency-groups"]["dev"] if value.startswith("ruff==")
    )
    locked = next(package["version"] for package in lock["package"] if package["name"] == "ruff")
    if locked != pin:
        errors.append("Ruff versions differ between project and lock")

    vendor = root / "third_party/apple_rotation_rl"
    provenance = json.loads((vendor / "SOURCE.json").read_text())
    aliases = provenance["deduplicated_assets"]
    checked = 0
    for name, expected in provenance["original_sha256"].items():
        if "/assets/" not in name and "/cache/" not in name:
            continue
        path = vendor / aliases.get(name, name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f"RL asset bytes differ from the recorded source: {name}")
        checked += 1

    config_tree = ast.parse((vendor / "rl_isaaclab/tasks/inhand_rotate/sharpa_wave_env_cfg.py").read_text())
    slots = next(
        ast.literal_eval(node.value)
        for node in config_tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "APPLE_MODELS" for target in node.targets)
    )
    expected_slots = provenance["original_asset_slots"]
    if len(slots) != len(expected_slots):
        errors.append("RL asset cache slot count changed")
    else:
        for original, actual in zip(expected_slots, slots, strict=True):
            original_name = f"rl_isaaclab/assets/apple_collection/{original}/usd/apple.usd"
            actual_name = f"rl_isaaclab/assets/apple_collection/{actual}/usd/apple.usd"
            if actual_name != aliases.get(original_name, original_name):
                errors.append(f"RL cache asset slot changed: {original} -> {actual}")

    base, trigger = (
        json.loads((root / "examples/mode_vla" / name).read_text()) for name in ("train.json", "train_rl.json")
    )
    for recipe in (base, trigger):
        model = recipe["model"]
        if (
            model["architecture"],
            model["limoe_num_experts"],
            model["limoe_num_top_k"],
            model["action_horizon"],
            recipe["training"]["num_train_steps"],
        ) != ("paper_v1", 8, 1, 50, 60000):
            errors.append("Public recipe differs from the paper defaults")
    if (
        base["dataset"]["delta_actions"] != trigger["dataset"]["delta_actions"]
        or trigger["model"]["hand_loss_weight"] != 1.0
    ):
        errors.append("Trigger example changes joint target semantics or loss weighting")
    if errors:
        raise SystemExit("\n".join(errors))
    print(
        f"Release checks passed: {len(documents)} documents, tool pins, recipes and {checked} original asset/cache hashes."
    )


if __name__ == "__main__":
    main()
