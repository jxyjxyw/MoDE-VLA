"""Export a student checkpoint with both normalizers; does not launch a simulator."""

import argparse

from rl_isaaclab.student import export_student


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--agent-config")
    parser.add_argument("--metadata")
    parser.add_argument(
        "--reference-contract",
        action="store_true",
        help="Explicitly use the source deploy constants for an older matching run",
    )
    args = parser.parse_args()
    print(
        export_student(
            args.checkpoint,
            args.output,
            agent_config_path=args.agent_config,
            metadata_path=args.metadata,
            use_reference_contract=args.reference_contract,
        )
    )


if __name__ == "__main__":
    main()
