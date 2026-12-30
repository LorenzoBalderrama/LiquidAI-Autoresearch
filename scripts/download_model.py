"""The only network setup needed after package installation."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download


def phone():
    folder = Path(".cache/phone")
    snapshot_download(
        "LiquidAI/phone-assistant-tools",
        repo_type="dataset",
        revision="02100f57ab94eda248909b83a79e9d46a590d038",
        local_dir=folder,
        allow_patterns=[
            "tools.json",
            "scoring.json",
            "train.parquet",
            "test_unseen.parquet",
        ],
    )
    names = [
        t["function"]["name"] for t in json.loads((folder / "tools.json").read_text())
    ]
    if len(names) != 108 or not all(n.isidentifier() for n in names):
        raise ValueError("Invalid tool catalog")
    (folder / "mocks.py").write_text(
        "\n".join(f"def {n}(**kwargs): return dict(kwargs)" for n in names)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phone-only", action="store_true")
    parser.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    args = parser.parse_args()
    phone()
    if not args.phone_only:
        snapshot_download(
            args.model,
            allow_patterns=[
                "*.json",
                "*.jinja",
                "*.safetensors",
                "*.model",
                "*.txt",
            ],
        )
