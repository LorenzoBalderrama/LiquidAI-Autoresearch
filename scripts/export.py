"""Merge the best retained adapter, then convert locally."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from harness.model import check_mlx, load_hf, offline
from harness.registry import Registry


def main():
    offline()
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("output", type=Path)
    parser.add_argument("--llama-cpp", type=Path)
    args = parser.parse_args()
    reg = Registry(Path("adapters") / args.run)
    path = reg.best()
    if not path:
        parser.error("No accepted adapter")
    cfg = reg.state["config"]
    if args.output.exists():
        parser.error("Choose a new output path")
    if cfg["backend"]["training"] == "mlx":
        check_mlx()
        from huggingface_hub import snapshot_download

        subprocess.run(
            [
                sys.executable,
                "-m",
                "mlx_lm.fuse",
                "--model",
                snapshot_download(cfg["model"], local_files_only=True),
                "--adapter-path",
                str(path),
                "--save-path",
                str(args.output),
            ],
            check=True,
        )
    elif cfg["backend"]["training"] == "trl" and args.llama_cpp:
        with TemporaryDirectory() as tmp:
            net, tok = load_hf(dict(cfg, device="cpu"), path)
            net.merge_and_unload().save_pretrained(tmp)
            tok.save_pretrained(tmp)
            subprocess.run(
                [
                    sys.executable,
                    str(args.llama_cpp / "convert_hf_to_gguf.py"),
                    tmp,
                    "--outfile",
                    str(args.output),
                    "--outtype",
                    "f16",
                ],
                check=True,
            )
    else:
        parser.error(
            "TRL export requires --llama-cpp pointing to a compatible local checkout"
        )


if __name__ == "__main__":
    main()
