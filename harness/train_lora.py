import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from harness.model import check_mlx, load_hf, messages, offline, render


def train_trl(cfg, parent, dest, tasks, tools):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    net, tok = load_hf(cfg, parent, training=True)

    def example(task):
        chat = messages(task["request"], task.get("context"))
        prompt = render(tok, chat, tools)
        full = render(tok, chat, tools, task["expected_calls"])
        if not full.startswith(prompt):
            raise ValueError("Incompatible chat template")
        return {"prompt": prompt, "completion": full[len(prompt) :]}

    data = Dataset.from_list([example(t) for t in tasks])
    peft = (
        None
        if parent
        else LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "in_proj",
                "out_proj",
                "w1",
                "w2",
                "w3",
            ],
        )
    )
    net.config.use_cache = False
    args = SFTConfig(
        output_dir=str(dest),
        learning_rate=2e-4,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        max_length=None,
        completion_only_loss=True,
        save_strategy="no",
        report_to="none",
        bf16=net.device.type == "cuda" and torch.cuda.is_bf16_supported(),
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_cpu=net.device.type == "cpu",
        dataloader_pin_memory=False,
    )
    trainer = SFTTrainer(
        model=net, processing_class=tok, args=args, train_dataset=data, peft_config=peft
    )
    trainer.train()
    trainer.model.save_pretrained(dest)


def train_mlx(cfg, parent, dest, tasks, tools):
    check_mlx()
    from huggingface_hub import snapshot_download

    with TemporaryDirectory() as tmp:
        records = [
            {
                "tools": tools,
                "messages": messages(t["request"], t.get("context"))
                + [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"type": "function", "function": c}
                            for c in t["expected_calls"]
                        ],
                    }
                ],
            }
            for t in tasks
        ]
        for split in ("train", "valid"):
            Path(tmp, f"{split}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in records)
            )
        cmd = [
            sys.executable,
            "-m",
            "mlx_lm.lora",
            "--model",
            snapshot_download(cfg["model"], local_files_only=True),
            "--train",
            "--data",
            tmp,
            "--adapter-path",
            str(dest),
            "--batch-size",
            "1",
            "--iters",
            str(len(tasks)),
            "--max-seq-length",
            "16384",
            "--mask-prompt",
            "--val-batches",
            "1",
        ]
        if parent:
            cmd.extend(["--resume-adapter-file", str(parent / "adapters.safetensors")])
        subprocess.run(cmd, check=True)


def train(cfg, parent, dest, tasks, tools):
    offline()
    dest.mkdir(parents=True)
    backend = cfg["backend"]["training"]
    if backend == "noop":
        (dest / "fake.json").write_text(json.dumps({"examples": len(tasks)}))
        return
    {"trl": train_trl, "mlx": train_mlx}[backend](cfg, parent, dest, tasks, tools)
    if cfg["backend"]["inference"] == "llamacpp":
        from huggingface_hub import snapshot_download

        subprocess.run(
            [
                sys.executable,
                str(Path(cfg["llama_cpp"]) / "convert_lora_to_gguf.py"),
                "--base",
                snapshot_download(cfg["model"], local_files_only=True),
                "--outfile",
                str(dest / "adapter.gguf"),
                str(dest),
            ],
            check=True,
        )
