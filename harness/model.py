"""Local generation only. Model output is data, never executable Python."""

import json
import os
import re
from pathlib import Path


def offline():
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )


def messages(request, context=None):
    system = "Use the supplied tools only. Return only native tool calls, or [] if unsupported or missing required information. Include only stated optional arguments. Preserve the user's language. Resolve local times using the supplied context."
    if context:
        system += "\n" + json.dumps(context, ensure_ascii=False)
    return [{"role": "system", "content": system}, {"role": "user", "content": request}]


def render(tokenizer, chat, tools=None, answer=None):
    if answer is not None:
        chat = chat + [{"role": "assistant", "content": "", "tool_calls": answer}]
    return tokenizer.apply_chat_template(
        chat,
        tools=tools,
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=answer is None,
    )


def unique(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("Duplicate key")
    return data


def parse_json(s):
    def reject(value):
        raise ValueError(value)

    return json.loads(s, object_pairs_hook=unique, parse_constant=reject)


def parse_calls(raw, tools):
    s = raw.strip()
    if s.startswith("["):
        return parse_json(s)
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    calls = []
    while s:
        head = re.match(r"<tool_call>\s*<function=([\w.-]+)>\s*", s)
        if not head:
            raise ValueError("Expected native tool call")
        name = head[1]
        s = s[head.end() :]
        args = {}
        while s.startswith("<parameter="):
            arg = re.match(r"<parameter=([\w.-]+)>(.*?)</parameter>\s*", s, re.DOTALL)
            if not arg or arg[1] in args or "<parameter=" in arg[2]:
                raise ValueError("Invalid parameter")
            key, value = arg[1], arg[2].strip()
            kind = schemas[name]["properties"][key].get("type")
            args[key] = value if kind == "string" else parse_json(value)
            s = s[arg.end() :]
        end = re.match(r"</function>\s*</tool_call>\s*", s)
        if not end:
            raise ValueError("Unterminated tool call")
        calls.append({"name": name, "arguments": args})
        s = s[end.end() :]
    if not calls:
        raise ValueError("Empty response")
    return calls


class Model:
    tokens = 0

    def tool_call(self, request, tools, context=None):
        return self.generate(messages(request, context), tools)


class FakeModel(Model):
    """A deterministic wiring fixture with no knowledge of held-out labels."""

    def __init__(self, offset=0):
        self.index = offset

    def generate(self, chat, tools=None, sample=False):
        if sample:
            self.index += 1
            room = f"Oak{self.index * 2654435761:012x}"
            result = {
                "request": f"Reserve {room} for 3 on 2029-06-10",
                "expected_calls": [
                    {
                        "name": "book_room",
                        "arguments": {"room": room, "seats": 3, "date": "2029-06-10"},
                    }
                ],
            }
        else:
            m = re.fullmatch(
                r"Reserve (\w+) for (\d+) on ([\d-]+)", chat[-1]["content"]
            )
            result = (
                [
                    {
                        "name": "book_room",
                        "arguments": {"room": m[1], "seats": int(m[2]), "date": m[3]},
                    }
                ]
                if m
                else []
            )
        raw = json.dumps(result)
        self.tokens = len(raw.split())
        return raw


def load_hf(cfg, adapter=None, training=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = cfg.get("device") or (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    dtype = (
        torch.bfloat16
        if device == "mps" or device == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    tok = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(
        cfg["model"], trust_remote_code=False, local_files_only=True, dtype=dtype
    ).to(device)
    if adapter:
        from peft import PeftModel

        net = PeftModel.from_pretrained(net, str(adapter), is_trainable=training)
    return net, tok


def prefill(sample):
    return '{"request": "' if sample else ""


class CallStart:
    """Restrict only the first token. The rest still has to pass strict parsing."""

    def __init__(self, tokenizer, length):
        self.length = length
        self.allowed = tokenizer.convert_tokens_to_ids(["<tool_call>", "[]"])
        if None in self.allowed:
            raise ValueError("Expected the LFM3 native tool-call vocabulary")

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] != self.length:
            return scores
        masked = scores.new_full(scores.shape, float("-inf"))
        masked[:, self.allowed] = scores[:, self.allowed]
        return masked


class Transformers(Model):
    def __init__(self, cfg, adapter):
        self.net, self.tok = load_hf(cfg, adapter)
        self.net.eval()

    def generate(self, chat, tools=None, sample=False):
        import torch

        prompt = render(self.tok, chat, tools) + prefill(sample)
        batch = self.tok(prompt, add_special_tokens=False, return_tensors="pt").to(
            self.net.device
        )
        with torch.inference_mode():
            ids = self.net.generate(
                **batch,
                max_new_tokens=384,
                logits_processor=[CallStart(self.tok, batch.input_ids.shape[1])]
                if tools
                else [],
                do_sample=sample,
                **({"temperature": 0.65} if sample else {}),
            )[0, batch.input_ids.shape[1] :].tolist()
        self.tokens = len(ids)
        if ids and ids[-1] == self.tok.eos_token_id:
            ids.pop()
        return prefill(sample) + self.tok.decode(ids, skip_special_tokens=False)


def check_mlx():
    try:
        import mlx_lm.models.lfm3  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "Install an mlx-lm build with mlx_lm.models.lfm3 on Apple Silicon and pass --experimental"
        ) from e


class MLX(Model):
    def __init__(self, cfg, adapter):
        check_mlx()
        from huggingface_hub import snapshot_download
        from mlx_lm import load

        self.net, self.tok = load(
            snapshot_download(cfg["model"], local_files_only=True),
            adapter_path=str(adapter) if adapter else None,
        )

    def generate(self, chat, tools=None, sample=False):
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        prompt = render(self.tok, chat, tools) + prefill(sample)
        raw = generate(
            self.net,
            self.tok,
            prompt=prompt,
            max_tokens=384,
            sampler=make_sampler(temp=0.65 if sample else 0),
        )
        self.tokens = len(self.tok.encode(raw, add_special_tokens=False))
        return prefill(sample) + raw


class LlamaCpp(Model):
    def __init__(self, cfg, adapter):
        from llama_cpp import Llama
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
        self.net = Llama(
            model_path=str(Path(cfg["gguf"])),
            n_ctx=16384,
            verbose=False,
            lora_path=str(adapter / "adapter.gguf") if adapter else None,
        )

    def generate(self, chat, tools=None, sample=False):
        ids = self.net.tokenize(
            (render(self.tok, chat, tools) + prefill(sample)).encode(),
            add_bos=False,
            special=True,
        )
        out = self.net(
            ids, max_tokens=384, temperature=0.65 if sample else 0, stop=["<|im_end|>"]
        )
        self.tokens = out["usage"]["completion_tokens"]
        return prefill(sample) + out["choices"][0]["text"]


def model(cfg, adapter=None, offset=0):
    offline()
    engine = cfg["backend"]["inference"]
    if engine == "fake":
        return FakeModel(offset)
    return {"transformers": Transformers, "mlx": MLX, "llamacpp": LlamaCpp}[engine](
        cfg, adapter
    )
