# lfm-overnight-agent

An independent open-source project for experimenting with Liquid AI models. See [safe local use and reporting issues](SECURITY.md).

> Bring your own tools. Go to bed. Wake up with a 1 GB agent that's an expert in your app.

That's the goal. The [LFM3 model card](https://huggingface.co/LiquidAI/LFM3-1.7B) puts **4-bit inference** around 1 GB. Training needs substantially more memory. A round can finish with the base model still selected.

```text
LFM3     propose JSON tasks                 make fresh tool calls
                  ↓                                  ↓
Python   check schemas, mocks, overlap ──→ verify arguments + execution
                                                     ↓
         keep or discard ← held-out + regression ← LoRA on wins + replay
                ↓
         registry + morning report → next round
```

The model never writes or runs harness code. Python controls the loop. Only schema-validated calls reach trusted local mocks. The model receives no mock results, labels or history during attempts.

## Five-minute setup · phone assistant

Run from the repo root with Python 3.12 on Linux or macOS. Allow extra time for downloads and the full evaluation. A CUDA GPU is recommended. Transformers also selects Apple MPS or CPU when available.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e '.[model,dev]'
bash scripts/try_example.sh
```

This caches the checkpoint and phone data, tries eight practice tasks, evaluates the base and selected candidate on all 300 requests, then starts a terminal comparison. No adapter is bundled. A repeat invocation reuses the completed `phone-demo` run. A failed gate leaves the base active and the demo labels it accordingly. Type a request like “Set a timer for seven minutes” or press Enter on an empty line to exit. The demo displays calls without performing them.

For the standard 200-task round, run the download step once while online. Subsequent runs use the local cache.

```sh
python scripts/download_model.py
python -m harness.loop --config configs/phone-assistant.yaml --max-rounds 1
```

If you already have the model, use `python scripts/download_model.py --phone-only` to cache the dataset. Downloaded assets live in the Hugging Face cache and `.cache/phone/`.

**Fast offline wiring check** after installing dependencies, with no weights or dataset needed

```sh
pip install -e '.[dev]'
pytest -q
ruff check .
python -m harness.loop --fake --max-rounds 2 --tasks-per-round 3 --run-id fixture
```

Fake runs use deterministic responses and a no-op trainer. The report marks them as test fixtures.

## Bring your own tools

```sh
cp -R examples/my-app private
sed 's|examples/my-app/|private/|g' configs/my-app.example.yaml > tools.local.yaml
# Edit the ignored local config and the files in private/.
python -m harness.loop --config tools.local.yaml --run-id my-app-night
```

Paths are relative to the repository root. Start with [the two-tool example](examples/my-app/).

1. Define OpenAI-style function schemas in [schemas.json](examples/my-app/schemas.json). Include types, required arguments, constraints and enums. Unknown top-level arguments fail.
2. Provide a pure Python function per tool in [mocks.py](examples/my-app/mocks.py). Match keyword names and raise an exception on failure. Use only reviewed, self-contained mocks without network, device, database or filesystem effects. Python mock files are trusted executable inputs. Process isolation does not restrict OS permissions.
3. Map every argument to a rule in [checks.yaml](examples/my-app/checks.yaml). `exact` preserves types and case, `date` requires a valid ISO date, `number` allows an absolute difference below 0.000001 and excludes booleans. `name` and `text` ignore case and whitespace differences while requiring the full value.
4. Write separate [generation examples](examples/my-app/seeds.jsonl) and [held-out requests](examples/my-app/heldout.jsonl). Include unsupported requests with an empty call list. Use one object per line.

```json
{"request":"Reserve Maple for 4 on 2027-04-21","expected_calls":[{"name":"book_room","arguments":{"room":"Maple","date":"2027-04-21","seats":4}}]}
```

Set the round, time and patience limits in `loop`. Time is checked between complete rounds, so an in-flight round may overrun. Reuse the run ID after interruption to restart the incomplete round. Each complete round atomically updates `adapters/<run>/registry.json`. Keep one writer per ID. Input fingerprints prevent resuming with changed data. Use a new ID when changing backends, prompts or scoring logic.

## What counts as an improvement?

**Separation.** The only use of held-out requests during practice is exclusion. The filter compares case-folded character trigram sets with a Sørensen–Dice cutoff of 0.80. Seeds, previous tasks and regression prompts are also screened. Similarity filtering can miss paraphrases. A fresh spawned worker runs eval mocks, with fresh module globals per request. Only verified practice examples enter LoRA training and replay. Generated labels can still be semantically wrong even when a second attempt agrees.

**Phone split.** The [phone dataset](https://huggingface.co/datasets/LiquidAI/phone-assistant-tools) supplies the schemas, local time context, train-only seeds and `scoring.json`. Practice exposes only the 98 tools called in train. Evaluation exposes all 108 and keeps all 300 `test_unseen` rows, including mixed calls and requests that require no call. The ten unseen tools are excluded from practice. Phone mocks echo validated arguments. Execution measures mock compatibility, never real phone behavior.

Phone rules follow [Liquid's GRPO example](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_grpo_with_trl.ipynb), including optional defaults, unordered calls, date/time normalization, arithmetic, lists, and more permissive multilingual name/text comparison. The harness additionally enforces schema validity and requires explicit `[]` for no call. It rejects conversational replies even for clarification. Custom apps use ordered calls. Scores are specific to this protocol.

| Metric | Definition |
| --- | --- |
| tool_selection_acc | Fraction of requests with the correct tool names and multiplicities |
| argument_acc | Correct argument values divided by compared keys across requests, including missing and extra keys |
| exec_success | Fraction with valid calls that complete without mock exceptions, including valid abstentions |
| json_validity | Fraction parsed to schema-valid calls from native LFM markup or a JSON list |
| task_completion | All required calls, arguments and execution correct in the same request |
| latency_ms, tokens_per_sec | Mean generation time per request and aggregate generated tokens per second including prefill time |
| peak_memory_gb | Process high-water RSS in decimal GB, excluding separate GPU allocations |

**Regression.** Eight [local probes](evals/regression/cases.json) test instruction following and structured extraction. They use exact parsed JSON comparisons. The two groups contribute equally. This small slice is coarse and is not the official IFEval benchmark.

**Gate.** Keep a candidate only when completion exceeds the previous best by **strictly more** than `min_gain` and regression falls by **at most** `max_regression` against the original base. Thresholds are fractions. Ties, regressions beyond budget and zero-win rounds never promote an adapter. Repeated gating uses the held-out set for model selection. Reserve another untouched test set for independent publication claims.

## Morning review and rollback

Open `reports/<run>/report.html` or `report.md` for the base/best table, round chart, regression delta and up to ten representative failures prioritized by parsing, execution and selection errors. Inspect `round-*.jsonl` for individual model inputs, raw responses, timings and scores. The registry holds configuration, history, replay and retained adapter paths.

```sh
python -m serve.chat my-app-night
python -m serve.chat my-app-night --version 0
```

Version 0 is the base. Select any retained round by number. To restore the best for serving, call `Registry("adapters/my-app-night").restore()` from `harness.registry`. Training always resumes from the best. A discarded local candidate cannot be activated.

The harness keeps logs and adapters local. Traces can contain sensitive prompts and labels.

## Backends and export

- Transformers uses Liquid's chat template, disabled thinking and native tool-call markup. The first tool-response token is restricted to a call or empty list. Python rejects malformed output. TRL and PEFT use [Liquid's SFT recipe](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_sft_with_trl.ipynb) with rank 16, alpha 32, dropout 0.05 and learning rate 0.0002. Completion-only training uses one epoch, microbatch one and untruncated prompts to fit the catalog. Full phone prompts can exceed 8,000 tokens.
- For llama.cpp install the `gguf` and `model` extras and a compatible local llama.cpp checkout with its converter dependencies. Set inference to `llamacpp`, training to `trl`, and top-level `gguf` and `llama_cpp` to the [local GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) file and checkout directory. Keep the original HF checkpoint for its tokenizer and training. The converter must support LFM3 LoRA tensors.
- For experimental MLX on Apple Silicon, install an mlx-lm build containing `mlx_lm.models.lfm3`. Cache `python scripts/download_model.py --model LiquidAI/LFM3-1.7B-MLX-4bit`, set `model` to that [checkpoint](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit), set both backends to `mlx` and pass `--experimental`. Unsupported builds fail early. MLX uses practice data for its internal validation file. The independent gate still uses the full held-out set.

Export a retained TRL adapter as merged F16 GGUF or fuse an MLX adapter into a new directory. Quantization is a separate step.

```sh
python scripts/export.py my-app-night merged.gguf --llama-cpp /path/to/llama.cpp
python scripts/export.py my-mlx-night merged-mlx
```

## Results

| Held-out measure | Base → best |
| --- | --- |
| Task completion | [before → after] |
| Argument accuracy | [before → after] |
| Regression | [before → after] |
| Latency | [before → after] |

## Limits and references

LFM3-1.7B targets local tool calling and structured output. Avoid agentic coding and complex multi-step reasoning. [DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2) is an optional path through Liquid's lfm3-metal engine on M5 or newer. Adapter compatibility is unverified. This project does not depend on it.

See the [LFM3 release post](https://www.liquid.ai/blog/lfm3) and [Liquid4All cookbook](https://github.com/Liquid4All/cookbook). The harness is MIT-licensed. Model weights and phone data retain their upstream licenses.
