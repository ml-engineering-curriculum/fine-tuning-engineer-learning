# lab-03: Quantization and Serving-Flag Triage Drill

**Estimated duration:** 50 minutes.
**Companion chapters:** [`02-gptq-awq-bitsandbytes.md`](../02-gptq-awq-bitsandbytes.md) ("The failure modes," "The smoke tests you run before the release gate"), [`04-vllm-deployment.md`](../04-vllm-deployment.md) ("The engine args that matter," "The five smoke tests you run on every deploy"), [`05-tgi-deployment.md`](../05-tgi-deployment.md) ("The launcher args that matter," "The five smoke tests"), [`06-gguf-and-edge-inference.md`](../06-gguf-and-edge-inference.md) ("The failure modes," "Equivalence: does the GGUF match the source?").

## Objective

Build the diagnostic reflex chapter 2's failure-mode list, chapter 4's and 5's smoke tests, and chapter 6's conversion failure modes all assume. Given a bank of 10 realistic serving-failure scenarios (a launch command + a reported symptom, or a smoke-test output + an unexpected signal), classify each as the exact chapter-named failure mode, pick the specific chapter-named fix, and produce the one-line runbook entry. You should leave this lab able to triage a vLLM / TGI / `llama.cpp` serving failure in under two minutes without rerunning the deploy, so that chapter 7's runbook has the failure playbook from day one.

This is **a judgment drill, no GPU, no deploys**. You work entirely from launch commands, log excerpts, and smoke-test outputs. It does not duplicate [`exercise-01`](../exercises/exercise-01-gptq-awq-bnb-comparison.md) (which runs the full quantization pipeline and the release gate against three variants), [`exercise-03`](../exercises/exercise-03-tgi-deployment-and-load-test.md) (which runs TGI and vLLM load tests), or [`exercise-04`](../exercises/exercise-04-gguf-export-and-edge-inference.md) (which runs the GGUF conversion and equivalence checks). The exercises produce the symptoms; this lab trains the reflex to classify them.

## Prerequisites

- No Python required. A text editor and your notes.
- You have read chapters 2 (especially "The failure modes" and "The smoke tests"), 4 (especially "The engine args that matter" and "The five smoke tests"), 5 (especially "The launcher args that matter"), and 6 (especially "The failure modes" and "Equivalence").
- Recommended but not required: [`lab-01`](lab-01-kv-cache-and-capacity-arithmetic-drill.md) and [`lab-02`](lab-02-merge-vs-multi-lora-memory-arithmetic-drill.md), since several scenarios touch KV-cache and multi-LoRA memory arithmetic.

## How to use

For each case:

1. Read the artifact (launch command, symptom, smoke-test output). Do not run anything.
2. Write the chapter-named failure mode (e.g., "chapter 2 failure mode #1: calibration mismatch").
3. Write the chapter-named fix in one sentence (the specific flag change, re-quantization recipe, or config correction).
4. Write a one-line entry for chapter 7's failure playbook (format: `symptom → check → remediate`).

Then scroll to the answer key for that case and compare. The key cites the exact chapter section.

## The cases

### Case 1 — vLLM start-up failure after switching artifacts

Launch command:

```bash
vllm serve /models/support-v3-gptq-4bit \
  --served-model-name support-v3 \
  --quantization awq \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90
```

Symptom: vLLM errors at startup with a format / shape mismatch stack trace. `config.json` in the model directory shows `"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128}`.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 2 — GPTQ artifact loads, generations are gibberish

Quantization command:

```python
quantize_config = BaseQuantizeConfig(
    bits=4, group_size=128, desc_act=True, damp_percent=0.01,
)
```

Serving: vLLM with `--quantization gptq` (not `gptq_marlin`), on an older GPU. The checkpoint loads without error. `vllm_endpoint("The capital of France is", max_tokens=20)` returns `"!!!!!!!!!!!!!!!!!!!!"`.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 3 — Instruct model regresses 7 pp on IFEval after INT4 quantization

Calibration: 256 rows of `allenai/c4` en-train, max_length=2048. Base model is an instruct-tuned 8B with a custom chat template. Release-gate numbers: MMLU and ARC-Challenge within 0.5 pp of BF16; IFEval −7 pp; task-specific held-out rubric −5 pp; GSM8K −1 pp.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 4 — GGUF greedy generation diverges from BF16 from token 1

Conversion:

```bash
python convert_hf_to_gguf.py /models/support-v3-merged --outfile support-v3-f16.gguf --outtype f16
./build/bin/llama-quantize support-v3-f16.gguf support-v3-q4_k_m.gguf q4_k_m
```

Smoke test:

```
BF16 (transformers, greedy):  "The capital of France is Paris, a city on the Seine..."
Q4_K_M (llama-cli, --temp 0): " the the the the the the the the the the the the the..."
```

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 5 — Multi-LoRA deploy misses one adapter

Launch:

```bash
vllm serve meta-llama/Llama-3.1-8B \
  --enable-lora --max-loras 8 --max-lora-rank 32 --max-cpu-loras 64 \
  --lora-modules support=/adapters/support sales=/adapters/sales \
                  code=/adapters/code legal=/adapters/legal
```

`curl http://localhost:8000/v1/models | jq '.data[].id'` returns:

```
"meta-llama/Llama-3.1-8B"
"support"
"sales"
"code"
```

(no `"legal"` line.)

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 6 — 7B on L40S OOMs at peak load

Launch:

```bash
vllm serve /models/support-v3-gptq-4bit \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.98 \
  --kv-cache-dtype auto
```

Symptom: server runs fine at ≤4 concurrent requests; when a burst of 8 concurrent 3k-token prompts arrives, the GPU OOMs and the replica restarts.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 7 — TGI loads an AWQ artifact with the wrong `--quantize`

Launch:

```bash
docker run --gpus all --shm-size 1g -p 8080:80 -v /models:/data \
  ghcr.io/huggingface/text-generation-inference:<pinned> \
  --model-id /data/support-v3-awq \
  --quantize bitsandbytes-nf4 \
  --dtype bfloat16 --max-input-length 3072 --max-total-tokens 4096
```

Symptom: TGI starts, but model load takes 10+ minutes (vs. ~30 seconds expected) and uses ~14 GB of VRAM at steady state (vs. ~4 GB expected). Generations are coherent but noticeably slower per-token than the same artifact on a known-good vLLM deploy.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 8 — Silent base-revision drift after a security patch

Config change log: `revision` pin on `meta-llama/Llama-3.1-8B` bumped from `abc123` to `def456` ("security patch; no other change"). Serving config loads adapters trained against `abc123`. Deploy succeeds; no errors at load; p95 TTFT and throughput are unchanged. Over the following week, the task-specific held-out rubric score degrades 3 pp on the scheduled weekly release-gate re-run.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 9 — llama.cpp Q4_K_M perplexity 40% above F16

Equivalence check 2 (chapter 6):

```
F16 GGUF perplexity on held-out slice: 6.24
Q4_K_M GGUF perplexity on held-out slice: 8.71  (+39.6%)
Q4_K_M GGUF perplexity on generic C4 slice: 6.42  (+2.9%)
```

Base model is a Phi-2 derivative (~2.7B parameters). No imatrix was supplied to `llama-quantize`.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

### Case 10 — Load test shows p95 TTFT climbing past the SLO at modest RPS

Chapter 7 workload: 7B GPTQ-4bit on H100, `--max-model-len 4096`, `--gpu-memory-utilization 0.90`, no `--kv-cache-dtype` set, no `--enable-prefix-caching`. Workload: a RAG chatbot where every request carries the same 2,800-token system prompt + retrieval context, plus ~200 tokens of user query. `vllm:num_requests_waiting` climbs with concurrency; p95 TTFT crosses the 250 ms SLO at ~15 concurrent requests; `vllm:gpu_cache_usage_perc` is at ~85%.

Your triage:

- Failure mode:
- Fix:
- Runbook entry:

---

## Answer key

### Case 1 — `--quantization` flag mismatch

- **Failure mode:** Chapter 4's "`--quantization`" section names this as "The most common bug: setting `--quantization awq` on a checkpoint that was saved as GPTQ (or vice versa). vLLM errors on start."
- **Fix:** Either omit `--quantization` entirely (vLLM auto-detects from `config.json`'s `quantization_config` block, which is present here) or change the flag to `--quantization gptq` (or `gptq_marlin` for the Marlin fast path on Ampere / Hopper).
- **Runbook entry:** `vllm start-up error with "shape / format mismatch" → read config.json quantization_config.quant_method → set --quantization to match or omit for auto-detect.`

### Case 2 — GPTQ `desc_act=True` kernel incompatibility

- **Failure mode:** Chapter 2's failure mode #2: "`desc_act=True` file loaded by a kernel that does not support it. Model loads, produces gibberish or fails silently." Chapter 2's `desc_act` entry: "some inference kernels do not accept `desc_act=True` files. Check your target kernel before enabling."
- **Fix:** Re-quantize the checkpoint with `desc_act=False`. Alternatively, upgrade to a vLLM version whose Marlin GPTQ kernel accepts `desc_act=True` and explicitly pass `--quantization gptq_marlin`. The chapter-2 safe default is `desc_act=False` precisely to avoid this trap.
- **Runbook entry:** `gibberish generation on quantized artifact + loads cleanly → check GPTQ config for desc_act=True → re-quantize with desc_act=False or upgrade to kernel that supports it.`

### Case 3 — calibration-data / production-distribution mismatch

- **Failure mode:** Chapter 2's failure mode #1 and chapter 1's "task-selective regression" shape (3–10 pp drop on specific capabilities, other tasks flat). Chapter 2: "A fine-tuned code model calibrated on C4 will quantize worse than one calibrated on code prompts. A chat model calibrated on completions-only text (no chat template) will subtly degrade the model's instruction-following."
- **Fix:** Re-quantize with 256–512 rows drawn from the model's training distribution — SFT dialog with the chat template applied, or production traffic samples. Chapter 2's rule: "calibrate on data that looks like what the model will see in production." Do not widen the bit width as the first move; wider bits trade memory for a regression that the right calibration data would eliminate.
- **Runbook entry:** `task-selective regression (IFEval / rubric down, academic tasks fine) → re-quantize with chat-templated SFT calibration rows → re-run fast lane and compare.`

### Case 4 — GGUF conversion pipeline bug (not quantization-level)

- **Failure mode:** Chapter 6's check 1: "Complete divergence from token 1 = something is broken in the conversion (tokenizer mismatch, wrong chat template, quantization catastrophically corrupted)." Chapter 6's failure-modes list ranks "tokenizer not packed into the GGUF" and "wrong chat template at inference" as the top two.
- **Fix:** Before touching `llama-quantize`, test the F16 GGUF with the same prompt. If F16 also diverges, the bug is in `convert_hf_to_gguf.py` — check conversion-time warnings for "missing tokenizer," "missing chat template," or "unsupported architecture"; rerun the conversion with the tokenizer files present. If F16 is coherent and only Q4_K_M diverges, the bug is in quantization — bump to Q5_K_M as a diagnostic (if quality returns, the issue is the quant level), or add an imatrix step and re-quantize. Do not bump quants as the first move; the F16 reference tells you which half of the pipeline is broken.
- **Runbook entry:** `GGUF greedy divergence from token 1 → test F16 GGUF first → if F16 broken, fix conversion; if F16 fine, bump quant level or add imatrix.`

### Case 5 — adapter file misread or registration bug

- **Failure mode:** Chapter 4's smoke test #1: "`/v1/models` shows the expected model(s). If a LoRA adapter is missing here, it was not registered." Possible causes per chapter 3's "The vLLM multi-LoRA config in practice" and chapter 4's `--lora-modules`: the path does not exist, the directory does not contain a `peft`-format adapter, or `adapter_config.json`'s `base_model_name_or_path` points to a different base.
- **Fix:** (i) `ls /adapters/legal` — confirm the directory exists and contains `adapter_model.safetensors` + `adapter_config.json`. (ii) Inspect `adapter_config.json`'s `base_model_name_or_path` — if it names a different base or revision, chapter 3's base-revision safety fires (refuse to serve). (iii) If the directory is valid but registration still fails, use the runtime `POST /v1/load_lora_adapter` endpoint and read the error.
- **Runbook entry:** `adapter missing from /v1/models → verify adapter_path exists → verify adapter_config.json.base_model_name_or_path matches served base → load via POST /v1/load_lora_adapter to surface error.`

### Case 6 — `--max-model-len` and `--gpu-memory-utilization` both too high

- **Failure mode:** Chapter 4's `--max-model-len` rule ("not to the model's architectural maximum") and `--gpu-memory-utilization` rule (`0.98` → occasional OOM, especially with long prompts). Also chapter 7's "long-context bursts collapse it." On an L40S at `--max-model-len 32768`, each in-flight request reserves up to 32k × 128 KB ≈ 4 GB of KV cache; a burst of 8 overruns the tight budget.
- **Fix:** Lower `--max-model-len` to a p99-sized value (e.g., `4096` if real traffic is 3k prompts + 1k completions). Lower `--gpu-memory-utilization` to `0.85` on an L40S (chapter 4's known-good 7B / L40S row). If the architectural ceiling is actually needed for a minority of requests, consider `--kv-cache-dtype fp8` (halves per-token cost) rather than raising `--gpu-memory-utilization`.
- **Runbook entry:** `OOM under burst load → check --max-model-len vs real p99 → lower to p99+margin and drop --gpu-memory-utilization to 0.85–0.90.`

### Case 7 — TGI `--quantize` loads the wrong path

- **Failure mode:** Chapter 5's `--quantize` table: `bitsandbytes-nf4` triggers **on-the-fly NF4 quantization from a BF16 input**, not a loader for pre-quantized files. Pointed at an AWQ checkpoint, TGI either fails or (depending on version) effectively dequantizes the AWQ weights to BF16 at load (slow, high VRAM) and then runs bitsandbytes on top — hence the 10+ minute load, the ~14 GB VRAM steady state (BF16-size weights), and the slow per-token latency relative to the native AWQ path.
- **Fix:** Change `--quantize bitsandbytes-nf4` to `--quantize awq`. Chapter 5: "if the checkpoint is *already* quantized (GPTQ / AWQ / FP8 files on disk), pass the matching `--quantize` value so TGI uses the right loader."
- **Runbook entry:** `TGI slow load + wrong VRAM footprint on quantized artifact → check --quantize value matches on-disk format from config.json.quantization_config → set to gptq / awq / fp8 as appropriate.`

### Case 8 — silent LoRA / base-revision drift

- **Failure mode:** Chapter 3's "Base-revision safety": "LoRA math does not error — it just computes `W_new + BA` on the new base. Quality can drop silently." The weekly scheduled re-run (chapter 7's "The SLO — quality contract linkage") is what caught it; a one-shot deploy-time eval would not have.
- **Fix:** (i) Immediately roll back the base pin to `abc123` and re-run the fast lane to confirm quality restored. (ii) Add the chapter-3 mitigation: `adapter_config.json`'s `base_model_name_or_path` must be verified at load; refuse to serve on mismatch unless an `--allow-base-revision-mismatch` flag is set and logged. (iii) If the security patch *must* ship, re-tune every affected adapter on the new revision — do not assume adapters transfer across base revisions, per chapter 3.
- **Runbook entry:** `scheduled release-gate re-run shows quality regression + no artifact change → check base revision pin against adapter_config.json.base_model_name_or_path → rollback revision or retrain adapter.`

### Case 9 — small-model quant collapse and missing imatrix

- **Failure mode:** Chapter 6's "When Q4_K_M is not enough" names "Small-model quality collapse" as failure mode #2: "Sub-3B models can degrade sharply below Q5. If you are shipping a Phi-2 or a Qwen-1.5B, prefer Q5_K_M or Q6_K over Q4_K_M as the default." A 40% perplexity increase (vs. the chapter-6 1–5% target for a good Q4_K_M) is well outside the "acceptable Q4_K_M delta" band. The task-specific perplexity spike with a normal generic-C4 perplexity further suggests the calibration distribution did not cover the task.
- **Fix:** Chapter 6's correspondence rule: for a <3B base, prefer **Q5_K_M or Q6_K** as the default. Alternatively or additionally, generate a calibration imatrix from your training / production text and re-quantize with `--imatrix`. Chapter 6: "At Q4_K_M and above, the imatrix step is optional and gives a small quality bump. Below Q3, it is essentially required to keep the model coherent." For a 2.7B at Q4_K_M, the imatrix step is often the difference between "ships" and "doesn't."
- **Runbook entry:** `GGUF Q4_K_M perplexity 10%+ above F16 → check model size (sub-3B?) → bump to Q5_K_M / Q6_K or add imatrix calibration and re-quantize.`

### Case 10 — prefix caching and KV-cache dtype left off a RAG workload

- **Failure mode:** Chapter 4's `--enable-prefix-caching`: "Reuses the KV cache across requests that share a prompt prefix (system prompt, few-shot exemplars, RAG context). Massive throughput win when prefix reuse is high; negligible cost when not. Turn it on unless you have a specific reason not to." Chapter 7: "Prefix caching — enormous win for RAG or system-prompt-heavy workloads." Here, every request carries the same 2,800-token prefix, and the deploy has it off.
- **Fix:** Enable `--enable-prefix-caching` on the vLLM command. For additional headroom, add `--kv-cache-dtype fp8` (chapter 4 / chapter 7 — halves per-token KV at a small quality cost; verify against task-specific eval before committing on a code / math workload). Chapter 7's expected shape: concurrent-request ceiling roughly doubles when prefix sharing is near-total.
- **Runbook entry:** `RAG-shaped workload saturates TTFT at low concurrency with shared prefix → enable --enable-prefix-caching → optionally add --kv-cache-dtype fp8 for further headroom.`

## Checkpoint

You are done with this lab when you can, without rechecking the answer key:

- Name the top three failure modes from chapter 2 (calibration mismatch; `desc_act` kernel incompatibility; group-size / bits mismatch on load) and chapter 6 (missing tokenizer; wrong chat template; adapter not merged before conversion).
- Classify a vLLM / TGI start-up error as either "flag mismatch vs. on-disk format" or "config.json auto-detect would have handled it" from a one-line error excerpt.
- Classify a quality-regression report as calibration-mismatch, base-revision drift, quant-level-too-aggressive, or conversion-pipeline bug from the shape of the eval delta (uniform vs. task-selective vs. catastrophic from chapter 1).
- State the chapter-4 "always turn on" flag (`--enable-prefix-caching`) and the chapter-4 "memory lever" flag (`--kv-cache-dtype fp8`) and the workload each targets.

## Hand-off

The reflex you built here is the chapter-7 "Failure playbook" section of the serving runbook. Chapter 7: "For each of the top-N failure modes seen or plausible, a numbered response... The person reading this at 3 AM has ninety seconds." The 10 cases in this lab are the starting kit; add to it as you accumulate real incidents in [`exercise-01`](../exercises/exercise-01-gptq-awq-bnb-comparison.md), [`exercise-02`](../exercises/exercise-02-vllm-multi-lora-vs-merged-deployment.md), [`exercise-03`](../exercises/exercise-03-tgi-deployment-and-load-test.md), and [`exercise-04`](../exercises/exercise-04-gguf-export-and-edge-inference.md), and in production. [`lab-01`](lab-01-kv-cache-and-capacity-arithmetic-drill.md) and [`lab-02`](lab-02-merge-vs-multi-lora-memory-arithmetic-drill.md) give you the arithmetic the "check" step in each runbook entry points at.
