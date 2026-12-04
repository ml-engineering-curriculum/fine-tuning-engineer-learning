# lab-03: NCCL Log Triage Drill

**Estimated duration:** 50 minutes.
**Companion chapter:** [`06-oom-nccl-and-load-imbalance.md`](../06-oom-nccl-and-load-imbalance.md), with cross-references to [`02-accelerate-and-fsdp.md`](../02-accelerate-and-fsdp.md) ("Common failure at first launch") and [`07-cluster-sizing-and-handoff.md`](../07-cluster-sizing-and-handoff.md) ("Escalations that are red flags, not asks").

## Objective

Build the diagnostic reflex chapter 6 is trying to install: given a fragment of training log — an OOM message, an NCCL warning, a `py-spy dump`, a step-time plot — **name the failure family** (OOM / NCCL / load imbalance), **cite the specific line(s)** that proved it, **name the single environment variable or tool** that would surface the failure fastest in the wild, and **decide whether to fix yourself or escalate** to the `training-pipeline-engineer` / platform team per chapter 7.

This is **a reading and judgment drill, no GPU and no training required**. It does not duplicate [`exercise-04`](../exercises/exercise-04-oom-and-nccl-debugging-drills.md), which asks you to *inject* real failures into your own training script, reproduce each, and write a minimal reproducer + fix for every one. Here you are only triaging pre-written log fragments — the goal is pattern-match speed before you have to do it on Friday afternoon with a real stuck run.

## Prerequisites

- No tooling required — reading comprehension only. A text editor and a notes file.
- You have read chapter 6 end to end, especially "OOM: structured triage," "NCCL: the diagnostic environment variables," "NCCL failure modes and their signatures," "The 'hangs at step N' family," and "When to stop debugging and escalate." Chapter 7's "Escalations that are red flags, not asks" is the escalation-decision reference.
- Optional but useful: the module's `labs/lab-01-memory-budget-arithmetic-drill.md` (so you can quantify OOMs against the chapter-4 budget) and `labs/lab-02-mfu-and-throughput-arithmetic-drill.md` (so you can quantify step-time variance against expected throughput).

## Steps

Each step below shows one log fragment. Your task per fragment:

1. **Family** — OOM, NCCL (which subtype), load imbalance, or load-but-not-what-you-think (chapter 2's "Common failure at first launch").
2. **Line of evidence** — quote the specific log line(s) that prove the diagnosis.
3. **Fastest-to-surface knob** — name the one env var / tool / log line that would make this diagnosis in 30 seconds on a real run.
4. **Fix category** — the chapter-6 / chapter-4 mitigation that resolves it.
5. **Escalate or self-fix?** — per chapter 7's handoff: yours to fix, or platform / `training-pipeline-engineer`?

Write your answers in a scratchpad before scrolling to the "What the fragment is" section that follows each. Covering the answer is the drill.

### Step 1 — Fragment 1

```
[rank 0] step 0 loss 10.27 mem_gb 72.1
torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 17.18 GiB.
GPU 0 has a total capacity of 79.15 GiB of which 1.24 GiB is free.
Process 42010 has 77.91 GiB memory in use. Of the allocated memory,
69.44 GiB is allocated by PyTorch, and 8.47 GiB is reserved by PyTorch
but unallocated.

Active kernels in the preceding 50 ms:
  aten::native_scaled_dot_product_attention
  aten::matmul
  aten::_softmax
```

**Your call before reading on:**

1. Family: __________
2. Evidence line: __________
3. Fastest surface knob: __________
4. Fix category: __________
5. Escalate or self-fix: __________

#### What the fragment is

- **Family**: OOM at step 0 during the first forward pass.
- **Evidence**: `Tried to allocate 17.18 GiB` is the giveaway — a tens-of-GB single allocation during forward is the `s²` attention-scores tensor (chapter 4's formula `2 · b · a · s²` bytes per layer). The kernel list `aten::native_scaled_dot_product_attention` + `aten::_softmax` + `aten::matmul` confirms it: FlashAttention would show `flash_attn_fwd_*` instead.
- **Fastest surface knob**: open the PyTorch profiler for 3 steps and check the kernel names. `flash_attn_*` means FA is on; `_scaled_dot_product_attention` / explicit softmax means FA is off. No env var surfaces this — it is a code config (`attn_implementation="flash_attention_2"`).
- **Fix category**: chapter 4's "FlashAttention-2 and FlashAttention-3." Enable `attn_implementation="flash_attention_2"` in `from_pretrained`. If still tight after FA2, chapter 4's tiered mitigation: reduce `per_device_train_batch_size` to 1, reduce `max_seq_length`, verify activation checkpointing is on.
- **Escalate or self-fix**: **self-fix**. This is the fine-tuning engineer's config layer per chapter 7 ("Turning on activation checkpointing, FA2, 8-bit optimizer" — yours to own).

### Step 2 — Fragment 2

```
Launching with FSDP config: configs/fsdp_8gpu.yaml
Loading model: meta-llama/Llama-3.1-8B
[2026-11-02 14:03:12] Model loaded. Rank 0 memory: 16.1 GB
[2026-11-02 14:03:14] Model loaded. Rank 1 memory: 16.1 GB
[2026-11-02 14:03:14] Model loaded. Rank 2 memory: 16.1 GB
...
[2026-11-02 14:03:15] Model loaded. Rank 7 memory: 16.1 GB
[2026-11-02 14:03:38] Starting training loop
[2026-11-02 14:03:42] step 0 loss 10.08
[2026-11-02 14:03:51] step 1 loss 9.92
```

Everything is "working" — no OOM, no error, loss is dropping. But something is wrong against chapter 1's ZeRO table.

**Your call before reading on:**

1. Family: __________
2. Evidence line: __________
3. Fastest surface knob: __________
4. Fix category: __________
5. Escalate or self-fix: __________

#### What the fragment is

- **Family**: not OOM, not NCCL — **misconfigured FSDP** that looks fine superficially but is not actually sharding. Chapter 2 names this under "Common failure at first launch" and chapter 1's ZeRO table is the quantitative test.
- **Evidence**: `Rank 0 memory: 16.1 GB` — that is `2N` bytes for Llama-3.1-8B (`2 · 8 GB = 16 GB`), **not** `2N/P = 2 GB`. Every rank loaded the full BF16 copy; FSDP's `FULL_SHARD` is not actually sharding parameters. Chapter 2's `fsdp_transformer_layer_cls_to_wrap` mismatch (quiz Q3) is the usual cause — FSDP silently degrades to whole-model wrapping, which can't shard at the per-layer granularity it needs.
- **Fastest surface knob**: the `[rank N] mem_gb X.X` per-rank logging recommended by chapter 6 ("Structured logging discipline"). `lab-01` Step 7's prediction is the paired tool — if the chapter-1 formula says `2N/P` and the measurement says `2N`, sharding is not happening. No env var surfaces this; the measurement does.
- **Fix category**: check `type(model.model.layers[0]).__name__` on the actual model, match `fsdp_transformer_layer_cls_to_wrap` to it (`LlamaDecoderLayer` for Llama, `MistralDecoderLayer` for Mistral, `Qwen2DecoderLayer` for Qwen). Verify `fsdp_sharding_strategy: FULL_SHARD` is actually in the Accelerate config the launcher is reading (not a stale default).
- **Escalate or self-fix**: **self-fix**. This is the fine-tuning engineer's config layer. The run will probably OOM at the first optimizer step (unsharded `12N` optimizer state); this is the silent-but-wrong state chapter 2 warns about.

### Step 3 — Fragment 3

```
[rank 2] NCCL INFO Bootstrap : Using eth0:10.0.0.12<0>
[rank 2] NCCL INFO NET/Plugin : No plugin found (libnccl-net.so)
[rank 2] NCCL INFO cudaDriverVersion 12040
[rank 2] NCCL INFO NET/IB : No device found.
[rank 2] NCCL INFO NET/Socket : Using [0]eth0:10.0.0.12<0>
...
[rank 3] NCCL WARN Connect to 10.0.0.9<35642> failed : Connection timed out
[rank 3] NCCL WARN NET/Socket : socketStartConnect: Connect to 10.0.0.9<35642> returned 110 (Connection timed out)
[rank 3] NCCL WARN Connection closed by remote peer eth0:10.0.0.12<35642>
torch.distributed.DistBackendError: NCCL error in: ..../ProcessGroupNCCL.cpp:XXX,
unhandled system error, NCCL version 2.21.5
```

**Your call before reading on:**

1. Family: __________
2. Evidence line: __________
3. Fastest surface knob: __________
4. Fix category: __________
5. Escalate or self-fix: __________

#### What the fragment is

- **Family**: NCCL "peer unreachable" at init.
- **Evidence**: `Connect to 10.0.0.9<35642> failed : Connection timed out` — a rank on one node can't reach a rank on another over the socket transport. `NET/IB : No device found` confirms the fabric fell back to Ethernet/socket (so you're not on InfiniBand). `NET/Socket : Using [0]eth0` tells you which interface is being used; if that iface can't reach the peer IP, init hangs then times out.
- **Fastest surface knob**: `NCCL_DEBUG=INFO` (already set here) plus a shell-level `nc -zv 10.0.0.9 35642` from the failing node. Chapter 6: "verify inter-node connectivity from the shell (`nc -zv <peer_ip> <port>`); check `MASTER_ADDR` matches a reachable IP."
- **Fix category**: not yours. The symptoms are either (a) wrong `MASTER_ADDR` / wrong interface selection (`NCCL_SOCKET_IFNAME` could narrow it, but see escalation note), (b) firewall / security-group blocking the port, (c) missing InfiniBand where the platform promised it, or (d) a routing / IB-fabric problem.
- **Escalate or self-fix**: **escalate**. Chapter 6: "Escalate to platform team if the cluster is supposed to have this connectivity." Chapter 7's "Escalations that are red flags, not asks" is explicit — "Tuning NCCL environment variables to make the fabric work ... is a platform gap." Doing `NCCL_SOCKET_IFNAME=...` yourself is the quiz-Q12 trap; the escalation evidence is the NCCL warn line, the `nc -zv` output, and the expected-vs-actual topology from the platform team.

### Step 4 — Fragment 4

```
[rank 0] step 48 loss 1.84 mem_gb 42.1
[rank 1] step 48 loss 1.84 mem_gb 42.1
[rank 2] step 48 loss 1.84 mem_gb 42.1
[rank 3] step 48 loss 1.84 mem_gb 42.1
[rank 0] step 49 loss 1.79 mem_gb 42.1
[rank 1] step 49 loss 1.79 mem_gb 42.1
[rank 2] step 49 loss 1.79 mem_gb 42.1
[rank 3] step 49 loss 1.79 mem_gb 42.1
[rank 0] step 50 loss 1.77 mem_gb 42.1
[rank 1] step 50 loss 1.77 mem_gb 42.1
(no further log lines in 15 minutes)

$ py-spy dump --pid 42100   # rank 0
Thread 1 (active): "MainThread"
    _wait_for_completion     distributed_c10d.py:XXX
    wait                     distributed_c10d.py:XXX
    wait_for_everyone        accelerator.py:XXX
    <train loop>             train.py:118

$ py-spy dump --pid 42101   # rank 1
Thread 1 (active): "MainThread"
    _wait_for_completion     distributed_c10d.py:XXX
    wait                     distributed_c10d.py:XXX
    wait_for_everyone        accelerator.py:XXX
    <train loop>             train.py:118

$ py-spy dump --pid 42102   # rank 2
Thread 1 (active): "MainThread"
    <normal forward pass>    modeling_llama.py:XXX
    forward                  modeling_llama.py:XXX
    <train loop>             train.py:124

$ py-spy dump --pid 42103   # rank 3
Thread 1 (active): "MainThread"
    <normal forward pass>    modeling_llama.py:XXX
    forward                  modeling_llama.py:XXX
    <train loop>             train.py:124
```

**Your call before reading on:**

1. Family: __________
2. Evidence line: __________
3. Fastest surface knob: __________
4. Fix category: __________
5. Escalate or self-fix: __________

#### What the fragment is

- **Family**: silent hang from **code-path divergence** (the chapter-6 "silent hang" subsection).
- **Evidence**: the per-rank `py-spy dump` is the whole case — ranks 0 and 1 are in `wait_for_everyone` / `_wait_for_completion`, ranks 2 and 3 are in the forward pass (`modeling_llama.py`). Chapter 6: "if ranks are in different places, you have a code-path divergence." The log cutoff at step 50 pairs with the injected scenario 4 in exercise-04 where only two ranks hit a barrier on step 50. Chapter 6's rule: "collectives are contracts every rank enters, or none does."
- **Fastest surface knob**: `py-spy dump` on every rank at the same wall-clock moment, then diff the top stack frames. The one-liner `for pid in $(pgrep -f train.py); do py-spy dump --pid $pid; done` from chapter 6 is the production version. `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=300` (5 min) upgrades silent hangs to loud, rank-attributed timeouts for the next run — chapter 6's prescription for debug.
- **Fix category**: find the code path that only some ranks take and remove it (or wrap it so every rank enters together). Common offenders chapter 6 names: a rank-0-only `barrier`, an early-return inside a conditional, an eval callback with a different per-rank code path, a `save_steps` branch that only rank 0 executes but calls a collective inside. The chapter's fix pattern: "any code path that can early-return needs a `dist.barrier()` before the return, or must not be taken on a subset of ranks."
- **Escalate or self-fix**: **self-fix**. This is a training-loop bug the fine-tuning engineer owns.

### Step 5 — Fragment 5

```
[rank 0] step 180 loss 1.32 mem_gb 31.2   step_time 4.1s
[rank 1] step 180 loss 1.32 mem_gb 31.2   step_time 11.8s
[rank 2] step 180 loss 1.32 mem_gb 31.2   step_time  8.7s
[rank 3] step 180 loss 1.32 mem_gb 31.2   step_time 12.4s

$ nvidia-smi dmon -s pucm -d 1  # 10 seconds of steady-state
# gpu  sm  mem  enc  dec  mclk  pclk  clk
    0  97   61    0    0  1215  1980   99
    1   7    9    0    0  1215  1980   37
    2  34   22    0    0  1215  1980   61
    3   8    8    0    0  1215  1980   34
    0  95   58    0    0  1215  1980   99
    1   9    7    0    0  1215  1980   33
    2  41   28    0    0  1215  1980   62
    3  12   11    0    0  1215  1980   42
...
```

Loss is dropping, no errors, but the run is slow and `dmon` shows wildly different per-GPU utilization at the same wall-clock moment.

**Your call before reading on:**

1. Family: __________
2. Evidence line: __________
3. Fastest surface knob: __________
4. Fix category: __________
5. Escalate or self-fix: __________

#### What the fragment is

- **Family**: load imbalance (chapter 6's "Load imbalance under variable-length sequences").
- **Evidence**: per-rank `step_time` differs by ~3× at the same step number (rank 0 finishes in 4.1 s, rank 3 takes 12.4 s). `nvidia-smi dmon` shows GPU 0 at 97% SM and GPU 1 at 7% — the fast ranks are idling at the sync point while the slow rank(s) finish. Chapter 6: "the rank with the long sequence in the batch takes longer per step."
- **Fastest surface knob**: log per-step `max_seq_length` alongside `step_time` and correlate. Chapter 6: "Correlate step time with batch's max sequence length (log both per step). Confirm the correlation." The correlation is near-linear (or quadratic without FA2) — chapter 4 and exercise-04 scenario 5 make this explicit.
- **Fix category**: chapter 6's three fixes, in order: **length-bucketed sampling** (`LengthGroupedSampler` in HF — batches of similar length), **sequence packing** (`SFTTrainer(packing=True)` with a cross-sequence attention mask — the standard for large-scale SFT), or **pad-to-multiple fixed-length** (simplest; wastes compute on padding). Note chapter 6's warning: bumping ZeRO stage or adding offload does **not** fix load imbalance, because activation memory and compute per rank don't shard across the DP dimension.
- **Escalate or self-fix**: **self-fix**. Data-pipeline shape is the fine-tuning engineer's layer (chapter 7). The only platform-team angle is if `nvidia-smi -q -d TEMPERATURE,PERFORMANCE` shows one GPU actually clocking down thermally — that's the hardware-asymmetry sub-case chapter 6 names, and *that* one escalates.

### Step 6 — Fragment 6

```
[2026-11-02 09:14:02] Starting training loop
[2026-11-02 09:14:02] step 0 loss 10.08
[2026-11-02 09:14:11] step 1 loss 9.92
[2026-11-02 09:17:04] step 180 loss 1.34
[2026-11-02 09:17:33] step 199 loss 1.31
[2026-11-02 09:17:48] step 200 loss 1.30
(no further log lines in 40 minutes)

$ TrainingArguments(
    eval_steps=200,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=16,
    ...
)

$ py-spy dump --pid <rank 0>
Thread 1 (active): "MainThread"
    _wait_for_completion     distributed_c10d.py:XXX
    ...
    _run_eval                trainer.py:XXX
    <train loop>             train.py:...

$ py-spy dump --pid <rank 3>
Thread 1 (active): "MainThread"
    _wait_for_completion     distributed_c10d.py:XXX
    ...
    _run_eval                trainer.py:XXX
    <train loop>             train.py:...
```

All ranks are stuck at the same place but every one's py-spy output shows `_run_eval` in the stack.

**Your call before reading on:**

1. Family: __________
2. Evidence line: __________
3. Fastest surface knob: __________
4. Fix category: __________
5. Escalate or self-fix: __________

#### What the fragment is

- **Family**: the "hangs at step N" family (chapter 6), specifically the **eval callback with different batch shape** variant. All ranks are in `_wait_for_completion` *inside* `_run_eval` on step 200 — the eval callback fired at the step boundary.
- **Evidence**: `eval_steps=200` plus `per_device_eval_batch_size=16` (4× the train batch) in the `TrainingArguments` pairs with a hang that starts exactly at step 200. The common shape chapter 6 names: eval uses a larger batch or longer sequence than training, one rank OOMs silently during eval, and the rest wait forever at the next collective. The giveaway in py-spy is that *all* ranks are in the same `_wait_for_completion` frame — if one rank had hit OOM silently, you would see its process gone from `nvidia-smi` or its py-spy would fail to connect.
- **Fastest surface knob**: `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=300` set at launch — the 40-minute silence would have fired at the 5-minute mark with a rank-attributed timeout naming which rank failed to join the next collective. The paired tool is a rank-0 memory log from inside the eval callback (`torch.cuda.max_memory_allocated()` at the top of eval), so an OOM shows up loud instead of silent.
- **Fix category**: chapter 6: match eval batch shape to train batch shape (or lower), or set `eval_accumulation_steps` to split eval into smaller chunks. If the eval dataset has longer sequences than training, truncate or pack. The general pattern is to treat eval as a scale-identical scaled-down training step.
- **Escalate or self-fix**: **self-fix**. The config and callback shape are the fine-tuning engineer's layer. Only escalate if the eval is hitting a shared-filesystem write that's genuinely slow (chapter 6's "Checkpoint save on a shared FS" sub-case) and the platform team needs to size the storage.

### Step 7 — Fragment 7

```
$ ./build/all_reduce_perf -b 8 -e 8G -f 2 -g 1
# nThread 1 nGpus 1 minBytes 8 maxBytes 8589934592 step: 2(factor) warmup iters: 5 iters: 20 agg iters: 1 validation: 1 graph: 0
#
#                                                              out-of-place                       in-place
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
#        (B)    (elements)                               (us)  (GB/s)  (GB/s)            (us)  (GB/s)  (GB/s)
    1048576         262144     float     sum      -1    41.23  25.42   22.24      0    40.98  25.58   22.38      0
    4194304        1048576     float     sum      -1   104.33  40.20   35.17      0   103.41  40.56   35.49      0
   16777216        4194304     float     sum      -1   354.72  47.30   41.39      0   353.98  47.40   41.47      0
   67108864       16777216     float     sum      -1  1442.50  46.52   40.70      0  1440.11  46.60   40.78      0
  268435456       67108864     float     sum      -1  5789.80  46.37   40.57      0  5767.80  46.56   40.74      0
 1073741824      268435456     float     sum      -1 23097.90  46.49   40.68      0 23056.00  46.51   40.70      0
```

The platform team told you the cluster is 2-node × 8× H100 SXM with 400 Gbps NDR InfiniBand between nodes.

**Your call before reading on:**

1. Family: __________
2. Evidence line: __________
3. Fastest surface knob: __________
4. Fix category: __________
5. Escalate or self-fix: __________

#### What the fragment is

- **Family**: not a crash — a **cluster-fabric diagnostic** result. `nccl-tests all_reduce_perf` output.
- **Evidence**: `busbw` peaks at ~41 GB/s on the large-message sizes. Chapter 5's bandwidth table lists NVSwitch 4.0 intra-node at ~900 GB/s and 400 Gbps NDR InfiniBand at ~50 GB/s per link per direction. An all-reduce that peaks at ~41 GB/s is inter-node speed at best — if this was an 8-GPU test on a single H100 NVSwitch box, chapter 5 says you should be seeing ~700+ GB/s, so you are off by ~17×.
- **Fastest surface knob**: `nccl-tests` itself, run **before** committing to the big fine-tuning run. Chapter 5: "Running `nccl-tests` on your cluster before starting a big fine-tuning run catches 'the fabric is slower than the platform team says' problems cheaply." Chapter 6 adds: "Peak `busbw` well below expected — see the bandwidth table in chapter 5."
- **Fix category**: there is no fine-tuning-side fix. The fabric is slower than vendor spec or the config is wrong (wrong HCA, wrong topology file, P2P disabled, driver regression, Ethernet fallback instead of IB). Workarounds inside your training script (bigger reduce buckets, `HYBRID_SHARD`) mitigate the symptom but do not fix the underlying fabric.
- **Escalate or self-fix**: **escalate**, unambiguously. Chapter 6's "When to stop debugging and escalate" opens with this exact case: "`nccl-tests` bandwidth is materially below the vendor spec. The fabric is misconfigured or degraded. Not your layer." Chapter 7's seven-question kickoff conversation names the multi-node fabric health check as a platform deliverable. Attach the `nccl-tests` output and the vendor-spec comparison to the escalation ticket.

### Step 8 — The cross-fragment summary

Fill out this table from the seven steps above (write it on paper, cover the answer below until you're done):

| # | Family | Fastest surface knob | Fix category | Who fixes |
|---|---|---|---|---|
| 1 | OOM at step 0 (activations) | profiler kernel names | `attn_implementation="flash_attention_2"` | self |
| 2 | silent FSDP misconfiguration | per-rank `mem_gb` log + chapter-1 formula | `fsdp_transformer_layer_cls_to_wrap` correct name | self |
| 3 | NCCL peer unreachable | `NCCL_DEBUG=INFO` + `nc -zv` | network / `MASTER_ADDR` / firewall | **escalate** |
| 4 | silent hang (code-path divergence) | `py-spy dump` on every rank, diff stacks | remove conditional collective | self |
| 5 | load imbalance (variable seq length) | per-rank `step_time` vs `max_seq_length` | length-bucketed sampling or packing | self |
| 6 | eval callback OOM / shape mismatch | `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=300` + rank memory log in eval | match eval batch shape to train | self |
| 7 | fabric below vendor spec | `nccl-tests` `busbw` vs chapter-5 table | fabric config | **escalate** |

Three overall patterns to internalize:

- **OOMs tell you their category in the error message.** The *size* of the failing allocation and *when* it happens (step 0 forward, step 0 optimizer, step N > 0) localize the chapter-4 memory component.
- **NCCL failures are easiest to triage if you logged per-rank with a prefix.** The rank that stopped logging is the culprit; the rank that is in a different `py-spy` stack is the code-path divergence.
- **The escalation line is sharper than it feels.** Chapter 7's red flags — tuning NCCL variables to make the fabric work, diagnosing hardware faults, writing systemd units — are not jobs that happen to be hard, they are jobs that belong to another role. The evidence you gather (`nccl-tests` output, `nvidia-smi topo -m`, driver / CUDA / NCCL version mismatch) is what lets the escalation land cleanly.

### Step 9 — A partner drill (optional, if you have one)

If you have a teammate reading chapter 6 this week, trade three log fragments each (your own invented ones, or snippets from past runs with names scrubbed). Each of you writes down the five-answer triage for the other's fragments without discussion, then compares. Where you disagreed is exactly the muscle chapter 6 wants built — you want the reflex to converge within minutes before the next real on-call Friday afternoon.

If you are drilling solo, invent one more fragment matching a failure family you have not personally hit yet (chapter 6's "P2P access failure" from `nvidia-smi topo -m`, or a `Xid` fault in `dmesg`, or a `SHARDED_STATE_DICT` resume that silently loads wrong because the world size changed). Write the five-answer triage for your own fragment, then open chapter 6 and confirm which chapter-6 subsection it matches. The point is the reflex — the content of chapter 6 is the thing the reflex looks up.

## Checkpoint

You are done with this lab when you can, without rereading the fragments:

- Name chapter 6's three failure families (OOM, NCCL, load imbalance) and the diagnostic one-liner for each (read the OOM error size and phase; `py-spy dump` on every rank for silent hangs; per-rank `step_time` vs `max_seq_length` for load imbalance).
- List the four chapter-6 environment variables every multi-rank run should launch with: `NCCL_DEBUG=INFO`, `TORCH_DISTRIBUTED_DEBUG=DETAIL`, `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, and `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=<short-during-debug>`.
- Explain in one sentence why `py-spy dump` is the single most useful tool for silent-hang debugging — chapter 6: "if all ranks are in the same NCCL wait, you have a genuine collective hang ... if ranks are in different places, you have a code-path divergence."
- Name three fragments above that are **self-fix** (OOM from FA off, silent hang from code-path divergence, load imbalance from variable sequence length) and two that are **escalate** (peer-unreachable at init, `nccl-tests` below vendor spec), per chapter 7's handoff table.
- State what structured per-rank logging gets you (chapter 6): "turns hours of forensics into minutes. Log every step, prefix with rank." You want `[rank 3] step 200 loss 1.42 mem_gb 43.2 max_seq_len 3200` as the one-line format.

If any of those is fuzzy, re-cover the answers in Steps 2, 4, and 7 and retry from scratch.

## Hand-off

The triage reflex you built here is the one [`exercise-04`](../exercises/exercise-04-oom-and-nccl-debugging-drills.md) asks you to apply on injected failures in your own training script, with a `diagnosis.md` per scenario naming the log line that proved it. The `labs/lab-01` arithmetic is how you quantify an OOM fragment against the chapter-4 memory budget (fragment 1 above); `labs/lab-02` is how you quantify a step-time anomaly against expected throughput (fragment 5 above). When the five-answer triage lands quickly and the escalate-vs-self-fix decision is ready in under a minute, you have the on-call reflex chapter 6 and chapter 7 were trying to install.
