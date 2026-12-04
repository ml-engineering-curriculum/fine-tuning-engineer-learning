# quiz-01: Distributed Fine-Tuning Knowledge Check

**Format:** 12 multiple-choice questions.
**Covers:** chapters 1–7 of `mod-107-distributed-fine-tuning`.
**How to use:** answer every question before scrolling to the key. Each explanation names the chapter it comes from. Distractors are written to sound plausible if you only skimmed — reason from the chapter's underlying rule, not from the surface phrasing.

The questions test whether you can *apply* the module's rules to a decision you would make on a real distributed fine-tuning run, not whether you can recite the chapter's prose.

---

## Questions

### 1. A teammate proposes to run full-parameter SFT on a 13B base using DDP across 8× A100 80 GB because "DDP is the simplest distributed setup." Chapter 1's ZeRO memory table tells you this won't work before you launch it. Which option matches the chapter's reasoning?

- A. DDP works fine; the teammate's plan is correct. 8× A100 80 GB is 640 GB of GPU memory total, which is plenty for a 13B.
- B. DDP replicates the full training state on every rank: ~2N weights + ~2N gradients + ~12N optimizer state in mixed-precision AdamW, which is ~16N bytes per rank. For N=13B that is ~208 GB *per GPU* — well over the 80 GB card. ZeRO-1 shards optimizer state to ~4N/P + 4N per rank (~68 GB on 8 ranks — still doesn't fit); ZeRO-2 adds gradient sharding (~30 GB per rank); ZeRO-3 / FSDP FULL_SHARD shards parameters as well (~26 GB per rank). For a 13B full-FT on 8× 80 GB, ZeRO-2 is the first stage that fits and ZeRO-3 is the comfortable default once you add activations and buffers.
- C. DDP works as long as you enable BF16 mixed precision, which halves the memory requirement to ~8N bytes per rank (~104 GB) — still tight but workable with gradient checkpointing.
- D. DDP works with a sufficiently large micro-batch, since larger batches amortize optimizer state better.

### 2. You are choosing between FSDP and DeepSpeed for a new 34B full-parameter SFT project. Your team has a 2-node × 8× H100 cluster with 400 Gbps InfiniBand between nodes, no NVMe on the training hosts, and the team has previously run only FSDP. The run has to fit within a one-week deadline. Which decision and reasoning best matches the chapter 3 compatibility table and chapter 7's handoff rule?

- A. Pick DeepSpeed. ZeRO-Infinity's NVMe offload is the right tool for a 34B, even though the hosts don't have local NVMe.
- B. Pick whichever framework has the lower published MFU on your exact model. The decision is entirely a throughput question.
- C. Pick FSDP with `HYBRID_SHARD` — chapter 2 identifies HYBRID_SHARD (intra-node FULL_SHARD + inter-node DDP) as the right multi-node choice when the inter-node link is slower than NVLink/NVSwitch, which it almost always is, and chapter 3's table lists FSDP as the preferred path for "multi-node with slow inter-node link." The clinching reason from chapters 3 and 7 is the "whichever your team already runs" rule: switching frameworks mid-project costs about a week of debugging that could have gone into data or evaluation — and a week is exactly your deadline.
- D. Pick DeepSpeed ZeRO-3 across all 16 GPUs with no HYBRID_SHARD equivalent; the all-gather-per-layer cost over 400 Gbps IB is negligible.

### 3. Your Accelerate FSDP config for a Llama-3.1-8B run sets `fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP` and `fsdp_transformer_layer_cls_to_wrap: MistralDecoderLayer`. The model loads without errors but the first forward pass OOMs on an 80 GB card at a batch size that chapter 4's budget predicts should comfortably fit. Chapter 2 names the specific failure pattern this matches. What happened?

- A. `TRANSFORMER_BASED_WRAP` is not compatible with Llama; use `SIZE_BASED_WRAP` instead.
- B. The class name in `fsdp_transformer_layer_cls_to_wrap` is wrong for a Llama model — Llama's decoder-block class is `LlamaDecoderLayer`, not `MistralDecoderLayer`. Chapter 2 is explicit that when the wrap class doesn't match the model's actual block class, "FSDP either silently degrades to whole-model wrapping (bad) or errors out on init." The silent degradation path is what you hit: FSDP treats the entire model as one giant FSDP unit, which defeats sharding granularity — the all-gather materializes *all* parameters at once rather than one block at a time, so peak memory looks like the DDP shape rather than the FSDP shape. The fix is `type(model.model.layers[0]).__name__` on the actual model to get the correct class name.
- C. `TRANSFORMER_BASED_WRAP` requires FSDP2; downgrade to FSDP1 or upgrade PyTorch.
- D. BF16 mixed precision is incompatible with transformer-based wrapping; switch to FP32.

### 4. You add LoRA (`peft`, rank 32) to a 70B base and launch under FSDP `FULL_SHARD`. The run crashes at init with a cryptic error about parameter group ordering. A teammate suggests setting `fsdp_use_orig_params: false` "to simplify the parameter layout." Chapter 2 names why this is wrong. Which option matches?

- A. `use_orig_params: false` is the modern default; setting it `true` is deprecated.
- B. The teammate is right — flattening into a single tensor is simpler and fixes the crash.
- C. **`use_orig_params: true` is essentially mandatory for LoRA + FSDP.** Chapter 2's "LoRA / PEFT under FSDP" section is direct: "with `false`, FSDP's flattening interacts badly with the mixed frozen/trainable groups." LoRA sets `requires_grad=False` on the base weights and `True` only on the adapter parameters; `use_orig_params: false` flattens every parameter into one tensor and the mixed frozen/trainable layout cannot be expressed cleanly inside that single flat tensor. Chapter 2 also adds two paired rules: wrap the transformer block, *not* the adapter (a separate wrap policy for `LoraLayer` oversplits), and save the adapter with `model.save_pretrained("adapter/")` so you ship hundreds of MB of adapter weights rather than a sharded dump of the full 70B. The fix to the original crash is to set `use_orig_params: true`, not `false`.
- D. LoRA doesn't compose with FSDP at all; drop to DDP.

### 5. On an 8× A100 80 GB box, your 13B full-FT run under DeepSpeed ZeRO-3 OOMs with ~2 GB of free GPU memory per rank at the first `optimizer.step()`. The host has 512 GB RAM. Chapter 3's offload decision tree gives a specific first move, with a specific trade-off to acknowledge. Which option matches?

- A. Enable `offload_param.device: "cpu"` immediately — more offload is always better and cheaper than reconfiguring.
- B. Enable `offload_optimizer.device: "cpu"` only (not `offload_param`). Chapter 3's "Rule of thumb" is explicit: "try `offload_optimizer` first; only add `offload_param` if it doesn't fit." Optimizer offload frees ~12N/P of GPU memory per rank by moving FP32 master weights, momentum, and variance to CPU pinned memory (DeepSpeedCPUAdam does the step on CPU), at a 10–30% throughput cost. Parameter offload adds another freeing but hurts throughput 2–5×, which is "survival mode, not a performance mode." Your host has 512 GB — plenty for the ~156 GB AdamW state of a 13B — so optimizer offload is the cheap, right first lever. Reach for `offload_param` only if optimizer offload still doesn't fit; consider more GPUs before either.
- C. Switch to FSDP `SHARD_GRAD_OP` (ZeRO-2 equivalent). ZeRO-2 is always cheaper than ZeRO-3 and will fix the OOM.
- D. Enable NVMe offload with `ZeRO-Infinity` — you have 512 GB host RAM but NVMe is the fastest tier for mid-sized models.

### 6. A new hire profiles a 7B SFT run on 8× A100 and reports "MFU is 85% — we're well above chapter 5's expected range, so no further tuning is needed." The run uses BF16 mixed precision, activation checkpointing on, FA2 on. Chapter 5's "What a bad number usually means" table flags exactly this pattern. What is the most likely explanation?

- A. The number is correct and the config is well-tuned; ship it.
- B. 85% MFU is excellent for QLoRA runs specifically; the new hire probably ran QLoRA.
- C. Activation checkpointing makes MFU *higher* (not lower), because the extra forward pass does more FLOPs than the baseline `6 · N` per token.
- D. Chapter 5 says MFU above ~75% warrants a double-check of the arithmetic because it's a common place to miscount. Two usual errors: (i) using the sparsity-inclusive peak FLOPS number from the datasheet for a run that doesn't actually use structured sparsity (inflates the denominator in the wrong direction, so the reported ratio is larger than reality), or (ii) conflating MFU with HFU — with activation checkpointing on, the hardware does ~8·N FLOPs per token (recompute forward); if you use `8·N` in the numerator but still report "MFU," you've computed HFU and relabeled it. A third footgun is using total-tokens-across-all-GPUs in the per-GPU denominator by accident. Chapter 5: "Verify twice. Either you found a very well-tuned config or you're miscounting somewhere." Recompute with the dense-BF16 peak and `6·N` before claiming the number.

### 7. On a Hopper H100 cluster you want to enable FP8 mixed precision for a 13B SFT run. A teammate proposes to simply set `mixed_precision: fp8` in the Accelerate YAML, matching the `bf16` pattern. Chapter 4 flags why this does not work. Which option matches?

- A. FP8 is a YAML flag in Accelerate like `bf16`; the teammate's proposal is correct.
- B. FP8 is not a drop-in Accelerate/FSDP config option. Chapter 4 is explicit: you enable FP8 by using NVIDIA's Transformer Engine library (`transformer_engine.pytorch`), which replaces specific modules — `te.Linear`, `te.LayerNormLinear`, `te.MultiheadAttention` — with FP8-aware equivalents that handle the E4M3 (forward: activations/weights, higher precision) and E5M2 (backward: gradients, wider range) formats and the scaling/calibration between them. Some stacks (NeMo, Megatron-LM) integrate TE transparently; the Hugging Face path is "emerging but not fully turnkey" as the chapter is written, so verify current `transformers` + Accelerate FP8 support before committing. On Ampere (A100) or older cards, FP8 is not available at all — the trade-off calculation only applies on Hopper+.
- C. FP8 requires FP16 as a fallback, so you must set both `fp8: true` and `fp16: true` together.
- D. FP8 is only for inference, not training; the teammate confused inference quantization with training mixed precision.

### 8. Your 8B SFT run at sequence length 8192 and `b=4` is OOMing on 80 GB cards. Your profiler trace shows attention kernels named `aten::native_scaled_dot_product_attention` and the OOM message cites a ~17 GB allocation failure during forward. Chapter 4 points at exactly one lever first. Which option matches?

- A. The failure is optimizer state; bump from ZeRO-2 to ZeRO-3.
- B. Add CPU offload for parameters; activation memory can't be reduced otherwise.
- C. The failure is the attention-scores activation. Chapter 4 derives the `2 · b · a · s²` attention-scores term that dominates at long sequence lengths: at `b=4, a=32, s=8192`, that term is ~17 GB per layer in BF16 — exactly the ~17 GB failing allocation, and exactly the `s²` fingerprint. The chapter-4 fix is **FlashAttention-2 (or FA3 on Hopper)**: FA removes the `O(s²)` term entirely by computing attention block-wise in on-chip SRAM, so attention memory drops to `O(b · s · h)`. Enable via `attn_implementation="flash_attention_2"` in `from_pretrained`. The kernel name in the trace confirms FA is not active; without it, chapter 4's budget for long sequences simply does not fit. Everything else (checkpointing, offload, more sharding) is a downstream lever.
- D. Reduce micro-batch to 1 and run with gradient accumulation of 32.

### 9. You run your training job with `NCCL_DEBUG=INFO` and `TORCH_DISTRIBUTED_DEBUG=DETAIL` set. The job stops making progress at step 50. `nvidia-smi` shows processes resident with allocated memory but GPU utilization dropped to 0, and no new log lines. Chapter 6 names the specific family and the specific tool that disambiguates it. Which option matches?

- A. The job has hit a numerical NaN; restart from the last checkpoint.
- B. One rank crashed with an OOM — just increase the `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC`.
- C. This is chapter 6's **"silent hang"** family — the worst of the three NCCL failure families because there is no error to read. The disambiguating tool is **`py-spy dump --pid <pid>` on every rank at the same wall-clock moment**, then comparing stacks. If every rank's top frame is inside `_wait_for_completion` in `torch/distributed/distributed_c10d.py`, you have a genuine NCCL hang (some rank is missing from the collective — usually one rank crashed silently or never entered the collective). If stacks diverge (rank 3 is in the barrier, rank 5 is in a different Python frame), you have **code-path divergence**: some ranks called a collective that others did not. Chapter 6's prescriptive fix pattern — "collectives are contracts every rank enters, or none does" — tells you the right remediation. Also: setting `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC` shorter during debug promotes silent hangs to loud, rank-attributed timeouts.
- D. The symptom is a NIC driver issue; reboot the node.

### 10. You are drafting a 2-node × 8× H100 cluster config for a 70B full-parameter SFT. You set `fsdp_sharding_strategy: FULL_SHARD` across all 16 GPUs because "FULL_SHARD gives the smallest per-rank footprint." Your platform teammate pushes back. Chapters 2 and 7 both name why FULL_SHARD across the inter-node link is the wrong first move. Which option matches?

- A. The teammate is wrong; FULL_SHARD is always the best choice at every scale.
- B. FULL_SHARD across the inter-node link puts a 2N-byte parameter all-gather on *every* forward pass of every layer and another on backward — across the InfiniBand fabric, not NVLink. Chapter 5's bandwidth table makes the ratio concrete: NVSwitch intra-node is ~900 GB/s while even 400 Gbps NDR InfiniBand is ~50 GB/s per link — a ~18× gap. Chapter 2's `HYBRID_SHARD` is the right answer: **FULL_SHARD within each node, DDP across nodes**. Intra-node all-gathers stay on NVSwitch (fast); only the final gradient reduction crosses the inter-node fabric (cheap). Chapter 7 restates this as the multi-node default: "Choose HYBRID_SHARD over FULL_SHARD. Intra-node all-gather stays fast (NVLink); inter-node degrades to DDP-style all-reduce, which is much cheaper on slow links." The per-rank memory cost is higher than full-16-way FULL_SHARD, but for a 70B on 16× 80 GB that is a non-binding trade.
- C. Switch to DeepSpeed; FSDP can't do multi-node.
- D. Use `NO_SHARD` to avoid inter-node communication entirely.

### 11. Your run completes but step times vary wildly: some steps take 4 seconds and some take 12 seconds. `nvidia-smi dmon` shows per-GPU utilization dropping unevenly (some ranks are idle at the sync point for seconds while one rank is still computing). You are using a plain `DataLoader` with a `collate_fn` that left-pads to the longest sequence in the batch, on an SFT mix with sequences ranging from 256 to 4096 tokens. Chapter 6 names this exact pattern. What's happening, and what is chapter 6's primary fix category?

- A. The variance is thermal throttling on one GPU; escalate to the platform team.
- B. Gradient accumulation is misconfigured; normalize the number of forward passes per step.
- C. This is **load imbalance from variable sequence length**. Within a sharded-DP setup, activations don't shard across the DP dimension — each rank holds activations for its own micro-batch — so the rank whose batch happens to contain the longest sequence takes the longest on both forward and backward. The other ranks finish early and idle at the next collective. Chapter 6's fixes, named in order: **length-bucketed sampling** (batches of similar length; `LengthGroupedSampler` in HF), **sequence packing** (concatenate short sequences into fixed-length examples with a cross-sequence attention mask — `SFTTrainer(packing=True)` is the TRL knob and the standard choice for large-scale SFT), or **pad-to-multiple** fixed-length padding (simplest but wastes compute). Note that bumping ZeRO stage or adding offload does *not* fix this — activation memory and compute per rank are not sharded by the DP strategy; the fix lives in the data pipeline.
- D. Some sequences contain tokens that trigger slow kernel paths in the tokenizer; retokenize offline.

### 12. A fine-tuning engineer on your team spent two days hand-tuning `NCCL_IB_HCA`, `NCCL_TOPO_FILE`, and `NCCL_SOCKET_IFNAME` to make inter-node communication "work at all" on a new cluster. They argue this is now the shared pattern the team should use. Chapter 7's handoff section flags this exact situation. Which option matches the chapter's prescribed response?

- A. Document the NCCL variables as an officially supported fine-tuning-engineer artifact; own the NCCL config going forward.
- B. Chapter 7 is unambiguous that **fighting with NCCL environment variables to make the fabric work is a red flag, not an ask**. The exact quote: "Tuning NCCL environment variables to make the fabric work. The platform team should provide a working NCCL configuration; if you're fighting with it, that's a platform gap." Doing it yourself means either (a) the `training-pipeline-engineer` / platform team is under-invested and needs to be told so, or (b) you're accidentally becoming a training-pipeline-engineer and duplicating work. Chapter 7 also names related red flags — writing systemd units, reverse-engineering Slurm prolog scripts, diagnosing hardware faults, negotiating cluster capacity — and gives a seven-question kickoff conversation (cluster shape, container image, storage, scheduler, monitoring, preemption, multi-node fabric health check) to structure the escalation. The right response: file the two-day tuning work as an escalation to the platform team along with the specific NCCL variables that mattered, and treat a working `torchrun` / `accelerate launch` template as a platform deliverable.
- C. The NCCL tuning is production-critical; promote the fine-tuning engineer to the platform team retroactively.
- D. NCCL variables are inherently per-job and have to be tuned each run; the team's situation is normal.

---

## Answer key

1. **B.** Chapter 1's memory table shows the baseline (DDP) per-rank footprint is `2N + 2N + 12N = 16N` bytes under AdamW mixed precision; chapter 1's worked 7B example at P=8 (`16N = 112 GB`, ZeRO-1 ~29 GB, ZeRO-2 ~15.5 GB, ZeRO-3 ~14 GB) scales directly to the 13B case. BF16 does not halve DDP (C) — the `12N` is already in FP32 by design (optimizer state) and the table accounts for that; micro-batch size (D) does not change the per-rank state replication at all.

2. **C.** Chapter 3's FSDP-vs-DeepSpeed table explicitly recommends FSDP for "multi-node with slow inter-node link" (because `HYBRID_SHARD` is the specific answer) and FSDP for "PyTorch-native profiling / debugging." Chapter 7's kickoff and chapter 3's table both close with "use whichever your team already runs" and chapter 3 adds "switching frameworks mid-project costs a week of debugging that could have gone into data or evaluation." NVMe offload (A) is for models that don't fit even in host RAM — a 34B does; (D) ignores the chapter-1 and chapter-2 argument that `HYBRID_SHARD` is nearly always the right multi-node choice.

3. **B.** Chapter 2's "Auto-wrap policy" section is explicit: "If you get `fsdp_transformer_layer_cls_to_wrap` wrong ... FSDP either silently degrades to whole-model wrapping (bad) or errors out on init." The class-name-is-architecture-specific rule is why chapter 2's "Common failure at first launch" lists `ValueError: transformer_layer_cls_to_wrap ... not found` as the first canonical failure, and the diagnostic one-liner (`type(model.model.layers[0]).__name__`) is given explicitly.

4. **C.** Chapter 2's "LoRA / PEFT under FSDP" section opens with "`use_orig_params: true` is essentially mandatory" and gives the mechanism (flattening interacts badly with mixed frozen/trainable groups). The rest of the LoRA + FSDP recipe (wrap the transformer block not the adapter; save the adapter separately) is in the same section. Chapter 2's "`use_orig_params` and its consequences" treats `true` as the default for recent versions; `false` is the legacy mode.

5. **B.** Chapter 3's "Adding CPU offload — ZeRO-Offload" lists the trade-offs by line: optimizer-only offload is "10–30% throughput hit for a substantial memory saving"; optimizer+parameter offload is "2–5× throughput hit vs no-offload," labeled "the survival mode." The rule of thumb at the end of the section — "try `offload_optimizer` first; only add `offload_param` if it doesn't fit; consider whether you can just get more GPUs before either" — is directly prescriptive. (A) skips the cheaper lever; (C) is wrong because ZeRO-3 fits the model and ZeRO-2 would not — the 13B's parameter footprint alone is why ZeRO-3 was chosen; (D) misapplies NVMe offload (chapter 3: "Not the same as CPU offload. If the model fits in CPU RAM, stay there.").

6. **D.** Chapter 5's "What a bad number usually means" table flags >75% MFU with "Verify twice. Either you found a very well-tuned config or you're miscounting somewhere." Chapter 5's "MFU vs HFU" section enumerates the sparsity-inclusive-peak and HFU-vs-MFU conflation errors specifically; chapter 5's "Computing tokens per second per GPU" section flags the total-vs-per-GPU confusion. HFU is higher than MFU with activation checkpointing (C is backwards about which is higher but misses that the point is *you have to say which number you reported*).

7. **B.** Chapter 4's "FP8 (Hopper, via Transformer Engine)" section is explicit: "FP8 is **not** a drop-in config flag. You enable it by using NVIDIA's Transformer Engine library ... which provides replacement modules (`te.Linear`, `te.LayerNormLinear`, `te.MultiheadAttention`) that internally quantize inputs to FP8." The E4M3 (forward) and E5M2 (backward) split, the Micikevicius 2022 scaling-factor concern, and the "emerging but not fully turnkey" state of HF support are all in the same section. The chapter's recommendation: "enable FP8 if your hardware is Hopper+ and your framework supports it out of the box; otherwise stay on BF16."

8. **C.** Chapter 4's activation-memory formula (`L · (34 · b · s · h + 2 · b · a · s²)`) gives the `s²` attention-scores term exactly, and chapter 4's "FlashAttention-2 and FlashAttention-3" section states the memory consequence directly: "the `2 · b · a · s²` activation term disappears. Attention becomes `O(b · s · h)`." The kernel name in the profiler (`aten::native_scaled_dot_product_attention` rather than `flash_attn_fwd` / `flash_attn_bwd`) is the chapter-5 diagnostic that FA2 is not active. The chapter-4 recommended-recipe step 4 lists enabling FA2 before reaching for offload or more sharding.

9. **C.** Chapter 6's "Silent hang" subsection names this family by name and gives the exact `py-spy dump --pid <pid>` procedure, the "compare stacks" protocol, and the two disambiguating outcomes (all-in-NCCL-wait → missing rank; stacks diverge → code-path divergence). The paired `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC` hint for debugging ("upgrades silent hangs to explicit timeouts") is in the same subsection; chapter 6 lists `py-spy` as "the missing debugger" and chapter 6's structured-logging guidance pairs with it.

10. **B.** Chapter 2's `HYBRID_SHARD` definition — "FULL_SHARD within a node, DDP across nodes" — plus the rationale ("Cuts inter-node all-gather traffic (which is slow over Ethernet / InfiniBand) at the cost of higher per-node memory") is exactly this call. Chapter 5's bandwidth table is the quantitative version. Chapter 7's multi-node considerations section opens with "Choose HYBRID_SHARD over FULL_SHARD."

11. **C.** Chapter 6's "Load imbalance under variable-length sequences" section names the mechanism directly ("the rank with the long sequence takes longer per step") and lists the three fixes in order: length-bucketed sampling, sequence packing, pad-to-multiple. Chapter 6 also explicitly notes that bumping ZeRO stage or adding offload does not help load imbalance of this shape — "activations don't shard across DP ranks." (Chapter 4's "Activation memory does not shrink with more DP ranks" is the paired observation.)

12. **B.** Chapter 7's "Escalations that are red flags, not asks" opens with exactly this case: "Tuning NCCL environment variables to make the fabric work. The platform team should provide a working NCCL configuration; if you're fighting with it, that's a platform gap." Chapter 7's seven-question kickoff conversation (cluster shape, container image, storage, scheduler, monitoring, preemption, multi-node fabric health check) is the structured escalation. Chapter 6's "When to stop debugging and escalate" lists the mirror case ("Inter-node connectivity works from the shell but NCCL init hangs ... Escalate").

---

## If you missed several

- Questions 1–2 missed: re-read [`01-parallelism-landscape.md`](../01-parallelism-landscape.md), especially the ZeRO memory table ("How ZeRO actually saves memory") and the FSDP-vs-DeepSpeed first-pass decision rule.
- Questions 3–4 missed: re-read [`02-accelerate-and-fsdp.md`](../02-accelerate-and-fsdp.md), especially "Auto-wrap policy," "`use_orig_params` and its consequences," and "LoRA / PEFT under FSDP," then revisit [`exercise-01`](../exercises/exercise-01-accelerate-fsdp-launch-on-2-to-8-gpus.md).
- Question 5 missed: re-read [`03-deepspeed-zero-and-offload.md`](../03-deepspeed-zero-and-offload.md), especially "Adding CPU offload — ZeRO-Offload" and "NVMe offload — ZeRO-Infinity," then revisit [`exercise-02`](../exercises/exercise-02-deepspeed-zero-3-with-offload.md).
- Questions 6–8 missed: re-read [`04-memory-mixed-precision-and-checkpointing.md`](../04-memory-mixed-precision-and-checkpointing.md) ("Activation memory," "FlashAttention-2 and FlashAttention-3," "FP8") and [`05-throughput-mfu-and-profiling.md`](../05-throughput-mfu-and-profiling.md) ("The MFU formula," "MFU vs HFU," "What a bad number usually means"), then revisit [`exercise-03`](../exercises/exercise-03-throughput-and-mfu-profiling.md).
- Questions 9 and 11 missed: re-read [`06-oom-nccl-and-load-imbalance.md`](../06-oom-nccl-and-load-imbalance.md), especially "NCCL failure modes and their signatures," "Silent hang," and "Load imbalance," then revisit [`exercise-04`](../exercises/exercise-04-oom-and-nccl-debugging-drills.md).
- Questions 10 and 12 missed: re-read [`07-cluster-sizing-and-handoff.md`](../07-cluster-sizing-and-handoff.md), especially "Multi-node considerations," "Where fine-tuning ends and `training-pipeline-engineer` picks up," and "Escalations that are red flags, not asks."
