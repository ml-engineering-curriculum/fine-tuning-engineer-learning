# Quizzes for mod-107-distributed-fine-tuning (Distributed Fine-Tuning at the Operator Altitude)

Knowledge checks that test whether you can *apply* the module's rules to a decision you'd make on a real distributed fine-tuning run, not whether you can recite the chapter's prose. Each question has a chapter-anchored explanation in the answer key.

- [`quiz-01-distributed-fine-tuning-knowledge-check.md`](quiz-01-distributed-fine-tuning-knowledge-check.md) — 12 multiple-choice questions covering chapters 1–7: the parallelism landscape and ZeRO memory table, Accelerate + FSDP configuration (sharding strategy, auto-wrap, `use_orig_params`, LoRA + FSDP), DeepSpeed ZeRO stages and the offload decision tree, BF16 / FP8 and FlashAttention, MFU vs HFU and the arithmetic footguns, the NCCL failure families and the silent-hang / load-imbalance playbooks, and the chapter-7 handoff boundary with `training-pipeline-engineer`.
