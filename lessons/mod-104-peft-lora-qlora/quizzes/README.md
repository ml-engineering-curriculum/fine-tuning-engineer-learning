# Quizzes for mod-104-peft-lora-qlora (Parameter-Efficient Fine-Tuning: LoRA, QLoRA, and Friends)

Knowledge checks for the lecture chapters. Each quiz is multiple-choice with an answer key at the bottom; every explanation cites the chapter the question is drawn from.

- [`quiz-01-peft-lora-qlora-knowledge-check.md`](quiz-01-peft-lora-qlora-knowledge-check.md) — 12 multiple-choice questions covering chapters 1–5: LoRA math and the `r` / `alpha` / target-module knobs, QLoRA's three stacked techniques (NF4, double quantization, paged optimizers), merging and multi-adapter serving (including `add_weighted_adapter` semantics and adapter / base revision drift), where IA³ and prompt tuning fit in the PEFT decision matrix, and the three adapter-specific failure modes (rank collapse, target-module mis-selection, alpha mis-scaling).
