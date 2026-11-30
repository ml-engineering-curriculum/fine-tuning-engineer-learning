# lab-03: Run-Manifest Emission Drill

**Estimated duration:** 40 minutes.
**Companion chapter:** [`06-reproducibility-and-the-training-report.md`](../06-reproducibility-and-the-training-report.md).

## Objective

Write a `build_manifest.py` from scratch that emits a six-section manifest *before* a training run starts, hash a toy dataset, capture the environment, and prove by experiment that any byte change to the dataset flips the hash — so a six-months-later reproduction knows whether it is working against the same inputs. You should leave this lab with a manifest-emission snippet that you can paste into any future `train.py` and know exactly which chapter-6 fields it populates, which it leaves for a post-run script to fill, and which it cannot capture at all.

This lab is **scripted, no training required**. It does not duplicate [`exercise-05`](../exercises/exercise-05-reproducibility-and-training-report.md), which has you produce the manifest *for a real run you already did* and then reproduce that run from the manifest alone — here you build the emission mechanics against a toy dataset and a fake config so the moving parts are isolated.

## Prerequisites

- Python 3.10+ with `pyyaml` installed (`pip install pyyaml`).
- No GPU, no `transformers`, no `trl` required.
- `pip` must be on your `PATH` so the lab can call `pip freeze` in a subprocess.
- You have read chapter 6, especially "The run manifest: what has to be in it" and "Producing the manifest without pain."

## Steps

### Step 1 — Author a toy dataset

Save as `make_toy_dataset.py` and run it once:

```python
import json
from pathlib import Path

ROWS_TRAIN = [
    {"messages": [{"role": "user", "content": "hi"},
                  {"role": "assistant", "content": "hello"}]},
    {"messages": [{"role": "user", "content": "what is 2+2?"},
                  {"role": "assistant", "content": "4"}]},
    {"messages": [{"role": "user", "content": "name a prime"},
                  {"role": "assistant", "content": "7"}]},
]
ROWS_EVAL = [
    {"messages": [{"role": "user", "content": "say thanks"},
                  {"role": "assistant", "content": "thanks!"}]},
]

Path("data").mkdir(exist_ok=True)
with open("data/train.jsonl", "w") as f:
    for row in ROWS_TRAIN:
        f.write(json.dumps(row) + "\n")
with open("data/eval.jsonl", "w") as f:
    for row in ROWS_EVAL:
        f.write(json.dumps(row) + "\n")
print("wrote data/train.jsonl and data/eval.jsonl")
```

**Expected output:**

```
wrote data/train.jsonl and data/eval.jsonl
```

### Step 2 — A fake `SFTConfig`

For this lab you do not need TRL installed. Chapter 6 says the `training` section of the manifest is the frozen output of `trainer.args.to_dict()` (or your `SFTConfig.to_dict()`); the manifest does not care which class produced the dict.

Save as `fake_config.py`:

```python
from dataclasses import dataclass, asdict

@dataclass
class FakeSFTConfig:
    output_dir: str = "./out/first-run"
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2.0e-5
    lr_scheduler_type: str = "cosine"
    warmup_steps: int = 25
    weight_decay: float = 0.0
    max_length: int = 2048
    packing: bool = True
    bf16: bool = True
    seed: int = 42
    data_seed: int = 42
    optim: str = "adamw_torch"

    def to_dict(self):
        return asdict(self)
```

The field names here are the exact ones chapter 3's worked example uses. If a future TRL release renames one, your `trainer.args.to_dict()` will tell you — chapter 6's point about "do not hand-transcribe" is specifically about this drift.

### Step 3 — Write the manifest emitter

This is the load-bearing step. Save as `build_manifest.py`:

```python
import hashlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from fake_config import FakeSFTConfig


def sha256_file(path: str | Path) -> str:
    """Stream-hash a file so the size is not a memory problem."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_rows_jsonl(path: str | Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def pip_freeze() -> list[str]:
    out = subprocess.check_output([sys.executable, "-m", "pip", "freeze"])
    return out.decode().splitlines()


def build_manifest(cfg: FakeSFTConfig,
                   base_model_repo: str,
                   base_model_revision: str,
                   chat_template: str,
                   train_file: str,
                   eval_file: str) -> dict:
    tmpl_sha = hashlib.sha256(chat_template.encode()).hexdigest()
    return {
        "run_id": "sft-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "base_model": {
            "repo": base_model_repo,
            "revision": base_model_revision,
            "precision": "bfloat16",
            "attn_implementation": "flash_attention_2",
        },
        "tokenizer": {
            "repo": base_model_repo,
            "revision": base_model_revision,
            "chat_template_sha256": tmpl_sha,
        },
        "dataset": {
            "source_files": [
                {"path": train_file,
                 "sha256": sha256_file(train_file),
                 "rows": count_rows_jsonl(train_file)},
                {"path": eval_file,
                 "sha256": sha256_file(eval_file),
                 "rows": count_rows_jsonl(eval_file)},
            ],
        },
        "training": cfg.to_dict(),
        "env": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "pip_freeze": pip_freeze(),
        },
        "determinism": {
            "seed": cfg.seed,
            "data_seed": cfg.data_seed,
            "cuda_deterministic": False,          # chapter 6: honest default
            "cudnn_benchmark": True,
            "torch_compile": False,
        },
        "outputs": {
            # populated by a post-run script; leave stubs now
            "final_checkpoint": None,
            "loss_curves": None,
            "training_report_md": None,
        },
    }


if __name__ == "__main__":
    cfg = FakeSFTConfig()
    chat_template = "{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>\n{% endfor %}"
    manifest = build_manifest(
        cfg=cfg,
        base_model_repo="meta-llama/Llama-3.2-1B",
        base_model_revision="9213176726f574b556790deb65791e0c5aa438b6",
        chat_template=chat_template,
        train_file="data/train.jsonl",
        eval_file="data/eval.jsonl",
    )
    out = Path("manifest.yaml")
    out.write_text(yaml.safe_dump(manifest, sort_keys=False))
    print(f"wrote {out}  (size {out.stat().st_size} bytes)")
```

Run it:

```bash
python build_manifest.py
```

**Expected output:**

```
wrote manifest.yaml  (size ~5000 bytes)
```

Open `manifest.yaml` in your editor and verify:

- `base_model.revision` is the pinned hash, not just the repo name (chapter 6: "names are aliases; revisions are what actually resolves").
- `dataset.source_files[].sha256` is a 64-character hex string for each file.
- `training` is the full config dict (not a hand-written subset).
- `env.pip_freeze` is a non-empty list.
- `outputs` is present but with `null` placeholders (chapter 6: a post-run script fills these).

### Step 4 — Verify a hash with the OS tool

Chapter 6's reproducibility story only works if the hashes are the usual SHA-256 — not a custom digest. Cross-check with the OS tool.

```bash
python -c "from build_manifest import sha256_file; print(sha256_file('data/train.jsonl'))"
sha256sum data/train.jsonl    # on macOS use: shasum -a 256 data/train.jsonl
```

**Expected output:** the two commands print the same 64-character hex string. If they do not, your `sha256_file` is doing something different than what a reproduction scientist will do when they check your manifest against the dataset files you handed them.

### Step 5 — Prove the hash catches a single-byte change

This is the point of the drill — a quiet dataset change must not survive the manifest check.

```bash
python build_manifest.py
H_BEFORE=$(python -c "from build_manifest import sha256_file; print(sha256_file('data/train.jsonl'))")

# Mutate the dataset by exactly one byte: change the last "hello" to "hellox".
python -c "
import json
rows = [json.loads(line) for line in open('data/train.jsonl')]
rows[0]['messages'][1]['content'] = 'hellox'
with open('data/train.jsonl', 'w') as f:
    for row in rows:
        f.write(json.dumps(row) + '\n')
"

H_AFTER=$(python -c "from build_manifest import sha256_file; print(sha256_file('data/train.jsonl'))")
echo "before: $H_BEFORE"
echo "after : $H_AFTER"
[ "$H_BEFORE" != "$H_AFTER" ] && echo "OK: hashes differ"
```

**Expected output:** two 64-character hex strings that differ, followed by `OK: hashes differ`. A reproduction run that uses this `manifest.yaml` would read `data/train.jsonl`, hash it, compare to `dataset.source_files[0].sha256`, and *refuse to proceed* — chapter 6's "if a hash mismatches, stop — your dataset is not what you thought it was" invariant holds. If your implementation happily matched the old hash against the new file, revisit `sha256_file`.

Restore the original dataset by re-running Step 1.

### Step 6 — Round-trip the manifest into a reproduction stub

Chapter 6: the manifest must be enough for a fresh environment to re-instantiate the trainer. You cannot run a real training here, but you can *reconstruct* the config object from the manifest and confirm the field values match the ones you emitted.

Save as `reproduce.py`:

```python
import yaml
from pathlib import Path

from fake_config import FakeSFTConfig
from build_manifest import sha256_file

m = yaml.safe_load(Path("manifest.yaml").read_text())

# 1. Dataset round-trip: hash current files, compare to manifest.
for entry in m["dataset"]["source_files"]:
    actual = sha256_file(entry["path"])
    assert actual == entry["sha256"], (
        f"dataset drift: {entry['path']} hash {actual} != manifest {entry['sha256']}"
    )

# 2. Config round-trip: reconstruct FakeSFTConfig and compare.
cfg_in_manifest = m["training"]
cfg_new = FakeSFTConfig(**cfg_in_manifest)
for k, v in cfg_in_manifest.items():
    assert getattr(cfg_new, k) == v, f"config field {k} did not round-trip"

# 3. Base-model revision is pinned (not just the repo alias).
rev = m["base_model"]["revision"]
assert isinstance(rev, str) and len(rev) >= 7, (
    f"base_model.revision is not a commit hash — {rev!r}"
)

# 4. Seeds are set and match determinism section.
assert m["training"]["seed"] == m["determinism"]["seed"]
assert m["training"]["data_seed"] == m["determinism"]["data_seed"]

print("manifest round-trip: OK")
```

**Expected output:**

```
manifest round-trip: OK
```

If any of those four assertions fails, you have found a real manifest bug that would fail chapter 6's reproduction target. The sooner the emitter catches it, the better.

### Step 7 — Spot what the manifest cannot capture

Chapter 6 is honest that seeding gets you "close to reproducible, not bit-identical." Write a short list in a scratchpad answering: for *this* manifest (as written in step 3), what remaining sources of nondeterminism could still cause a reproduction to drift? Then compare to the chapter's enumeration.

**Expected scratchpad answer** (any three are fine):

- CUDA kernel nondeterminism for a given cuDNN algorithm choice — `cuda_deterministic: false` is the honest default and the chapter accepts the resulting drift.
- Multi-GPU dataloader shuffling across more than one worker/replica — `data_seed` alone does not pin the inter-worker interleave.
- FlashAttention 2 / 3 kernel selection on a different hardware revision.
- Different driver / CUDA toolkit minor version resolving a different kernel implementation.
- The chat template or tokenizer file on the Hub being mutated at the pinned revision's *alias* (why the manifest pins by commit hash, not branch).
- Package versions picked by `pip install` from a looser requirements file instead of the exact `requirements.lock` the chapter asks you to ship alongside.

### Step 8 — Fill in the `outputs` section as a post-run would

A post-run script turns the `null` placeholders in `outputs` into real hashes. Simulate this on fake output files:

```bash
mkdir -p outputs/final outputs/logs
echo "dummy weights"       > outputs/final/model.safetensors
echo "dummy tokenizer"     > outputs/final/tokenizer.json
echo '{"step": 1, "loss": 3.42}' > outputs/logs/train.jsonl
echo '{"step": 100, "eval_loss": 0.94}' > outputs/logs/eval.jsonl
python - <<'PY'
import yaml
from pathlib import Path
from build_manifest import sha256_file

m = yaml.safe_load(Path("manifest.yaml").read_text())
m["outputs"] = {
    "final_checkpoint": {
        "path": "outputs/final",
        "weights_sha256": sha256_file("outputs/final/model.safetensors"),
        "tokenizer_sha256": sha256_file("outputs/final/tokenizer.json"),
    },
    "loss_curves": {
        "train_loss_jsonl": "outputs/logs/train.jsonl",
        "eval_loss_jsonl": "outputs/logs/eval.jsonl",
    },
    "training_report_md": "outputs/report.md",   # not written in this lab
}
Path("manifest.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
print("outputs section populated")
PY
```

**Expected output:** `outputs section populated`, and `manifest.yaml` now has real hex hashes in `outputs.final_checkpoint`. Chapter 6: "Any of these hashes changing without a corresponding change in inputs is evidence of a nondeterminism source you have not accounted for" — this is only possible because the post-run step populates them from the files themselves, not by hand.

## Checkpoint

You are done with this lab when you can, without rerunning the scripts:

- Name the six sections chapter 6 requires in the manifest and point at where each one is populated in `build_manifest.py`.
- Explain why pinning `base_model.revision` to a commit hash (not a repo name) is load-bearing — and give one concrete failure mode the pin prevents.
- Explain why `training` must be `trainer.args.to_dict()` (or your `SFTConfig.to_dict()`) rather than a hand-transcribed YAML.
- Explain the "emit before `trainer.train()`" invariant — what do you still have if the run crashes at step 50?
- List at least three sources of nondeterminism the manifest does *not* eliminate, and name the practical reproducibility target the chapter accepts in their presence.

If any of those is fuzzy, re-read the corresponding chapter-6 section and re-run the step that exercises it.

## Hand-off

The emitter you wrote here is the exact scaffolding [`exercise-05`](../exercises/exercise-05-reproducibility-and-training-report.md) asks you to graft onto a real `train.py` — swap `FakeSFTConfig` for your actual `SFTConfig`, populate `base_model.revision` from `model.config._commit_hash`, and the rest of the `build_manifest` call survives unchanged. The exercise also pushes you into chapter 6's second deliverable, the one-page training report; this lab deliberately stops at the manifest so the two pieces can be practiced in isolation first.
