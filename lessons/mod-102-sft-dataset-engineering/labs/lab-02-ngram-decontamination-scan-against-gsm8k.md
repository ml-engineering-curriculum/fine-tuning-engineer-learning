# lab-02: N-gram Decontamination Scan Against GSM8K

**Estimated duration:** 50 minutes.
**Companion chapter:** [`03-eval-decontamination.md`](../03-eval-decontamination.md).

## Objective

Produce a working word n-gram overlap decontamination scan of a tiny *authored* SFT set against a real eval — GSM8K `test` — and watch each row's status change as you move between the chapter's two published thresholds (`n = 13` strict, `n = 8` conservative-catch). You should leave this lab able to read any decontamination report and tell a teammate exactly what "8 n-grams of 13 matched" means — including which failure modes it does not catch.

This lab is **scripted, single-eval, single-threshold-pair**. It does not duplicate [`exercise-02`](../exercises/exercise-02-eval-set-decontamination.md), which builds the full four-eval pipeline with hand-labeled false-positive rates and an embedding-similarity backstop — here you are building the n-gram scan muscle on one eval against rows whose contamination you already know.

## Prerequisites

- Python 3.10+.
- `pip install datasets`.
- HF Hub access (no license acknowledgement needed for `gsm8k`).
- You have read chapter 3, especially "The n-gram overlap recipe" and "Where n-gram overlap fails."

## Steps

### Step 1 — Download GSM8K test and inspect the shape

```python
from datasets import load_dataset

gsm = load_dataset("gsm8k", "main", split="test")
print("items:", len(gsm))
print("fields:", gsm.column_names)
print("--- example 0 ---")
print("Q:", gsm[0]["question"])
print("A:", gsm[0]["answer"][:200], "...")
```

**Expected output:** `len(gsm) == 1319`, fields are `["question", "answer"]`, and the first example is a short word problem whose `answer` field contains the step-by-step solution ending in a `####  <number>` line. The chapter targets the `question` text for the contamination scan; the `answer` (step-by-step solution) is a *separate* leak surface and is called out as such in exercise 02.

### Step 2 — Build the eval n-gram set at two sizes

Normalize once, then build two shingle sets — one for the strict `n = 13` pass and one for the conservative `n = 8` pass.

```python
def normalize(text: str) -> str:
    return " ".join(text.lower().split())

def word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    toks = normalize(text).split()
    return {tuple(toks[i:i+n]) for i in range(len(toks) - n + 1)}

eval_13: set[tuple[str, ...]] = set()
eval_8:  set[tuple[str, ...]] = set()
for item in gsm:
    eval_13 |= word_ngrams(item["question"], n=13)
    eval_8  |= word_ngrams(item["question"], n=8)

print(f"GSM8K n=13 grams: {len(eval_13):,}")
print(f"GSM8K n=8  grams: {len(eval_8):,}")
```

**Expected output:** `n=8` produces substantially more shingles than `n=13` (a sentence of length `L` contributes `max(0, L - n + 1)` grams, and most GSM8K questions sit in the 40–80-word range). Write both numbers down; they are the size of the sets your training rows will be intersected against.

### Step 3 — Author four SFT rows with known contamination status

The point is to construct rows whose status you *know*, so you can tell whether your scanner is doing the right thing.

```python
# Pull one real GSM8K question to use for the obvious leak.
leak_question = gsm[0]["question"]

row_verbatim = {
    "id": "toy-01",
    "prompt": leak_question,                        # byte-identical leak
    "response": "Let me solve this step by step...",
}

row_paraphrase = {
    "id": "toy-02",
    # Same math, aggressively reworded. Should NOT hit n=13 but may hit n=8.
    "prompt": (
        "Rephrased word problem: " + leak_question
        .replace("Janet", "Alice").replace("she", "the farmer")
        .replace("ducks", "chickens")
    ),
    "response": "Here is the answer.",
}

row_partial_quote = {
    "id": "toy-03",
    # Response contains a substring of the eval question — the chapter warns to
    # scan BOTH prompt and response.
    "prompt": "Make up a math problem about a farm.",
    "response": (
        "Sure. Here is one: " + " ".join(leak_question.split()[:20])
    ),
}

row_clean = {
    "id": "toy-04",
    "prompt": "Write a haiku about autumn.",
    "response": "Red leaves spiral down / cold wind through the empty branch / autumn's quiet song.",
}

toy_rows = [row_verbatim, row_paraphrase, row_partial_quote, row_clean]
```

Write down, per row, your expected verdict at each threshold *before* running the scanner:

| Row | Expected n=13 | Expected n=8 |
|---|---|---|
| `toy-01` (verbatim) | flagged | flagged |
| `toy-02` (paraphrase) | clean | possibly flagged |
| `toy-03` (partial quote in response) | flagged | flagged |
| `toy-04` (clean) | clean | clean |

### Step 4 — Scan with both thresholds

```python
def scan_row(row, eval_grams, n):
    """Return (count_overlap, total_grams_in_row)."""
    grams = word_ngrams(row["prompt"] + " " + row["response"], n)
    if not grams:
        return 0, 0
    return len(grams & eval_grams), len(grams)

for row in toy_rows:
    k13, t13 = scan_row(row, eval_13, 13)
    k8,  t8  = scan_row(row, eval_8,  8)
    frac8 = (k8 / t8) if t8 else 0.0
    verdict13 = "FLAG" if k13 > 0 else "clean"       # any 13-gram overlap flags
    verdict8  = "FLAG" if frac8 >= 0.01 else "clean" # chapter's ≥1% threshold
    print(f"{row['id']}  "
          f"n=13: {verdict13} ({k13}/{t13})  "
          f"n=8: {verdict8} ({k8}/{t8}, frac={frac8:.3f})")
```

**Expected output (interpretation):**

- `toy-01`: both n=13 and n=8 flag; `n=13` overlap count is large because the whole prompt is in the eval set.
- `toy-02`: `n=13` is clean (long contiguous spans were broken by your edits); `n=8` may or may not flag depending on how many 8-grams survived your paraphrase. This is exactly the chapter's "paraphrasing" failure mode for n-gram overlap.
- `toy-03`: both flag. The chapter's rule "scan both prompt and response" is what makes `toy-03` visible — if you had scanned only the prompt, this row would have slipped through with "Make up a math problem about a farm" as its only text.
- `toy-04`: clean at both thresholds.

If any row's verdict differs from your Step 3 prediction, read the mismatched row's shingle intersection by hand — that is the failure mode made concrete.

### Step 5 — Report the top-3 matching eval items per flagged row

A production decontamination report must show the evaluator *which* eval items a flag was triggered by, so false positives can be hand-checked. Chapter 3 names this as a required report section.

```python
# Build an index from each eval n-gram to the GSM8K item IDs it belongs to,
# but only for n=13 so the structure is small enough to carry around.
from collections import defaultdict

eval_13_to_items = defaultdict(set)
for i, item in enumerate(gsm):
    for g in word_ngrams(item["question"], 13):
        eval_13_to_items[g].add(i)

def top_matches(row, k=3):
    grams = word_ngrams(row["prompt"] + " " + row["response"], 13)
    counts = defaultdict(int)
    for g in grams:
        for item_id in eval_13_to_items.get(g, ()):
            counts[item_id] += 1
    return sorted(counts.items(), key=lambda kv: -kv[1])[:k]

for row in toy_rows:
    matches = top_matches(row)
    print(f"{row['id']}  top matches: {matches}")
```

**Expected output:** `toy-01` and `toy-03` report `gsm[0]` as their top match with a high count; `toy-02` and `toy-04` report an empty list. This is the shape of the per-flagged-row evidence the chapter's report section requires.

### Step 6 — Observe the chapter's "paraphrasing" failure mode explicitly

Take the paraphrase row and lower `n` until it starts flagging.

```python
for n in (13, 10, 8, 6, 4):
    row_ngrams = word_ngrams(row_paraphrase["prompt"] + " " + row_paraphrase["response"], n)
    eval_ngrams = set()
    for item in gsm:
        eval_ngrams |= word_ngrams(item["question"], n)
    overlap = len(row_ngrams & eval_ngrams)
    total = len(row_ngrams)
    print(f"n={n:>2}: overlap={overlap:>4}/{total:>4}  "
          f"frac={overlap/max(1,total):.3f}")
```

**Expected output:** overlap monotonically increases as `n` drops. Somewhere around `n = 4–6` the paraphrase hits meaningful overlap, but that same `n` also produces massive false positives against every row in the universe (every 4-gram of English boilerplate is in the eval set). This is exactly why the chapter says "run n-gram at two sizes (8 and 13), run embedding similarity for short evals (MT-Bench, GSM8K)" rather than "just use a smaller n." Lowering `n` alone does not rescue the paraphrase case without destroying precision.

### Step 7 — Write the `decontam` field back onto surviving rows

Chapter 3 is explicit: the final `decontam` field must be written onto every surviving training row, matching the schema in chapter 1.

```python
import json

for row in toy_rows:
    k13, _ = scan_row(row, eval_13, 13)
    k8, t8 = scan_row(row, eval_8, 8)
    frac8 = (k8 / t8) if t8 else 0.0
    if k13 > 0:
        status = "flagged_ngram_13"
    elif frac8 >= 0.01:
        status = "flagged_ngram_8"
    else:
        status = "clean"
    row["decontam"] = {"mmlu": "not_run", "humaneval": "not_run",
                       "gsm8k": status, "mtbench": "not_run"}
    print(json.dumps({"id": row["id"], "decontam": row["decontam"]}))
```

**Expected output:** `toy-01` and `toy-03` have `gsm8k: "flagged_ngram_13"`; `toy-02` has `gsm8k: "clean"` (or `flagged_ngram_8` depending on your paraphrase strength); `toy-04` has `gsm8k: "clean"`. This is the format exercise 02 writes out at scale across all four evals.

## Checkpoint

You are done with this lab when you can state, without rerunning the scripts:

- Approximately how many `n = 13` grams GSM8K's `test` split produces (from step 2), and why `n = 8` produces substantially more.
- The chapter's "any overlap flags" rule for `n = 13` and the "≥1% of row grams" rule for `n = 8`, and why both rules make sense given random-collision probabilities on each shingle size.
- Why scanning *both* prompt and response catches `toy-03`, and what you would miss if you only scanned the prompt.
- Why the paraphrase row (`toy-02`) is the "paraphrasing" failure mode from the chapter — and why the fix is an embedding backstop, not a smaller `n`.

If any of those is fuzzy, re-read the chapter's "Where n-gram overlap fails" section and repeat step 6 with a more aggressive paraphrase.

## Hand-off

The scanner you built here handles one eval; [`exercise-02`](../exercises/exercise-02-eval-set-decontamination.md) extends it to the full four-eval pipeline (MMLU, HumanEval, GSM8K, MT-Bench), adds the embedding-similarity backstop for short evals, and requires hand-labeling the per-eval false-positive rate on a sample. The code pattern — build the eval shingle set once, intersect each training row — is the same at scale.
