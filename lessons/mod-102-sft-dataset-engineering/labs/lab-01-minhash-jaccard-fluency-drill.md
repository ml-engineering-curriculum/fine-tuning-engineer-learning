# lab-01: MinHash + LSH Fluency Drill on Near-Duplicate SFT Rows

**Estimated duration:** 45 minutes.
**Companion chapter:** [`02-deduplication.md`](../02-deduplication.md).

## Objective

Build the mechanical fluency the chapter assumes you have: given two authored SFT rows that are *almost* the same, produce their MinHash signatures, estimate their Jaccard similarity, and watch the LSH banding curve decide whether they land in a shared bucket. You should leave this lab able to read a dedup report and tell a teammate exactly what "Jaccard 0.78 at 128 permutations" buys and where its false positives / negatives will land.

This lab is **scripted, single-shingle-size, and single-example-pair**. It does not duplicate [`exercise-01`](../exercises/exercise-01-sft-data-quality-audit.md), which has you build an end-to-end audit on a real corpus with filters and drop samples — here you are building the dedup intuition against examples whose true Jaccard you already know.

## Prerequisites

- Python 3.10+.
- `pip install datasketch`.
- You have read chapter 2, especially "Near-duplicate detection with MinHash + LSH."

## Steps

### Step 1 — Author two near-duplicate SFT rows

Save the following as `rows.py` and import from it in the rest of the lab.

```python
row_a = {
    "prompt": "Write a Python function that returns the first n Fibonacci numbers.",
    "response": (
        "Here is a Python function that returns the first n Fibonacci numbers:\n\n"
        "def fib(n):\n"
        "    a, b = 0, 1\n"
        "    out = []\n"
        "    for _ in range(n):\n"
        "        out.append(a)\n"
        "        a, b = b, a + b\n"
        "    return out\n"
    ),
}

row_b = {
    "prompt": "Write a Python function that returns the first n fibonacci numbers.",
    "response": (
        "Sure. Here's a Python function that returns the first n Fibonacci numbers:\n\n"
        "def fib(n):\n"
        "    a, b = 0, 1\n"
        "    result = []\n"
        "    for _ in range(n):\n"
        "        result.append(a)\n"
        "        a, b = b, a + b\n"
        "    return result\n"
    ),
}

# A clearly-different control row — a prime-check function instead of Fibonacci.
row_c = {
    "prompt": "Write a Python function that checks whether an integer is prime.",
    "response": (
        "def is_prime(n):\n"
        "    if n < 2:\n"
        "        return False\n"
        "    for i in range(2, int(n**0.5) + 1):\n"
        "        if n % i == 0:\n"
        "            return False\n"
        "    return True\n"
    ),
}
```

`row_a` and `row_b` differ only in capitalization (`fibonacci`), the opening prose ("Here is" vs. "Sure. Here's"), and the identifier name (`out` vs. `result`). `row_c` is a different programming task entirely.

### Step 2 — Compute the ground-truth Jaccard on word-3-gram shingles

Before any MinHash, compute the Jaccard similarity directly over the shingle sets. This is what MinHash will be estimating.

```python
from rows import row_a, row_b, row_c

def normalize(text: str) -> str:
    return " ".join(text.strip().lower().split())

def shingles(text: str, n: int = 3) -> set[tuple[str, ...]]:
    toks = normalize(text).split()
    return {tuple(toks[i:i+n]) for i in range(len(toks) - n + 1)}

def row_shingles(row) -> set[tuple[str, ...]]:
    return shingles(row["prompt"] + " \n " + row["response"])

def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)

sa, sb, sc = row_shingles(row_a), row_shingles(row_b), row_shingles(row_c)
print(f"|A| = {len(sa)}, |B| = {len(sb)}, |C| = {len(sc)}")
print(f"J(A, B) = {jaccard(sa, sb):.3f}")
print(f"J(A, C) = {jaccard(sa, sc):.3f}")
print(f"J(B, C) = {jaccard(sb, sc):.3f}")
```

**Expected output:** `J(A, B)` lands in the ~0.5–0.75 range (the responses share most of their structure but a handful of tokens differ, and shingles containing any differing token do not match). `J(A, C)` and `J(B, C)` should be near 0 — only shingles containing frequent tokens like `("python", "function", "that")` have any chance of overlapping. Write your three numbers down; MinHash will approximate `J(A, B)` to within `~1/√k`.

### Step 3 — Estimate Jaccard with MinHash at three permutation counts

```python
from datasketch import MinHash

def minhash(shingle_set: set, num_perm: int) -> MinHash:
    m = MinHash(num_perm=num_perm)
    for s in shingle_set:
        m.update(" ".join(s).encode("utf-8"))
    return m

for k in (32, 128, 256):
    ma = minhash(sa, k)
    mb = minhash(sb, k)
    mc = minhash(sc, k)
    print(f"num_perm={k:>3}:  "
          f"MinHash est J(A,B)={ma.jaccard(mb):.3f}  "
          f"J(A,C)={ma.jaccard(mc):.3f}  "
          f"J(B,C)={mb.jaccard(mc):.3f}")
```

**Expected output:** at `num_perm=32` the estimate is noticeably noisy (expected error `~1/√32 ≈ 0.18`); by `num_perm=128` the estimate sits within ~0.1 of the true value you computed in step 2; `num_perm=256` tightens further. This is the chapter's rationale for "128 or 256 permutations" as the published-pipeline defaults.

### Step 4 — Index with LSH and watch the Jaccard threshold decide

```python
from datasketch import MinHashLSH

num_perm = 128
threshold = 0.75     # chapter 2's recommended 0.7-0.8 range
lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)

ma = minhash(sa, num_perm)
mb = minhash(sb, num_perm)
mc = minhash(sc, num_perm)
lsh.insert("row_a", ma)
lsh.insert("row_b", mb)
lsh.insert("row_c", mc)

print("Query B near-dups:", lsh.query(mb))   # should include row_a and row_b
print("Query C near-dups:", lsh.query(mc))   # should be just row_c
```

**Expected output:** the query for `row_b` returns both `row_a` and `row_b`; the query for `row_c` returns only itself. If you lower the LSH threshold to `0.5`, `row_b`'s neighborhood should still be `{row_a, row_b}` and nothing more — `row_c` is a different task. Try `threshold=0.95` and `row_a` should drop out of `row_b`'s neighborhood, which is the chapter's "0.7–0.8 cutoff" footnote made concrete.

### Step 5 — See the short-response false-positive the chapter warns about

The chapter calls this out specifically: very short responses collapse to tiny shingle sets, and every pair looks like a duplicate.

```python
yes_row = {"prompt": "Is Python dynamically typed?", "response": "Yes."}
no_row  = {"prompt": "Is Python statically typed?", "response": "No."}

sy, sn = row_shingles(yes_row), row_shingles(no_row)
print(f"|Y| = {len(sy)}, |N| = {len(sn)}, J(Y, N) = {jaccard(sy, sn):.3f}")
```

**Expected output:** both shingle sets have very small cardinality (because the combined prompt + response has barely enough tokens to form 3-grams), and their Jaccard is high enough that MinHash + LSH at threshold 0.7–0.8 would flag them as a duplicate — even though they are the *opposite* answer. The chapter's mitigation is "impose a minimum length before applying MinHash." Write down the length threshold you would adopt for a real pool, and why.

### Step 6 — Observe the LSH probability curve

LSH's s-curve is `P(bucket together) = 1 - (1 - s^r)^b` with `k = b * r` permutations. Plot a handful of points so you know what the threshold *actually* looks like.

```python
def lsh_prob(s: float, b: int, r: int) -> float:
    return 1 - (1 - s ** r) ** b

b, r = 16, 8   # 128 permutations total, matching step 4
for s in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9):
    print(f"s={s:.2f}  P(bucket)={lsh_prob(s, b, r):.3f}")
```

**Expected output:** the probability curve is flat below ~0.6, rises sharply through ~0.7–0.8, and saturates near 1.0 by ~0.9. This is why the chapter speaks of a *tunable threshold*: at `(b=16, r=8)` the 50/50 point sits near ~0.72, matching the 0.7–0.8 range the chapter cites from SlimPajama / The Stack.

## Checkpoint

You are done with this lab when you can state, without rerunning the scripts:

- The approximate ground-truth Jaccard of `(row_a, row_b)` from step 2, and why it is not 1.0 even though the rows are "basically the same."
- How MinHash's estimation error scales with `num_perm` (approximately `1/√k`), and why 128–256 is the published default.
- Why the Yes/No short-response pair in step 5 is a false positive the chapter mitigates with a minimum-length pre-filter.
- Where on the LSH s-curve the `threshold=0.75` sits for `(b=16, r=8)` — the 50/50 point lands right near the chapter's cited threshold range.

If any of those is fuzzy, repeat the step whose number you are unsure about with a different `num_perm` or a different `(b, r)` pair and watch the numbers move.

## Hand-off

The `datasketch` MinHash + LSH machinery you built intuition for here is the exact machinery [`exercise-01`](../exercises/exercise-01-sft-data-quality-audit.md) (stretch goal) and [`exercise-02`](../exercises/exercise-02-eval-set-decontamination.md) reuse — the latter uses it against eval-set n-grams instead of training-set shingles, but the API, the signature size, and the s-curve intuition are identical.
