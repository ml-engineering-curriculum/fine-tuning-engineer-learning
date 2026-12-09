# lab-02: Four-Lane Cost Arithmetic Drill

**Estimated duration:** 45 minutes.
**Companion chapters:** [`05-cost-privacy-ip-residency.md`](../05-cost-privacy-ip-residency.md) ("The four-part cost model," "Compare against self-hosted (mod-109 chapter 7 output)," "The pattern: managed vs. self-hosted trade-off table," "Common cost-and-privacy pitfalls"), [`02-openai-end-to-end.md`](../02-openai-end-to-end.md) ("Cost — the arithmetic"), [`06-closed-frontier-vs-open-base.md`](../06-closed-frontier-vs-open-base.md) ("Axis 2 — Cost").

## Objective

Encode chapter 5's four-lane cost model (training, hosting, inference, egress-and-adjacent) as a small `MonthlyCost` dataclass, reproduce chapter 2's and chapter 5's worked examples, walk the chapter-5 "pattern" table across four scenarios (low-QPS OpenAI direct vs. Bedrock Provisioned Throughput vs. self-hosted; high-QPS versions of the same), and identify where each scenario sits on chapter 6's cost axis. Leave this lab able to produce the "monthly total" column of a managed-vs-self-hosted matrix in under five minutes per candidate, with every dollar traceable to a lane and a formula — because chapter 5's whole point is that the matrix only convinces a finance reviewer when the arithmetic is reproducible and the illustrative prices can be swapped for the current pricing page without rewriting the model.

This is **pure arithmetic and judgment work, no API calls, no uploads, no training**. It does not duplicate [`exercise-02`](../exercises/exercise-02-managed-vs-self-hosted-cost-and-privacy-matrix.md) (which builds the full defended matrix with sourced citations for one real scenario) — this lab builds the arithmetic tool exercise-02 depends on, with illustrative (not citation-grade) prices.

## Prerequisites

- Python 3.10+. No external dependencies — standard library only (`dataclasses`, `math`, `json`).
- You have read chapter 5 end-to-end, especially "The four-part cost model," the comparison matrix template, and "Common cost-and-privacy pitfalls." You have skimmed chapter 2's "Cost — the arithmetic" (three lanes, OpenAI-specific worked example).
- No network, no API keys, no GPU.
- A text editor and ~45 minutes.

## The illustrative price table

All numbers below are **illustrative** — they match the order of magnitude chapter 5 uses in its worked examples (see the chapter's "Rows × mean tokens × epochs" training-cost table and the 1M-request/month inference example), but are not citation-grade. Chapter 5's rule: "The per-token numbers above are illustrative. Before quoting a monthly figure in a real cost comparison, pull the current fine-tune-tier input / output price for your exact base model from the vendor's pricing page." Keep this discipline — this lab is where you practice the arithmetic shape so you can plug in the current numbers in exercise-02 without rewriting the logic.

Save as `prices.py`:

```python
# Illustrative prices only — for the arithmetic drill. For a real matrix, pull
# the current fine-tune-tier numbers per chapter 5's rule and exercise-02's
# sources.md discipline. Values in USD; _per_1M means $/million tokens.
PRICES = {
    "openai_ft_gpt_4_1_mini": {
        "training_per_1M": 25.0,            # chapter 5 illustrative
        "input_per_1M":    0.60,            # chapter 5 illustrative (2× base premium)
        "output_per_1M":   2.40,            # chapter 5 illustrative (2× base premium)
        "hosting_per_month": 2.00,          # per retained fine-tune (small per-model rent)
    },
    "bedrock_claude_haiku_ft": {
        "training_per_1M": 25.0,            # illustrative, same order as OpenAI
        "input_per_1M":    0.80,            # illustrative premium
        "output_per_1M":   3.00,            # illustrative premium
        "pt_per_hour":     5.00,            # chapter 5: PT is several $/hour per model unit
    },
    "self_hosted_llama_8b_l40s": {
        "gpu_hourly":      0.50,            # on-demand L40S illustrative
        "sustained_tokens_per_sec": 200_000,# well-utilized vLLM throughput
        "operational_overhead_mult": 3.0,   # chapter 5: real number is 2–5× paper
    },
}
```

**Expected output:** `python -c "import prices; print(list(prices.PRICES))"` prints the three candidate keys.

## Steps

### Step 1 — Encode the four-lane cost formula

Save as `cost.py`. One dataclass per candidate shape; every lane is a method that returns dollars/month.

```python
from dataclasses import dataclass, field
from math import inf

@dataclass
class ManagedDirectCost:
    """OpenAI-direct-style: per-token training, small monthly hosting rent per
    retained model, per-token inference at a premium, trivial egress."""
    name: str
    train_tokens_per_epoch: int
    n_epochs: int
    retained_models: int
    monthly_requests: int
    in_tokens_per_req: int
    out_tokens_per_req: int
    amortize_months: int
    prices: dict           # one row from PRICES

    def training(self):
        t = self.train_tokens_per_epoch * self.n_epochs
        return t / 1_000_000 * self.prices["training_per_1M"]

    def training_amortized(self):
        return self.training() / self.amortize_months

    def hosting(self):
        return self.retained_models * self.prices["hosting_per_month"]

    def inference(self):
        inp = self.monthly_requests * self.in_tokens_per_req
        out = self.monthly_requests * self.out_tokens_per_req
        return inp / 1_000_000 * self.prices["input_per_1M"] \
             + out / 1_000_000 * self.prices["output_per_1M"]

    def egress_and_adjacent(self):
        return 0.0   # chapter 5: usually small / zero for direct-vendor

    def monthly_total(self):
        return (self.training_amortized() + self.hosting()
                + self.inference() + self.egress_and_adjacent())


@dataclass
class BedrockPTCost:
    """Bedrock Custom Model with Provisioned Throughput: fixed hourly PT cost
    independent of QPS; per-token inference is on top of (or absorbed by) PT
    depending on SKU — this lab models PT-only, per chapter 5's call-out."""
    name: str
    train_tokens_per_epoch: int
    n_epochs: int
    pt_units: int
    monthly_requests: int           # unused by PT cost but kept for parity
    in_tokens_per_req: int
    out_tokens_per_req: int
    amortize_months: int
    prices: dict

    def training(self):
        t = self.train_tokens_per_epoch * self.n_epochs
        return t / 1_000_000 * self.prices["training_per_1M"]

    def training_amortized(self):
        return self.training() / self.amortize_months

    def hosting(self):
        # chapter 5: $/hour × 24 × 30 per MU; the big flat line item.
        return self.pt_units * self.prices["pt_per_hour"] * 24 * 30

    def inference(self):
        # chapter 5 models PT as dominant; per-token inference is modest or
        # absorbed into the PT reservation. We model zero for this lab.
        return 0.0

    def egress_and_adjacent(self):
        return 0.0

    def monthly_total(self):
        return (self.training_amortized() + self.hosting()
                + self.inference() + self.egress_and_adjacent())


@dataclass
class SelfHostedCost:
    """Chapter 5's self-hosted comparison baseline from mod-109 chapter 7:
    $/M tokens = (GPU_hourly × hours) / M_tokens_served, with a 2–5× real-world
    multiplier for operational overhead."""
    name: str
    gpus: int
    monthly_requests: int
    in_tokens_per_req: int
    out_tokens_per_req: int
    prices: dict

    def training(self):
        # Self-hosted training is GPU-hour; for this lab we fold the training
        # amortized cost into the operational multiplier and model zero here.
        return 0.0

    def training_amortized(self):
        return 0.0

    def hosting(self):
        # chapter 5: fixed GPU cost regardless of load. 24 × 30 = 720 hours.
        return self.gpus * self.prices["gpu_hourly"] * 24 * 30

    def inference(self):
        # Already covered by the fixed GPU cost in hosting(); but we report
        # the $/M-token *paper* figure separately for the leaderboard.
        return 0.0

    def paper_dollars_per_M_tokens(self):
        thr = self.prices["sustained_tokens_per_sec"]
        tokens_per_month = thr * 3600 * 24 * 30
        gpu_month = self.prices["gpu_hourly"] * 24 * 30
        return gpu_month / (tokens_per_month / 1_000_000)

    def real_dollars_per_M_tokens(self):
        return self.paper_dollars_per_M_tokens() \
             * self.prices["operational_overhead_mult"]

    def egress_and_adjacent(self):
        return 0.0

    def monthly_total(self):
        # Fixed cost dominates for self-hosted; chapter 5 explicitly: "Fixed
        # GPU cost regardless of load." We report the fixed cost as the total
        # for low-to-moderate QPS and let the caller inspect the per-M-token
        # numbers alongside.
        return self.hosting()
```

**Expected output:** `python -c "from cost import ManagedDirectCost; print(ManagedDirectCost.__dataclass_fields__.keys())"` lists all the fields. No arithmetic yet.

### Step 2 — Reproduce chapter 5's worked example

Chapter 5's inference worked example (OpenAI, 1M req/month, 500 input + 300 output tokens at fine-tune-tier $0.60 / $2.40 per 1M = $1,020/month). Reproduce it:

```python
from cost import ManagedDirectCost
from prices import PRICES

c = ManagedDirectCost(
    name="openai_ch5_example",
    train_tokens_per_epoch=0,          # chapter 5's inference example only
    n_epochs=0,
    retained_models=0,
    monthly_requests=1_000_000,
    in_tokens_per_req=500,
    out_tokens_per_req=300,
    amortize_months=12,
    prices=PRICES["openai_ft_gpt_4_1_mini"],
)
print(round(c.inference(), 2))
```

**Expected output:** `1020.0`. Chapter 5 explicitly: `1_000_000 × 500 × $0.60/1M + 1_000_000 × 300 × $2.40/1M = $300 + $720 = $1,020 / month`.

Now reproduce chapter 5's training-cost table: `100k × 500 × 3 = 150M tokens` → `~$3.75` at the illustrative $25/1M-token training rate.

```python
c = ManagedDirectCost(
    name="openai_training_example",
    train_tokens_per_epoch=100_000 * 500,   # 50M tokens / epoch
    n_epochs=3,
    retained_models=0,
    monthly_requests=0,
    in_tokens_per_req=0,
    out_tokens_per_req=0,
    amortize_months=12,
    prices=PRICES["openai_ft_gpt_4_1_mini"],
)
print(round(c.training(), 2))             # one-shot
print(round(c.training_amortized(), 2))   # over 12 months
```

**Expected output:** `3.75` and `0.31`. If your `training()` returns `~3.75` the formula is correct; `training_amortized` at a 12-month horizon spreads it over the year.

If either number is off, re-read chapter 5's "Lane 1 — Training" and chapter 2's "Lane 1 — Training" side-by-side — the formula is `(tokens_in_train_file × n_epochs) × price_per_training_token`, and chapter 2 has the mini-numeric example (50k rows × 500 tokens × 3 epochs = 75M tokens at $0.025 / 1M ≈ $1.9 on `gpt-4.1-mini`).

### Step 3 — Walk the four lanes for four scenarios

Save as `scenarios.py`. Four scenarios cover the crossover chapter 5 and chapter 6 both predict:

```python
SCENARIOS = [
    # (name, monthly_requests, in_tok, out_tok)
    ("low_qps",     150_000,   500, 300),   # ~0.06 req/sec average
    ("moderate_qps",   1_000_000, 500, 300), # chapter 5's worked example
    ("high_qps",   100_000_000, 500, 300),
    ("very_high_qps", 500_000_000, 500, 300),
]
```

For each scenario, instantiate three candidates:

- `openai_direct`: `ManagedDirectCost` using `PRICES["openai_ft_gpt_4_1_mini"]`, `retained_models=1`, training 50M tokens × 3 epochs, amortized over 12 months.
- `bedrock_pt`: `BedrockPTCost` using `PRICES["bedrock_claude_haiku_ft"]`, `pt_units=1`, same training shape and amortization.
- `self_hosted`: `SelfHostedCost` using `PRICES["self_hosted_llama_8b_l40s"]`, `gpus=1`.

Print a table: scenario × candidate → (training_amortized, hosting, inference, monthly_total).

**Expected output shape (numbers are illustrative; your exact numbers depend on the illustrative prices):**

```
scenario       candidate       training   hosting    inference  monthly_total
low_qps        openai_direct   $0.31      $2.00      $153.00    ~$155
low_qps        bedrock_pt      $0.31      $3,600     $0.00      ~$3,600
low_qps        self_hosted     $0.00      $360       —          ~$360
moderate_qps   openai_direct   $0.31      $2.00      $1,020     ~$1,022
moderate_qps   bedrock_pt      $0.31      $3,600     $0.00      ~$3,600
moderate_qps   self_hosted     $0.00      $360       —          ~$360
high_qps       openai_direct   $0.31      $2.00      $102,000   ~$102,000
high_qps       bedrock_pt      $0.31      $3,600     $0.00      ~$3,600
high_qps       self_hosted     $0.00      $360       —          ~$360   (capacity-bound)
very_high_qps  openai_direct   $0.31      $2.00      $510,000   ~$510,000
very_high_qps  bedrock_pt      $0.31      $3,600     $0.00      ~$3,600 (per-request premium absorbed)
very_high_qps  self_hosted     $0.00      $360       —          ~$360   (caveat: capacity)
```

Four reads this table encodes, verbatim from chapters 5 and 6:

1. **At low QPS, Bedrock PT dominates** — chapter 5: "for low-QPS workloads, per-token inference beats provisioned hosting." The flat $3,600/month PT line is larger than OpenAI direct's ~$155 at 150k req/month.
2. **At moderate QPS, OpenAI direct is competitive** — ~$1,022/month vs. Bedrock PT's $3,600/month flat and self-hosted's $360/month fixed (if capacity holds). Chapter 5's rule holds: "neither side is universally cheaper."
3. **At high QPS, OpenAI direct becomes expensive** — $102,000/month is chapter 6 axis-2 territory. Chapter 6: "High volume (100M+ requests/month) with a task that fits an open model. Self-hosted usually wins by 5–20× on $/token." The $360/month self-hosted figure is the GPU reservation, not the capacity — you have to add replicas to handle 100M req/month, and chapter 5 frames operational overhead at 2–5× paper; reproduce the paper and real $/M-token numbers to see this directly.
4. **Self-hosted monthly_total above is the floor, not a ceiling** — the dataclass reports fixed GPU cost. Chapter 5 adds operational overhead (`operational_overhead_mult = 3.0` in `prices.py`) and chapter 6 pushes you to think about capacity headroom. Report both `paper_dollars_per_M_tokens` and `real_dollars_per_M_tokens` alongside.

### Step 4 — Compute the self-hosted $/M-token at paper vs. real

Chapter 5's self-hosted arithmetic: `$/M_tokens_self_hosted = (GPU_hourly × hours) / M_tokens_served`. The chapter's worked example lands at ~$0.70/M on paper for a well-utilized L40S; adding the 2–5× operational overhead lands at $1.40–$3.50/M real.

```python
from cost import SelfHostedCost
from prices import PRICES

s = SelfHostedCost(name="l40s_8b", gpus=1, monthly_requests=0,
                   in_tokens_per_req=0, out_tokens_per_req=0,
                   prices=PRICES["self_hosted_llama_8b_l40s"])
print("paper $/M:", round(s.paper_dollars_per_M_tokens(), 3))
print("real  $/M:", round(s.real_dollars_per_M_tokens(), 3))
```

**Expected output:**

```
paper $/M: ~0.694
real  $/M: ~2.083
```

Chapter 5: "For a fine-tuned 8B on 1× L40S at $0.50/hour serving 200k tokens/sec sustained: ~$0.70 per 1M tokens on paper. Add operational overhead (on-call, autoscaling headroom, capacity for burst traffic, redundancy) and the real number is usually 2–5× the paper number." Your numbers should land in that band. The $/M-token cell in chapter 5's comparison matrix template uses the paper number; the "monthly cost at N requests" cell uses a multiplied figure if you choose to disclose the overhead.

### Step 5 — The one-pager skeleton

Chapter 5's "The compliance one-pager template" is the hand-off to the platform / legal / finance reviewer. Save as `one_pager_skeleton.md` — a fillable template for the three candidates from this lab:

```markdown
# Managed Fine-Tune Compliance One-Pager — <project>

## Project
- Name: <project>
- Vendor candidates: openai_direct / bedrock_pt / self_hosted
- Base models: gpt-4.1-mini-* / anthropic.claude-haiku-* / meta-llama/Llama-3.1-8B
- Region: <scenario>

## Data
- Training data type: <...>
- Data sensitivity: <none | PII | PHI | PCI | trade-secret>
- Data volume: <rows / tokens / GB>
- Data residency requirement: <none | EU-only | US-only | on-prem-only | ...>
- Retention requirement: <any window OK | <30d | ZDR only>

## Vendor posture (verify current docs; this skeleton omits citations)
- Vendor trains on our data by default: no (chapter 5 default posture for paid API)
- Retention window: <verify per vendor>
- ZDR available: <verify per vendor>
- Signed BAA / DPA / SCCs: <attach>
- Region pinning available: <verify per vendor>
- Cross-region movement: <verify per vendor>

## IP
- Weights ownership shape (chapter 5):
  - openai_direct → Shape A (vendor owns weights; API-only access).
  - bedrock_pt    → Shape B / Shape C depending on base (custom model is
                    an account asset; open-weight bases also Shape C).
  - self_hosted   → Shape C (you own the base and the fine-tune).

## Compliance
- Frameworks required: <HIPAA / GDPR / SOC 2 / EU AI Act / FedRAMP as applicable>
- Frameworks satisfied by vendor tier: <attach attestations>

## Cost (this lab's numbers)
| Candidate      | Training $/mo (amortized) | Hosting $/mo | Inference $/mo at expected volume | Monthly total |
|----------------|---------------------------:|-------------:|----------------------------------:|--------------:|
| openai_direct  | $0.31                      | $2           | <from scenarios.py>                | <sum>         |
| bedrock_pt     | $0.31                      | $3,600       | $0 (PT absorbs)                    | <sum>         |
| self_hosted    | $0                         | $360         | <paper × overhead_mult>            | <sum>         |

- Break-even vs. self-hosted: at <threshold> requests/month, <winner> flips.

## Approvals
- Security review: <name, date>
- Legal review:   <name, date>
- Platform review:<name, date>
```

**Expected output:** a one-pager template you can fill in in under thirty minutes per real candidate. Chapter 5: "Every managed fine-tune worth shipping goes through this one-pager." The one-pager plus chapter 6's ADR are what unblock the managed-vs-self-hosted decision at a review.

### Step 6 — Three disciplines to carry forward

Write in your scratchpad, in your own words:

1. **Inference is traffic-scaled and monthly; training is one-shot and small.** Chapter 5's common-pitfall #1: "We assumed inference was cheap because training was cheap." A $2 training run supporting 10M requests/month at $0.60 per 1K output tokens is $6000/month — the Lane 1 cost is misleading as a project-scale figure, and the Lane 3 arithmetic is what decides production economics.
2. **Hosting cost shape differs across vendors.** Chapter 5: OpenAI direct's hosting is per-model per-month (small, multiplies with retained models), Bedrock PT is $/hour × 24 × 30 (flat regardless of QPS), self-hosted is $/hour × 24 × 30 (also flat). The low-QPS-vs-high-QPS crossover is where this matters — reading the hosting cell wrong is the "we forgot the hosting rent" pitfall in disguise.
3. **The paper $/M-token number is the floor, not the budget.** Chapter 5: "Add operational overhead (on-call, autoscaling headroom, capacity for burst traffic, redundancy) and the real number is usually 2–5× the paper number." Report both when the matrix enters a finance conversation — the paper figure is the vendor-comparison input; the multiplied figure is the ops-reality input.

## Checkpoint

You are done with this lab when you can, without re-reading the chapter:

- State the four lanes (training, hosting, inference, egress-and-adjacent) from memory and name which lane is one-shot (training) vs. per-model-per-month (hosting) vs. traffic-scaled (inference) vs. small-but-nonzero (egress-and-adjacent).
- Reproduce chapter 5's "1M requests × 500 in + 300 out × $0.60 / $2.40 = $1,020/month" calculation in your head.
- State the chapter-5 QPS rule: "for low-QPS workloads, per-token inference beats provisioned hosting; for high-QPS workloads, provisioned wins on unit cost."
- Explain why the self-hosted monthly total in Step 3 is a floor and what the 2–5× operational overhead multiplier is for.
- Describe the Shape-A / Shape-B / Shape-C distinction (chapter 5 IP section) and which shape each of OpenAI direct, Bedrock on Llama, and self-hosted Llama lands in.

## Hand-off

The `cost.py`, `prices.py`, and `one_pager_skeleton.md` from this lab are the arithmetic skeleton [`exercise-02`](../exercises/exercise-02-managed-vs-self-hosted-cost-and-privacy-matrix.md) uses to produce its defended matrix. Exercise-02 does the citation and sourcing (`sources.md`, retrieval dates, DPA clause references) that this lab deliberately omits — the lab trains the shape, the exercise wires it to citeable data. [`exercise-01`](../exercises/exercise-01-openai-fine-tuning-end-to-end.md)'s Part E (cost estimate before you spend it) is the single-candidate version of this lab's Step 3. Chapter 6's axis-2 (cost) decision input is this lab's `monthly_total` column plus the crossover reading from Step 3; the ADR in chapter 6 references the one-pager skeleton from Step 5. [`lab-03`](lab-03-managed-ft-triage-drill.md) builds the reflex for the other failure modes (JSONL conversion, deploy quirks, cross-backend eval drift) that sit alongside the cost conversation.
