# lab-01: Per-Vendor Converter and Round-Trip Drill

**Estimated duration:** 45 minutes.
**Companion chapters:** [`04-dataset-format-conversion.md`](../04-dataset-format-conversion.md) ("The per-vendor converters," "The round-trip test — your primary correctness signal," "The six-check validator," "The ten most common conversion bugs"), [`02-openai-end-to-end.md`](../02-openai-end-to-end.md) ("Step 1 — The JSONL, in one page," "Turn-level loss masking"), [`03-vendor-tour.md`](../03-vendor-tour.md) (per-vendor "JSONL format" sections).

## Objective

Encode chapter 4's five per-vendor converters as pure functions, run the chapter-4 round-trip test against a toy intermediate `messages` dataset, run the six-check validator on each generated JSONL, and classify a bank of five hand-crafted "bad rows" against the chapter-4 ten-most-common-bugs list. Leave this lab able to write a converter for a new vendor in under thirty minutes, with the round-trip test and the six-check validator both present, because chapter 4's whole point is that the conversion is the subtle, silently-fatal layer between mod-102's messages dataset and a managed fine-tune.

This is **pure code and judgment work, no API calls, no uploads, no training**. It does not duplicate [`exercise-01`](../exercises/exercise-01-openai-fine-tuning-end-to-end.md) (which ships a real OpenAI fine-tune against a converted JSONL end-to-end) or [`exercise-03`](../exercises/exercise-03-shared-eval-harness-across-vendors.md) (which drives the eval harness across backends). Here you are building and exercising the conversion layer that the exercises rely on.

## Prerequisites

- Python 3.10+. No external dependencies required — the lab uses only the standard library (`json`, `hashlib`, `copy`, `pathlib`). `pyyaml` is useful but optional.
- You have read chapter 4 end-to-end, especially "The per-vendor converters," "The round-trip test," and "The six-check validator." You have skimmed chapter 3's per-vendor "JSONL format" sections for the role / system-prompt conventions.
- No network, no API keys, no GPU.
- A text editor and ~45 minutes.

## Steps

### Step 1 — Build the intermediate messages fixture

Chapter 4 opens with the canonical intermediate `messages` form. Save `fixture.py`:

```python
# Canonical mod-102 chapter-3 messages intermediate. Five rows cover: plain chat,
# multi-turn, a weight-0 boilerplate mask, a tool-call pair, and a system-only
# wrapper around a short user/assistant exchange.
FIXTURE = [
    {
        "messages": [
            {"role": "system",    "content": "You are a support triage agent."},
            {"role": "user",      "content": "My charge failed."},
            {"role": "assistant", "content": "I can help. Which card were you using?"},
        ],
        "meta": {"row_id": "r-001", "quality_score": 0.94},
    },
    {
        "messages": [
            {"role": "system",    "content": "You are a support triage agent."},
            {"role": "user",      "content": "Refund on order #40219."},
            {"role": "assistant", "content": "Locating order #40219 now."},
            {"role": "user",      "content": "Thanks."},
            {"role": "assistant", "content": "You're welcome. Anything else?"},
        ],
        "meta": {"row_id": "r-002"},
    },
    {
        "messages": [
            {"role": "system",    "content": "You are a support triage agent."},
            {"role": "user",      "content": "Hi."},
            {"role": "assistant", "content": "Thanks for reaching out — I'd be happy to help.",
                                  "weight": 0},
            {"role": "user",      "content": "I can't log in."},
            {"role": "assistant", "content": "Have you tried resetting your password?"},
        ],
        "meta": {"row_id": "r-003"},
    },
    {
        "messages": [
            {"role": "user", "content": "Where is order #40219?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_abc123", "type": "function",
                    "function": {"name": "lookup_order",
                                 "arguments": '{"order_id": "40219"}'},
                }],
            },
            {"role": "tool", "tool_call_id": "call_abc123",
             "content": '{"status": "shipped", "carrier": "UPS"}'},
            {"role": "assistant", "content": "Your order shipped via UPS."},
        ],
        "meta": {"row_id": "r-004"},
    },
    {
        "messages": [
            {"role": "system",    "content": "Answer in French."},
            {"role": "user",      "content": "Where is Paris?"},
            {"role": "assistant", "content": "Paris est en France."},
        ],
        "meta": {"row_id": "r-005"},
    },
]
```

**Expected output:** nothing yet. `python -c "from fixture import FIXTURE; print(len(FIXTURE))"` prints `5`. The `meta` block on each row is the chapter-4 out-of-band metadata — your converters must **drop it** before shipping to the vendor.

### Step 2 — Encode the five converters as pure functions

Save `converters.py`. Translate chapter 4's per-vendor converters literally. For this lab, keep the tool-call row (r-004) scoped to OpenAI and Mistral — chapter 4 says Anthropic's tool shape is qualitatively different (content-block form), Vertex uses `functionCall` / `functionResponse` parts, and Cohere's generative SFT does not currently cover tool-call training the same way. For non-OpenAI vendors in this lab, raise on `tool_calls` rather than silently drop.

```python
def to_openai(row):
    out = {"messages": []}
    for m in row["messages"]:
        msg = {"role": m["role"]}
        if "tool_calls" in m:
            msg["tool_calls"] = m["tool_calls"]
        if "tool_call_id" in m:
            msg["tool_call_id"] = m["tool_call_id"]
        if m.get("content") is not None:
            msg["content"] = m["content"]
        if m.get("weight") is not None:
            msg["weight"] = int(m["weight"])
        out["messages"].append(msg)
    return out


def to_anthropic(row):
    out = {"messages": []}
    for m in row["messages"]:
        if "tool_calls" in m or "tool_call_id" in m:
            raise ValueError("lab-01 scope: anthropic tool-call shape is "
                             "content-blocks (type=tool_use/tool_result); "
                             "out of scope for this lab")
        if m["role"] == "system":
            existing = out.get("system", "")
            out["system"] = (existing + "\n\n" + m["content"]).strip() \
                            if existing else m["content"]
            continue
        out["messages"].append({"role": m["role"], "content": m["content"]})
    return out


def to_vertex(row):
    out = {"contents": []}
    for m in row["messages"]:
        if "tool_calls" in m or "tool_call_id" in m:
            raise ValueError("lab-01 scope: vertex tool-call shape is "
                             "functionCall / functionResponse parts; "
                             "out of scope for this lab")
        if m["role"] == "system":
            out["systemInstruction"] = {"parts": [{"text": m["content"]}]}
            continue
        role = {"user": "user", "assistant": "model"}.get(m["role"], m["role"])
        out["contents"].append({"role": role, "parts": [{"text": m["content"]}]})
    return out


def to_mistral(row):
    out = {"messages": []}
    for m in row["messages"]:
        msg = {"role": m["role"]}
        if m.get("content") is not None:
            msg["content"] = m["content"]
        if "tool_calls" in m:
            msg["tool_calls"] = m["tool_calls"]
        if "tool_call_id" in m:
            msg["tool_call_id"] = m["tool_call_id"]
        out["messages"].append(msg)
    return out


def to_cohere(row):
    ROLE_MAP = {"system": "System", "user": "User", "assistant": "Chatbot"}
    out = {"messages": []}
    for m in row["messages"]:
        if "tool_calls" in m or "tool_call_id" in m:
            raise ValueError("lab-01 scope: cohere generative SFT does not "
                             "currently train tool-call rows the same way")
        if m["role"] not in ROLE_MAP:
            raise ValueError(f"cohere does not accept role {m['role']!r} in generative SFT")
        out["messages"].append({"role": ROLE_MAP[m["role"]], "content": m["content"]})
    return out
```

**Expected output:** `python -c "from fixture import FIXTURE; from converters import to_openai; print(to_openai(FIXTURE[0]))"` prints the OpenAI JSONL row for r-001 — a dict whose only top-level key is `messages` and whose first message has `role: system`. **No `meta` key.** Confirm `meta` was dropped (chapter 4 bug #2). If you see `meta` on the output, re-read the converter.

### Step 3 — Write the round-trip test

Chapter 4: "The output JSONL, parsed back into the intermediate messages form, should equal the input modulo the metadata block." Save `roundtrip.py` and implement the reverse of each converter, then a per-row equality check:

```python
from copy import deepcopy

def from_openai(row):
    out = {"messages": []}
    for m in row["messages"]:
        msg = {"role": m["role"]}
        for k in ("content", "tool_calls", "tool_call_id", "weight"):
            if k in m:
                msg[k] = m[k]
        out["messages"].append(msg)
    return out


def from_anthropic(row):
    # Canonical recovery: the top-level system becomes a single system message
    # at the start. Chapter 4 names this as the canonical recovery for Anthropic.
    out = {"messages": []}
    if "system" in row:
        out["messages"].append({"role": "system", "content": row["system"]})
    for m in row.get("messages", []):
        out["messages"].append({"role": m["role"], "content": m["content"]})
    return out


def from_vertex(row):
    out = {"messages": []}
    if "systemInstruction" in row:
        text = "".join(p["text"] for p in row["systemInstruction"]["parts"])
        out["messages"].append({"role": "system", "content": text})
    for m in row.get("contents", []):
        role = {"user": "user", "model": "assistant"}.get(m["role"], m["role"])
        text = "".join(p.get("text", "") for p in m["parts"])
        out["messages"].append({"role": role, "content": text})
    return out


def from_mistral(row):
    return from_openai(row)  # same shape


def from_cohere(row):
    ROLE_MAP_INV = {"System": "system", "User": "user", "Chatbot": "assistant"}
    out = {"messages": []}
    for m in row["messages"]:
        out["messages"].append({"role": ROLE_MAP_INV[m["role"]], "content": m["content"]})
    return out


def canonical(row):
    """Strip meta; normalize the messages list for comparison."""
    out = {"messages": deepcopy(row["messages"])}
    for m in out["messages"]:
        # weight: 1 is the chapter-2 default; chapter 4 round-trip collapses
        # explicit weight=1 and absent weight into the same canonical form.
        if m.get("weight") == 1:
            del m["weight"]
    return out


VENDORS = {
    "openai":    ("to_openai",    "from_openai"),
    "anthropic": ("to_anthropic", "from_anthropic"),
    "vertex":    ("to_vertex",    "from_vertex"),
    "mistral":   ("to_mistral",   "from_mistral"),
    "cohere":    ("to_cohere",    "from_cohere"),
}
```

Then a driver — for each (vendor, row) in scope, run `to_X(row)` then `from_X(...)` and compare against `canonical(row)`. Scope rules:

- OpenAI and Mistral receive all 5 rows.
- Anthropic, Vertex, Cohere receive rows r-001, r-002, r-003, r-005 (skip the tool-call row r-004 — chapter-4 scope note).

Expected result: 5 × openai + 5 × mistral + 4 × anthropic + 4 × vertex + 4 × cohere = **22 round-trip checks, 22 passes**.

**Expected output:** `python roundtrip.py` prints something like:

```
openai    r-001 ok   r-002 ok   r-003 ok   r-004 ok   r-005 ok
anthropic r-001 ok   r-002 ok   r-003 ok   r-005 ok
vertex    r-001 ok   r-002 ok   r-003 ok   r-005 ok
mistral   r-001 ok   r-002 ok   r-003 ok   r-004 ok   r-005 ok
cohere    r-001 ok   r-002 ok   r-003 ok   r-005 ok
passes=22/22
```

If anything is `mismatch`, your converter is dropping or mutating content. The two expected-but-wrong outcomes if you implemented the converters naively:

- r-003 round-trips with `weight: 0` preserved on OpenAI only — the other vendors have no equivalent and chapter 4 names this ("No `weight` masking equivalent — if you're masking on OpenAI, you'll either need to accept the extra loss on Mistral or preprocess to remove the masked turns"). For this lab, canonicalize both sides to compare *content only on that turn* for non-OpenAI vendors — add a note in `roundtrip.py` that flags this as a known conversion-scope limitation. (See Step 7 for the chapter-4 citation.)
- Vertex r-005 may fail if you forgot to map `model` → `assistant` in `from_vertex`. The chapter-4 bug #1 reflex — **wrong role name** — is the single most-common silent bug.

### Step 4 — Write the six-check validator

Chapter 4 names six checks every generated JSONL must pass. Save `validate.py` as a lab-scoped version of chapter 4's validator:

```python
import json

ASSISTANT_ROLE_BY_VENDOR = {
    "openai": "assistant", "mistral": "assistant", "anthropic": "assistant",
    "cohere": "Chatbot",   "vertex":  "model",
}
TOP_LEVEL_ALLOWED = {
    "openai":    {"messages"},
    "anthropic": {"messages", "system"},
    "vertex":    {"contents", "systemInstruction"},
    "mistral":   {"messages"},
    "cohere":    {"messages"},
}

def validate_row(vendor, row):
    errors, warnings = [], []

    # Check 2 (vendor schema shape): expected top-level fields present.
    if vendor == "vertex":
        if "contents" not in row:
            errors.append("missing 'contents'"); return errors, warnings
        turns = row["contents"]
    else:
        if "messages" not in row or not isinstance(row["messages"], list):
            errors.append("missing or non-list 'messages'"); return errors, warnings
        turns = row["messages"]

    # Check 3: at least one assistant / model / Chatbot turn.
    role_key = ASSISTANT_ROLE_BY_VENDOR[vendor]
    if not any(m.get("role") == role_key for m in turns):
        errors.append(f"no {role_key} turn — trains nothing")

    # Check 4: no forbidden top-level fields.
    extras = set(row.keys()) - TOP_LEVEL_ALLOWED[vendor]
    if extras:
        warnings.append(f"unknown top-level fields: {sorted(extras)}")

    # Check 5: (token budget) — skipped in the lab; chapter 4 uses
    # tiktoken / vendor tokenizer. Note here as a stub so the check count stays 6.

    # Check 6: content non-empty on every turn (content or parts).
    for m in turns:
        c = m.get("content", m.get("parts"))
        if c in (None, "", []):
            # Chapter 4 bug #4: empty assistant turn trains the model to emit empty strings.
            if m.get("role") == role_key:
                errors.append("empty assistant content — trains model to emit ''")
            else:
                warnings.append("empty content on a non-assistant turn")

    return errors, warnings


def validate_jsonl(vendor, path):
    with open(path, encoding="utf-8") as f:
        rows_errors, rows_warnings = 0, 0
        for i, line in enumerate(f, 1):
            # Check 1: valid JSON.
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"line {i}: invalid JSON: {e}"); rows_errors += 1; continue
            errors, warnings = validate_row(vendor, row)
            rows_errors += len(errors); rows_warnings += len(warnings)
            for e in errors:   print(f"line {i}: ERROR   {e}")
            for w in warnings: print(f"line {i}: warning {w}")
        print(f"[{vendor}] {path}: errors={rows_errors} warnings={rows_warnings}")
        return rows_errors
```

Then drive it: for each of the five vendors, write the converted FIXTURE to `/tmp/vendor.jsonl` (with `ensure_ascii=False` and no BOM — chapter 4 bugs #8 and #9) and call `validate_jsonl`. Expect **0 errors, 0 warnings** on all five vendor files, with the caveat that your `to_openai` on r-001 will emit no `meta` (because your converter drops it).

**Expected output:**

```
[openai]    /tmp/openai.jsonl:    errors=0 warnings=0
[anthropic] /tmp/anthropic.jsonl: errors=0 warnings=0
[vertex]    /tmp/vertex.jsonl:    errors=0 warnings=0
[mistral]   /tmp/mistral.jsonl:   errors=0 warnings=0
[cohere]    /tmp/cohere.jsonl:    errors=0 warnings=0
```

If OpenAI reports a warning on r-001 for an unknown top-level `meta` field, your converter is leaking the out-of-band metadata — go back to Step 2 and drop it. This is chapter 4's bug #2 (`meta` leaks into the JSONL).

### Step 5 — Classify five hand-crafted bad rows

Now the reflex drill. You are a reviewer; here are five rows someone else wrote. For each, name the chapter-4 bug number (1–10 from "The ten most common conversion bugs") and the chapter-4 fix. **Do not run them through the validator yet** — do this from reading, then check with `validate_row`.

Save as `bad_rows.md`:

```markdown
## B-1 — generated for Cohere
{"messages": [{"role": "system", "content": "You are helpful."},
              {"role": "user", "content": "Hi"},
              {"role": "assistant", "content": "Hello!"}]}

## B-2 — generated for OpenAI
{"messages": [{"role": "system", "content": "You are helpful."},
              {"role": "user", "content": "Hi"},
              {"role": "assistant", "content": ""}]}

## B-3 — generated for Anthropic
{"messages": [{"role": "system", "content": "You are helpful."},
              {"role": "user", "content": "Hi"},
              {"role": "assistant", "content": "Hello!"}]}

## B-4 — generated for OpenAI
{"messages": [{"role": "user", "content": "Hi"},
              {"role": "assistant", "content": "Hello!"}],
 "meta": {"row_id": "r-999", "quality_score": 0.1}}

## B-5 — generated for Vertex
{"contents": [{"role": "user",      "parts": [{"text": "Hi"}]},
              {"role": "assistant", "parts": [{"text": "Hello!"}]}]}

Your triage per row:
- Chapter-4 bug #:
- Fix (chapter-4 prescribed, one sentence):
```

Work through all five before scrolling. Then compare to the answer key in Step 6.

### Step 6 — The per-row answer key

- **B-1 (Cohere).** Chapter-4 **bug #1 (wrong role name)**. Cohere's generative SFT expects `System` / `User` / `Chatbot` (capitalized, and `Chatbot` where OpenAI says `assistant`). Lowercase roles are rejected or silently discarded. Fix: run through `to_cohere`, which encodes `ROLE_MAP = {"system": "System", "user": "User", "assistant": "Chatbot"}`.
- **B-2 (OpenAI).** Chapter-4 **bug #4 (empty assistant turn)**. The assistant `content` is `""`; this trains the model to emit empty strings on that context. Chapter 4: "Round-trip test misses this; validator check #6 catches." Fix: drop the row at conversion time (and investigate upstream in mod-102 — the empty content is almost certainly a data-pipeline bug).
- **B-3 (Anthropic).** Chapter-4 **bug #3 (system prompt in `messages` instead of top-level)**. Anthropic expects `system` at the top level, not as a `role: "system"` message inside `messages` — chapter 3 and 4 both: "Anthropic silently ignores a `system` role inside `messages`." Fix: run through `to_anthropic`, which moves the system message to the top-level `system` field.
- **B-4 (OpenAI).** Chapter-4 **bug #2 (`meta` field leaks into the JSONL)**. Chapter 4: "Extra top-level fields; some vendors bill you for the extra tokens or reject the row. Validator check #4 catches." The row-id is useful out-of-band metadata that must never ship to the vendor. Fix: strip `meta` in the converter (your `to_openai` already does this if written per chapter 4).
- **B-5 (Vertex).** Chapter-4 **bug #1 (wrong role name)** again. Vertex uses `user` and **`model`** (not `assistant`); chapter 3 / chapter 4 both: "assistant → model. Silent bug source if you forget." Fix: run through `to_vertex`, which maps `assistant` → `model`.

Observations the key encodes (chapter 4's "The ten most common conversion bugs" condenses these):

1. **Role naming is the single largest silent-bug source.** B-1 and B-5 are both "wrong role name." Chapter 4: wrong role is bug #1 for a reason. The per-vendor converter + a one-line role-map test is the fastest-amortizing reflex.
2. **Validator check #6 is the backstop for empty-content bugs** (B-2). The round-trip test misses it (empty string round-trips to itself); only the semantic validator ("an empty assistant turn trains the model to emit empty strings") catches it.
3. **`meta` and other top-level extras leak by default** (B-4). Chapter 4: "`meta` is out-of-band" — the converter must drop it. Validator check #4 is the second line of defense.

### Step 7 — The scope limitations you noted and would carry forward

Chapter 4 names three places where the round-trip test cannot be byte-exact and where you need an explicit "canonical recovery" instead:

1. **Anthropic system-message concatenation.** Multiple intermediate `system` messages collapse into one top-level `system` with `\n\n` joins. `from_anthropic` recovers a single `role: "system"` message; if the intermediate had two, the recovered form differs.
2. **Vertex role rename.** `assistant` ↔ `model` is a lossless rename, but any `meta` or non-`text` parts in the intermediate must be defined on both sides for the round-trip to hold.
3. **`weight` masking on non-OpenAI vendors.** Chapter 4: "No `weight` masking equivalent [on Mistral] — if you're masking on OpenAI, you'll either need to accept the extra loss on Mistral or preprocess to remove the masked turns." Cohere, Anthropic, Vertex likewise lack a per-turn weight field in current SFT schemas. The round-trip test for these vendors must be defined as "content equivalence on non-masked turns" rather than byte-exact.

Write `canonical_recovery.md` listing all three with one-sentence notes. This is the artifact a reviewer uses to decide which per-vendor converter outputs they can trust and where they would need a dedicated test instead.

## Checkpoint

You are done with this lab when you can, without rechecking the chapter:

- Name the five role conventions across OpenAI (`system`/`user`/`assistant`), Mistral (same), Anthropic (top-level `system` + `assistant` in `messages`), Vertex (`user`/`model`), and Cohere (`System`/`User`/`Chatbot`).
- State the three places the system prompt lives: inside `messages` (OpenAI / Mistral / Cohere with capitalization), at the top level as `system` (Anthropic), at the top level as `systemInstruction` with `parts` (Vertex).
- State the chapter-4 round-trip rule: 100% pass or investigate every failure.
- Name three of the six validator checks (JSON valid, schema shape, at-least-one-assistant turn, no unknown top-level fields, token budget, non-empty content) from memory.
- Classify the top three bugs from the chapter-4 ten-bugs list (wrong role, `meta` leaks, system-prompt-in-`messages`) from a one-line symptom.

If any of those is fuzzy, redo Step 5 — the bad-row triage is where the converter reflexes settle.

## Hand-off

The `converters.py`, `roundtrip.py`, and `validate.py` from this lab are the layer [`exercise-01`](../exercises/exercise-01-openai-fine-tuning-end-to-end.md)'s Part C (dataset conversion) and Part D (validator) both consume. Exercise-01's per-vendor JSONL is produced by exactly this shape of converter, and the exercise's six-check validator is an extension of Step 4's. [`exercise-03`](../exercises/exercise-03-shared-eval-harness-across-vendors.md) assumes the converted datasets round-trip cleanly; without this lab's discipline, the eval leaderboard in exercise-03 is sitting on a possibly-silent-dropped-content layer. [`lab-02`](lab-02-four-lane-cost-arithmetic-drill.md) picks up the next question — once the JSONL is right, what does the four-lane cost arithmetic say about shipping it? — and [`lab-03`](lab-03-managed-ft-triage-drill.md) is the judgment drill that turns the chapter-wide failure catalog into a reflex.
