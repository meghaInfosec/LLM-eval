# Sensitive Email Classifier — LLM Application Eval

An end-to-end **LLM application evaluation** project. It builds a small
"Sensitive vs Not Sensitive" email classifier on top of an **NVIDIA
NIM-hosted LLM** (`meta/llama-3.1-8b-instruct`), and evaluates it using an
automated, metrics-driven eval pipeline — following the same workflow used
for evaluating any production LLM application.

---

## 1. What is an "LLM Application Eval"?

When people talk about evaluating LLMs, they usually mean one of two
different things:

| | Model Eval | **Application Eval** (this project) |
|---|---|---|
| **What it tests** | The raw LLM's general capability (reasoning, coding, factual recall) | A specific **system/workflow** built around an LLM, in a specific task |
| **Example** | MMLU, HellaSwag, GSM8K benchmark scores | "Does our email → LLM → label pipeline hit 90% accuracy on *our* data?" |
| **Who defines success** | Academic/industry benchmark | The product/task owner |
| **Dataset** | Fixed, public benchmark | Custom-built for the specific use case |

This project is an **Application Eval**: we're not asking "is Llama 3.1 8B
a good model in general?" — we're asking "is *our* sensitive-email
classification system, built on top of that model, good enough to trust in
production?"

### The workflow this project implements

```
Define Task &        Define Success       Build a          Define an
   Target      ─────►    Criteria    ─────►  Dataset  ─────► Eval Method
                                                                   │
                                                                   ▼
Production   ◄───── Deploy &      ◄───── Improve  ◄───── Analyze  ◄───── Run the
 Failures            Monitor              Model            Results        Model
     │                                       ▲                              │
     └───────────────────────────────────────┘◄─────────────────────────────┘
```

| Step | What it means here |
|---|---|
| **1. Define Task & Target** | Classify an email as `Sensitive` / `Not Sensitive`. Target: ≥ 90% accuracy, and — critically — high **recall** (missing a sensitive email is worse than a false alarm). |
| **2. Define Success Criteria** | Accuracy, Precision, Recall, F1 — computed against a human-labeled ground truth. |
| **3. Build a Dataset** | `data/eval_dataset.csv` — 50 hand-labeled emails (see §3 below). |
| **4. Define an Eval Method** | **Automated** — a script compares the model's predicted label to the ground-truth label. No human-in-the-loop needed for this task. |
| **5. Run the Model** | `src/eval.py` sends every email to the NVIDIA NIM model and records its prediction. |
| **6. Evaluate the Results** | Compute accuracy / precision / recall / F1 / confusion matrix. |
| **7. Analyze the Results** | Break results down by category, inspect misclassified examples, understand *why* the model fails where it fails. |
| **8. Improve the Model** | Use the analysis to improve the prompt (see `SYSTEM_PROMPT` in `src/classifier.py`), then re-run from Step 5. |
| **9. Deploy & Monitor** | Once the target is met, ship it — and keep tracking accuracy on live traffic. |
| **10. Production Failures → Improve** | Real-world misclassifications get added back into the eval dataset, closing the feedback loop. |

---

## 2. Why NVIDIA NIM?

[NVIDIA NIM](https://build.nvidia.com/) hosts open models (here,
`meta/llama-3.1-8b-instruct`) behind an **OpenAI-compatible API**, so the
classifier is written using the standard `openai` Python SDK, just pointed
at NVIDIA's endpoint (`https://integrate.api.nvidia.com/v1`). This makes it
trivial to swap in a different NIM-hosted model later — just change
`DEFAULT_MODEL` in `src/classifier.py`.

---

## 3. The Dataset — and why accuracy isn't (and shouldn't be) 100%

`data/eval_dataset.csv` has 50 emails, each hand-labeled with a `category`
so the eval report can break down performance by *difficulty*, not just
report one flat number:

- **`clear` (34 emails)** — sensitivity is explicit (an SSN, a credit card
  number, the word "diagnosis", etc.). Any reasonable classifier should
  get these right.
- **`subtle` (12 emails)** — sensitivity is *implied*, not stated (e.g.
  *"Following up on what we discussed about her condition"* — no keyword
  like "medical", but clearly sensitive in context). This is where a
  real LLM's contextual understanding should outperform a naive
  keyword filter — and where it can still make mistakes.
- **`trick` (4 emails)** — contains sensitive-*sounding* words in a
  harmless context (e.g. *"confidential recipe for grandma's cookies"*),
  designed to catch classifiers that over-trigger on keywords.

**A dataset that only contains obvious cases will always report ~100%
accuracy and tell you nothing about whether your system actually works.**
The `subtle` and `trick` categories exist specifically to surface real
failure modes — which is the entire point of Step 7 (Analyze the Results).
Expect real accuracy somewhere in the 80-95% range on this dataset, with
most errors concentrated in the `subtle` category — that's a *feature* of
this eval, not a bug.

---

## 4. Project Structure

```
sensitive-email-eval-nvidia/
├── README.md                 ← you are here
├── requirements.txt
├── .env.example               ← copy to .env and add your NVIDIA_API_KEY
├── .gitignore
├── LICENSE
├── data/
│   └── eval_dataset.csv       ← Step 3: the eval dataset
├── src/
│   ├── classifier.py          ← Step 4/5: the system under test (NVIDIA NIM call)
│   ├── metrics.py             ← Step 6: accuracy / precision / recall / F1
│   └── eval.py                ← Step 5-7: the eval runner (CLI entry point)
├── tests/
│   └── test_metrics.py        ← unit tests for the metrics logic
└── results/
    └── eval_results.csv        ← generated after each run (git-ignored)
```

---

## 5. Setup

```bash
git clone https://github.com/<your-username>/sensitive-email-eval-nvidia.git
cd sensitive-email-eval-nvidia

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# then edit .env and paste your key from https://build.nvidia.com/
```

## 6. Running the Eval

```bash
python -m src.eval
```

Optional flags:

```bash
python -m src.eval \
  --dataset data/eval_dataset.csv \
  --results results/eval_results.csv \
  --model meta/llama-3.1-8b-instruct
```

This runs Steps 5-7: it calls the model on every row, prints a full eval
report to the console, and saves per-row predictions to
`results/eval_results.csv` for further analysis (e.g. in a notebook or
spreadsheet).

**No API key configured?** `src/classifier.py` will automatically fall
back to `classify_email_baseline()`, a simple keyword matcher, so you can
still smoke-test the pipeline end-to-end. This fallback is **not** the
system under evaluation — it exists only so the repo runs out of the box.
Always set `NVIDIA_API_KEY` before treating results as a real eval.

## 7. Running the Unit Tests

```bash
pytest
```

Covers the metrics logic (`src/metrics.py`) in isolation — precision vs.
recall behavior, edge cases with an empty dataset, etc. — independent of
any live API call, so it runs in CI without secrets.

---

## 8. Reading the Report

```
EVAL REPORT — Sensitive Email Classifier
============================================================
n = 50
Accuracy  : 70.0%
Precision : 94.7%
Recall    : 56.2%
F1 Score  : 70.6%
------------------------------------------------------------
Confusion Matrix
                       Pred: Sensitive   Pred: Not Sensitive
True: Sensitive              18                 14
True: Not Sensitive           1                 17
------------------------------------------------------------
Accuracy by category (this is where the real signal is):
  clear   : 32/34 correct (94%)
  subtle  : 0/12 correct (0%)
  trick   : 3/4 correct (75%)
------------------------------------------------------------
Misclassified (15):
  [id 35 | subtle ] true=Sensitive     pred=Not Sensitive  "Following up on what we discussed about her condition..."
  [id 49 | trick  ] true=Not Sensitive pred=Sensitive      "My password to the office WiFi is Guest@123..."
  ...
============================================================
```

*(This is the actual output of a smoke-test run using the offline
`classify_email_baseline()` fallback — reproducible with zero API key by
just running `python -m src.eval`. It's a real, honest result: the naive
keyword matcher nails the `clear` cases (94%) but gets **every single
`subtle` case wrong (0%)**, because it can't reason about implied context
— exactly the gap a real LLM is expected to close. Run it with a NIM key
via `NVIDIA_API_KEY` to see the real model's numbers instead.)*

- **Accuracy** alone can hide the failure mode. Look at **Recall** first —
  for a sensitivity classifier, a missed sensitive email (false negative)
  is a bigger risk than a false alarm. Here, recall (56%) is far worse
  than precision (95%) — the baseline is too conservative, missing real
  sensitive emails rather than crying wolf.
- **Accuracy by category** is the real diagnostic: `clear` is 94% but
  `subtle` is 0% — the classifier understands explicit PII but has zero
  ability to infer sensitivity from context. That tells you exactly what
  to fix (Step 8: Improve the Model) — and it's precisely the kind of gap
  a contextual LLM classifier should close, which is the whole point of
  running this eval against a real NIM model instead of a keyword list.

---

## 9. Next Iteration (Step 8 onward)

1. Inspect the `subtle`-category misclassifications in
   `results/eval_results.csv`.
2. Add few-shot examples of implied-sensitivity cases to `SYSTEM_PROMPT`
   in `src/classifier.py`.
3. Re-run `python -m src.eval` and compare the new report to the old one.
4. Once recall on `subtle` cases clears your target threshold, move to
   **Deploy & Monitor** — and start logging real production
   misclassifications back into `data/eval_dataset.csv` to keep the eval
   set representative over time.

---

## License

MIT — see [LICENSE](LICENSE).
