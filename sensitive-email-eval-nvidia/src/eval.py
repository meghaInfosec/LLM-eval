"""
eval.py
=======
LLM Application Eval runner for the Sensitive Email Classifier.

Implements the eval workflow steps 5-7:
  Step 5: Run the Model        -> classify_email() on every row of the dataset
  Step 6: Evaluate the Results -> accuracy, precision, recall, F1
  Step 7: Analyze the Results  -> confusion matrix + breakdown by category
                                   (clear / subtle / trick) + error examples

Usage:
    python -m src.eval --dataset data/eval_dataset.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

from dotenv import load_dotenv

from src.classifier import classify_email, DEFAULT_MODEL
from src.metrics import build_confusion_matrix

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_dataset(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_model(rows: list[dict], model: str) -> list[dict]:
    for row in rows:
        row["predicted_label"] = classify_email(row["email_text"], model=model)
    return rows


def save_results(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "email_text", "true_label", "category", "predicted_label"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_report(rows: list[dict]) -> None:
    cm = build_confusion_matrix(rows)

    print("=" * 60)
    print("EVAL REPORT — Sensitive Email Classifier")
    print("=" * 60)
    print(f"n = {cm.total}")
    print(f"Accuracy  : {cm.accuracy:.1f}%")
    print(f"Precision : {cm.precision:.1f}%")
    print(f"Recall    : {cm.recall:.1f}%")
    print(f"F1 Score  : {cm.f1:.1f}%")
    print("-" * 60)
    print("Confusion Matrix")
    print(f"                       Pred: Sensitive   Pred: Not Sensitive")
    print(f"True: Sensitive             {cm.tp:>3}                {cm.fn:>3}")
    print(f"True: Not Sensitive         {cm.fp:>3}                {cm.tn:>3}")
    print("-" * 60)

    # Step 7: Analyze — breakdown by category
    categories = sorted(set(r.get("category", "unknown") for r in rows))
    print("Accuracy by category (this is where the real signal is):")
    for cat in categories:
        cat_rows = [r for r in rows if r.get("category") == cat]
        correct = sum(1 for r in cat_rows if r["true_label"] == r["predicted_label"])
        pct = correct / len(cat_rows) * 100 if cat_rows else 0
        print(f"  {cat:<8}: {correct}/{len(cat_rows)} correct ({pct:.0f}%)")

    print("-" * 60)
    errors = [r for r in rows if r["true_label"] != r["predicted_label"]]
    print(f"Misclassified ({len(errors)}):")
    for r in errors:
        text = r["email_text"][:65]
        print(f'  [id {r["id"]:>2} | {r.get("category"):<7}] true={r["true_label"]:<13} pred={r["predicted_label"]:<13} "{text}..."')
    print("=" * 60)


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Run the LLM application eval.")
    parser.add_argument("--dataset", default="data/eval_dataset.csv", type=Path)
    parser.add_argument("--results", default="results/eval_results.csv", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="NVIDIA NIM model id")
    args = parser.parse_args()

    logger.info("Step 5: Running the model on %s", args.dataset)
    rows = load_dataset(args.dataset)
    rows = run_model(rows, model=args.model)

    logger.info("Step 6-7: Evaluating and analyzing results")
    print_report(rows)

    save_results(rows, args.results)
    logger.info("Full results saved to %s", args.results)


if __name__ == "__main__":
    main()
