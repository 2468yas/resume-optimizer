"""Train the PyTorch bullet classifier and see how good it is.

    python -m backend.app.train_classifier                 # cross-validate, then train on everything + save
    python -m backend.app.train_classifier --folds 10      # more folds = more training data per fold
    python -m backend.app.train_classifier --no-save       # just print the numbers
    python -m backend.app.train_classifier --data eval/private/my_bullets.csv   # + your own labeled bullets
    python -m backend.app.train_classifier --epochs 200 --dim 64 --json

What it prints:
1. k-fold cross-validation: every bullet gets predicted by a model that never saw it,
   so the accuracy is honest (training accuracy on ~270 bullets is always ~100%)
2. the same numbers for the rule-based checker in bullets.py, so you can see what
   the net adds (it's better at "Built 4 microservices with Spring Boot": strong verb,
   has a number, says nothing about what it changed)
3. the bullets it got wrong
Then it trains one model on all the data and saves it to models/bullet_classifier.pt
(gitignored), which the API / CLI load instead of training on the fly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .classifier import (
    CONFIG,
    DATA_PATH,
    cross_validate,
    load_dataset,
    metrics,
    model_path,
    rule_label,
    train,
)


def _line(name: str, m: dict) -> str:
    return (f"{name:<12} accuracy {m['accuracy']:.3f}   weak bullets: precision {m['precision']:.3f}  "
            f"recall {m['recall']:.3f}  F1 {m['f1']:.3f}   (n={m['n']})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train + evaluate the strong / weak bullet classifier")
    ap.add_argument("--data", action="append", metavar="CSV",
                    help="labeled bullets (label,role,text), repeat to combine files. "
                         f"default: {DATA_PATH.name}")
    ap.add_argument("--folds", type=int, default=5, help="k for k-fold cross-validation (default 5)")
    ap.add_argument("--out", help=f"where to save the model (default: {model_path()})")
    ap.add_argument("--no-save", action="store_true", help="only evaluate, don't save a model")
    ap.add_argument("--json", action="store_true", help="print the results as JSON")
    # the knobs from CONFIG, so you can try things without editing the code
    for key in ("epochs", "lr", "dim", "hidden", "dropout", "seed"):
        ap.add_argument(f"--{key}", type=type(CONFIG[key]), help=f"default {CONFIG[key]}")
    args = ap.parse_args(argv)

    if args.folds < 2:
        ap.error("--folds needs to be at least 2")
    examples = [row for path in (args.data or [DATA_PATH]) for row in load_dataset(path)]
    labels = {e["label"] for e in examples}
    if labels != {"weak", "strong"}:
        ap.error(f"need both strong and weak examples, only got: {', '.join(sorted(labels)) or 'nothing'}")
    overrides = {k: getattr(args, k) for k in ("epochs", "lr", "dim", "hidden", "dropout", "seed")
                 if getattr(args, k) is not None}

    cv = cross_validate(examples, k=args.folds, **overrides)
    rules = metrics([e["label"] for e in examples], [rule_label(e["text"]) for e in examples])
    result = {"examples": len(examples), "config": {**CONFIG, **overrides},
              "cross_validation": cv, "rules": rules, "saved_to": None}

    if not args.no_save:
        clf = train(examples, **overrides)
        clf.meta.update(examples=len(examples), cv_accuracy=cv["overall"]["accuracy"])
        result["saved_to"] = str(clf.save(Path(args.out) if args.out else model_path()))

    if args.json:
        json.dump(result, sys.stdout, indent=2)
        print()
        return 0

    strong = sum(e["label"] == "strong" for e in examples)
    print(f"\n{len(examples)} labeled bullets ({strong} strong, {len(examples) - strong} weak)")
    print(f"\n{args.folds}-fold cross-validation (each bullet predicted by a model that didn't see it):")
    print("  " + _line("classifier", cv["overall"]))
    print("  " + _line("rules", rules))
    print("\nclassifier by role:")
    for role, m in cv["by_role"].items():
        print(f"  {role:<10} accuracy {m['accuracy']:.3f}  (n={m['n']})")
    print(f"\nmistakes ({len(cv['mistakes'])}):")
    for m in cv["mistakes"]:
        print(f"  said {m['predicted']:<6} was {m['label']:<6} {m['text'][:90]}")
    if result["saved_to"]:
        print(f"\nsaved the model (trained on all {len(examples)}) to {result['saved_to']}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
