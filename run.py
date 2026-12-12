"""Run the whole ladder: BoW, claim-only BoW, embeddings, DistilBERT (+ shuffled test).

python run.py          everything
python run.py bert     DistilBERT only
python run.py quick    DistilBERT on 300 rows, 1 epoch (smoke test)
"""
import json
import os
import sys

import numpy as np

from src.bert import run_bert
from src.bow import run_bow
from src.data import LABELS, load_fever
from src.embed import run_emb
from src.metrics import macro_f1


def scalars(res):
    """Keep only the single-number entries of a results dict."""
    keep = (int, float, str, np.number)
    return {k: (float(v) if isinstance(v, np.number) else v)
            for k, v in res.items() if isinstance(v, keep)}


def macro(y_true, y_pred):
    """Macro-F1 as a plain float (works whether macro_f1 returns a tuple or a number)."""
    out = macro_f1(y_true, y_pred, LABELS)
    return float(out[0] if isinstance(out, tuple) else out)


def split_cols(rows):
    """Rows (list of dicts) -> claims, evidences, integer labels."""
    return ([r["claim"] for r in rows],
            [r["evidence"] for r in rows],
            [LABELS.index(r["label"]) for r in rows])


def do_bert(train, dev, test, quick=False):
    """Fine-tune DistilBERT and score real vs shuffled dev evidence."""
    tc, te, ty = split_cols(train)
    dc, de, dy = split_cols(dev)
    xc, xe, _ = split_cols(test)
    out = run_bert((tc, te, ty), (dc, de, dy), (xc, xe),
                   epochs=1 if quick else 2, limit=300 if quick else None)
    gold = [r["label"] for r in dev]
    pred = [LABELS[i] for i in out["dev_pred"]]
    shuf = [LABELS[i] for i in out["shuf_pred"]]
    return {
        "macro_f1": macro(gold, pred),
        "shuffled_macro_f1": macro(gold, shuf),
        "shuffled_NEI_count": shuf.count("NEI"),
        "n_params": int(out["n_params"]),
        "seconds": round(out["seconds"], 1),
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    train, dev, test = load_fever()
    print("rows:", len(train), len(dev), len(test))
    results = {}

    if mode == "all":
        results["bow"] = scalars(run_bow(train, dev, test))
        results["bow_claim_only"] = scalars(run_bow(train, dev, test, claim_only=True))
        results["embeddings"] = scalars(run_emb(train, dev, test))

    results["distilbert"] = do_bert(train, dev, test, quick=(mode == "quick"))

    print("\n=== RESULTS ===")
    for name, res in results.items():
        print(f"{name:16s}", res)

    if mode != "quick":
        os.makedirs("runs", exist_ok=True)
        with open("runs/results.json", "w") as f:
            json.dump(results, f, indent=2)
        print("saved runs/results.json")


if __name__ == "__main__":
    main()