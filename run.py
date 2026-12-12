"""Run the whole ladder: BoW, claim-only BoW, embeddings, DistilBERT (+ shuffled test).

python run.py          everything
python run.py classic  BoW, claim-only BoW, embeddings only (minutes)
python run.py bert     DistilBERT only (about 30 min on CPU)
python run.py quick    DistilBERT on 300 rows, 1 epoch (smoke test, not saved)

Results are merged into runs/results.json, so running one part keeps the rest.
"""
import json
import os
import sys

import numpy as np

from src.bert import run_bert
from src.bow import run_bow
from src.data import LABELS, load_fever
from src.embed import run_emb
from src.metrics import f1_for_label, macro_f1

RESULTS = "runs/results.json"


def scalars(res):
    """Keep only the single-number entries of a results dict."""
    keep = (int, float, str, np.number)
    return {k: (float(v) if isinstance(v, np.number) else v)
            for k, v in res.items() if isinstance(v, keep)}


def as_labels(preds):
    """Predictions as label strings (accepts strings or integer ids)."""
    return [LABELS[p] if isinstance(p, (int, np.integer)) else p for p in preds]


def scores(gold, pred):
    """macro-F1, per-label F1 and the hardest label for one set of predictions."""
    pred = as_labels(pred)
    out = macro_f1(gold, pred, LABELS)
    if isinstance(out, tuple):
        macro, per = out
    else:
        macro, per = out, {lab: f1_for_label(gold, pred, lab) for lab in LABELS}
    per = {k: round(float(v), 3) for k, v in dict(per).items()}
    return {"macro_f1": round(float(macro), 4),
            "per_label_f1": per,
            "hardest_label": min(per, key=per.get)}


def split_cols(rows):
    """Rows (list of dicts) -> claims, evidences, integer labels."""
    return ([r["claim"] for r in rows],
            [r["evidence"] for r in rows],
            [LABELS.index(r["label"]) for r in rows])


def do_classic(train, dev, test):
    """BoW, claim-only BoW and embeddings, scored on dev."""
    gold = [r["label"] for r in dev]
    jobs = {
        "bow": lambda: run_bow(train, dev, test),
        "bow_claim_only": lambda: run_bow(train, dev, test, claim_only=True),
        "embeddings": lambda: run_emb(train, dev, test),
    }
    out = {}
    for name, fn in jobs.items():
        res = fn()
        out[name] = {**scores(gold, res["dev_pred"]), **scalars(res)}
    return out


def do_bert(train, dev, test, quick=False):
    """Fine-tune DistilBERT and score real vs shuffled dev evidence."""
    tc, te, ty = split_cols(train)
    dc, de, dy = split_cols(dev)
    xc, xe, _ = split_cols(test)
    out = run_bert((tc, te, ty), (dc, de, dy), (xc, xe),
                   epochs=1 if quick else 2, limit=300 if quick else None)
    gold = [r["label"] for r in dev]
    shuf = [LABELS[i] for i in out["shuf_pred"]]
    res = scores(gold, out["dev_pred"])
    res["shuffled_macro_f1"] = scores(gold, shuf)["macro_f1"]
    res["shuffled_NEI_count"] = shuf.count("NEI")
    res["n_params"] = int(out["n_params"])
    res["seconds"] = round(out["seconds"], 1)
    return res


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    train, dev, test = load_fever()
    print("rows:", len(train), len(dev), len(test))

    results = {}
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            results = json.load(f)

    if mode in ("all", "classic"):
        results.update(do_classic(train, dev, test))
    if mode in ("all", "bert", "quick"):
        results["distilbert"] = do_bert(train, dev, test, quick=(mode == "quick"))

    print("\n=== RESULTS ===")
    for name, r in results.items():
        t = r.get("train_seconds", r.get("seconds"))
        print(f"{name:16s} macro-F1 {r.get('macro_f1', float('nan')):.3f} | "
              f"params {r.get('n_params')} | time {t} | "
              f"hardest {r.get('hardest_label')} | per-label {r.get('per_label_f1')}")

    if mode != "quick":
        os.makedirs("runs", exist_ok=True)
        with open(RESULTS, "w") as f:
            json.dump(results, f, indent=2)
        print("saved", RESULTS)


if __name__ == "__main__":
    main()