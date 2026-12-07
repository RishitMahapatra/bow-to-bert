import random 

from datasets import load_dataset

LABELS = ("SUPPORTS", "REFUTES", "NEI")
SEED = 42


#labelling strings to our's format 
def clean_label(label):
    if label== "NOT ENOUGH INFO" :
        return "NEI"
    return label

#cleaning the text 
def clean_text(text):
    text = text.replace("-LRB-", "(").replace("-RRB-", ")")
    text = text.replace("-LSB-", "[").replace("-RSB-", "]")
    text = text.replace("-COLON-",":")
    return text 

def make_pair(row):
    parts = []
    for title, idx, sentence in row["evidence"]:
        title = clean_text(title.replace("_"," ")) #replacing the underscores with space 
        parts.append(title + ": "+ clean_text(sentence))
        return {
        "id": row["id"],
        "claim": clean_text(row["claim"]),
        "evidence": " ".join(parts),
        "label": clean_label(row["label"]),
    }

def is_ok(pair):
    if pair["evidence"] == "":
        return False
    if len(pair["claim"].split()) > 40:
        return False
    if len(pair["evidence"].split()) > 110:
        return False
    return True

def drop_repeated_claims(pairs):
    seen = set()
    out = []
    for p in pairs:
        if p["claim"] not in seen:
            seen.add(p["claim"])
            out.append(p)
    return out 

def balanced_sample(pairs, per_label, seed):
    rnd = random.Random(seed)
    out = []
    for label in LABELS:
        group = [p for p in pairs if p["label"] == label]
        rnd.shuffle(group)
        out.extend(group[:per_label])
    rnd.shuffle(out)
    return out

def build_split(hf_split, per_label, seed):
    pairs = [make_pair(row) for row in hf_split]
    pairs = [p for p in pairs if is_ok(p)]
    pairs = drop_repeated_claims(pairs)
    return balanced_sample(pairs, per_label, seed)


def load_fever(n_train=2500, n_dev=400, n_test=400):
    ds = load_dataset("copenlu/fever_gold_evidence")
    train = build_split(ds["train"], n_train, SEED)
    dev = build_split(ds["validation"], n_dev, SEED + 1)
    test = build_split(ds["test"], n_test, SEED + 2)

    dev_claims = {p["claim"] for p in dev}
    test_claims = {p["claim"] for p in test}
    train = [p for p in train if p["claim"] not in dev_claims | test_claims]
    test = [p for p in test if p["claim"] not in dev_claims]
    return train, dev, test


if __name__ == "__main__":
    train, dev, test = load_fever()
    print(len(train), len(dev), len(test))
    print(train[0])




    
