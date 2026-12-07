# this is the code where we will use the nomic-embeddings from ollama 

import ollama 
import numpy as np 
import time
from sklearn.linear_model import LogisticRegression
from src.bow import choose_C

MODEL = "nomic-embed-text:latest"

#  For embedding the text using text embedding model in ollama
def embed_batch(texts, model = MODEL): #passing the text to be embedded and embedding model
    """Send a list of texts to Ollama, get back one vector (list of floats) per text."""
    response = ollama.embed(model = model , input= texts)
    #print(response)
    return response["embeddings"] #embeddings is what we need and to return back

#for pair features 
def pair_features(C, E):
    """One feature row per pair: [claim, evidence, |claim - evidence|, claim * evidence]."""
    difference = np.abs(C - E) #abs difference 
    product = C * E #similarity
    return np.concatenate([C, E, difference, product], axis=1)
    
#Training the embedding model
def run_emb(train, dev, test):
    """Embed every pair, build pair features, choose C on dev, refit, predict dev and test."""
    start = time.time()
    vectors = {}
    for split_name, pairs in (("train", train), ("dev", dev), ("test", test)):
        for field in ("claim", "evidence"):
            print("embedding", split_name, field)
            vectors[split_name + "_" + field] = embed_texts([p[field] for p in pairs])

    X_train = pair_features(vectors["train_claim"], vectors["train_evidence"])
    X_dev = pair_features(vectors["dev_claim"], vectors["dev_evidence"])
    X_test = pair_features(vectors["test_claim"], vectors["test_evidence"])
    y_train = [p["label"] for p in train]
    y_dev = [p["label"] for p in dev]

    best_C, scores = choose_C(X_train, y_train, X_dev, y_dev)
    clf = LogisticRegression(C=best_C, max_iter=3000)
    clf.fit(X_train, y_train)

    return {
        "C": best_C,
        "dev_grid": scores,
        "dev_pred": list(clf.predict(X_dev)),
        "test_pred": list(clf.predict(X_test)),
        "n_features": X_train.shape[1],
        "n_params": int(clf.coef_.size + clf.intercept_.size),
        "train_seconds": time.time() - start,
    }

# for normalising vectors 
"""
REASON:
once all vectors have length 1, the dot product of two of them is their cosine similarity, which measures how closely they point in the same direction. 
1 means the same direction, near 0 means unrelated. Normalising also stops longer texts from having bigger numbers just because they're longer.
"""
def l2_normalise(vectors):
    """Scale every vector to length 1."""
    X = np.asarray(vectors, dtype=np.float32) #converts the 2d list of lists to 2d array
    lengths = np.linalg.norm(X, axis=1, keepdims=True) #computes the length of each row
    return X / np.maximum(lengths, 1e-12) 

# embed many texts, in batches, with a disk cache
import os
import hashlib 
CACHE_DIR = "embeddings_cache"
def embed_texts(texts, batch_size=32, model=MODEL): #sending chunks of text of batch size 32.
    """Normalised embeddings of many texts. Saved to disk, so a repeat call is instant."""
    key = hashlib.sha256((model + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
    path = os.path.join(CACHE_DIR, key + ".npy")
    if os.path.exists(path):
        return np.load(path)

    os.makedirs(CACHE_DIR, exist_ok=True)
    out = []
    for start in range(0, len(texts), batch_size):
        out.extend(embed_batch(texts[start:start + batch_size], model))
        if (start // batch_size) % 20 == 0:
            print(f"  embedded {len(out)}/{len(texts)}")

    X = l2_normalise(out)
    np.save(path, X)
    return X


#main block for testing
if __name__ == "__main__":
    from src.data import load_fever
    from src.metrics import macro_f1, accuracy
    train, dev, test = load_fever()
    y_dev = [p["label"] for p in dev]

    r = run_emb(train, dev, test)
    macro, per_label = macro_f1(y_dev, r["dev_pred"])
    print("Embeddings C", r["C"], "macro-F1", round(macro, 3),
          "acc", round(accuracy(y_dev, r["dev_pred"]), 3),
          "params", r["n_params"], "seconds", round(r["train_seconds"]))
    print("  per label:", {k: round(v, 3) for k, v in per_label.items()})