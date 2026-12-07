#This is the code file dealing with Bag of Words 
import re 
import math
from collections import Counter
from scipy.sparse import csr_matrix
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
from src.metrics import macro_f1

TOKEN_PATTERN = re.compile(r"\b\w\w+\b") #The regex \b\w\w+\b finds whole words of at least 2 characters, so single letters like a are dropped.

def get_terms(text):
    """Lower-cased words of 2+ letters, plus every pair of neighbouring words."""
    text = text.lower()
    words = TOKEN_PATTERN.findall(text)
    pairs = []
    length = len(words)
    for i in range(length - 1): #forming the bigrams 
        pairs.append(words[i] + " " + words[i + 1]) #forming the bigrams with the next word with n for n_gram being 2 
    return words + pairs

#building the vocabulary
def build_vocab(texts, min_df=2, max_terms=50000):
    """Map each term found in at least min_df texts to a column number."""
    doc_count = {} #keeps track of word count 
    for text in texts: 
        for term in set(get_terms(text)):
            doc_count[term] = doc_count.get(term, 0) + 1

    kept = [t for t, c in doc_count.items() if c >= min_df]
    kept.sort(key=lambda t: (-doc_count[t], t))
    kept = kept[:max_terms]

    vocab = {}
    for column, term in enumerate(kept):
        vocab[term] = column
    return vocab


def fit_idf(texts, vocab):
    """idf of each vocab term: ln((1+N)/(1+df)) + 1. Learned from training texts only."""
    n = len(texts)
    df = [0] * len(vocab)
    for text in texts:
        for term in set(get_terms(text)):
            if term in vocab:
                df[vocab[term]] += 1
    #print(df)
    idf = []
    for d in df:
        idf.append(math.log((1+n)/(1+d))+1)
    return idf 

def tfidf(texts, vocab, idf):
    """For each text, a dict {column: weight}. weight = (1 + ln count) * idf, then L2-normalised."""
    rows = []
    for text in texts:
        counts = Counter(get_terms(text)) #counts the total number of texts 
        weights = {}
        for term, count in counts.items():
            if term in vocab:
                    column = vocab[term]
                    weights[column] = (1 + math.log(count)) * idf[column]
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm > 0:
            for column in weights:
                weights[column] = weights[column] / norm

        rows.append(weights)
    return rows

def to_sparse(rows, n_columns):
    """Turn a list of {column: weight} dicts into one scipy sparse matrix."""
    data = []
    col_index = []
    row_start = [0]
    for row in rows:
        for column, weight in sorted(row.items()):
            col_index.append(column)
            data.append(weight)
        row_start.append(len(data))
    return csr_matrix((data, col_index, row_start), shape=(len(rows), n_columns))

def bow_side(train_texts, other_texts_list):
    """Vocabulary and idf from the training texts only; matrices for train and every other set."""
    vocab = build_vocab(train_texts)
    idf = fit_idf(train_texts, vocab)

    X_train = to_sparse(tfidf(train_texts, vocab, idf), len(vocab))
    X_others = []
    for texts in other_texts_list:
        X_others.append(to_sparse(tfidf(texts, vocab, idf), len(vocab)))
    return X_train, X_others

def bow_features(train, others, claim_only=False):
    """Claim TF-IDF and (unless claim_only) evidence TF-IDF, side by side.
    train: list of pairs. others: list of pair lists, e.g. [dev, test]."""
    train_claims = [p["claim"] for p in train]
    other_claims = [[p["claim"] for p in pairs] for pairs in others]
    Xc_train, Xc_others = bow_side(train_claims, other_claims)

    if claim_only:
        return Xc_train, Xc_others

    train_evid = [p["evidence"] for p in train]
    other_evid = [[p["evidence"] for p in pairs] for pairs in others]
    Xe_train, Xe_others = bow_side(train_evid, other_evid)

    X_train = hstack([Xc_train, Xe_train]).tocsr()
    X_others = []
    for Xc, Xe in zip(Xc_others, Xe_others):
        X_others.append(hstack([Xc, Xe]).tocsr())
    return X_train, X_others

C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0)

#TRAINING A LOGISTIC REGRESSION MODEL
def choose_C(X_train, y_train, X_dev, y_dev):
    """Fit one logistic regression per C, score each on dev with macro-F1, return the best C."""
    scores = {}
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=3000)
        clf.fit(X_train, y_train)
        predictions = clf.predict(X_dev)
        scores[C] = macro_f1(y_dev, predictions)[0]
        print("C =", C, "dev macro-F1 =", round(scores[C], 3))
    best = max(C_GRID, key=lambda c: (scores[c], -c))
    return best, scores

#train the final BoW model
import time 
def run_bow(train, dev, test, claim_only=False):
    """Features, choose C on dev, refit with the best C, predict dev and test."""
    start = time.time()
    X_train, (X_dev, X_test) = bow_features(train, [dev, test], claim_only)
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





import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def check_against_sklearn(texts):
    """Largest difference between my TF-IDF and scikit-learn's on the same texts."""
    vocab = build_vocab(texts)
    idf = fit_idf(texts, vocab)
    mine = tfidf(texts, vocab, idf)

    ref = TfidfVectorizer(ngram_range=(1, 2), vocabulary=vocab, sublinear_tf=True)
    ref_matrix = ref.fit_transform(texts)

    biggest = 0.0
    for i, row in enumerate(mine):
        dense = np.zeros(len(vocab))
        for column, weight in row.items():
            dense[column] = weight
        diff = np.abs(dense - ref_matrix[i].toarray()[0]).max()
        biggest = max(biggest, diff)
    return biggest

if __name__ == "__main__":
    from src.data import load_fever
    from src.metrics import accuracy
    train, dev, test = load_fever()
    y_dev = [p["label"] for p in dev]

    full = run_bow(train, dev, test, claim_only=False)
    claim = run_bow(train, dev, test, claim_only=True)
    for name, r in (("BoW", full), ("BoW claim-only", claim)):
        macro, per_label = macro_f1(y_dev, r["dev_pred"])
        print(name, "C", r["C"], "macro-F1", round(macro, 3),
              "acc", round(accuracy(y_dev, r["dev_pred"]), 3),
              "params", r["n_params"], "seconds", round(r["train_seconds"]))
        print("  per label:", {k: round(v, 3) for k, v in per_label.items()})
        