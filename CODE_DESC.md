# Brief overview of what each file contains

## `src/data.py`

Takes the raw FEVER dataset from HuggingFace and turns it into three small, clean, balanced lists of `{id, claim, evidence, label}` dicts (train, dev, test) that every later model uses.

**Function by function**

| Function | Input → output | What it does |
|---|---|---|
| `clean_label` | `"NOT ENOUGH INFO"` → `"NEI"` | Shortens FEVER's third label so all labels are short and uniform. |
| `clean_text` | raw string → clean string | Replaces FEVER's escape codes (`-LRB-`, `-RRB-`, `-LSB-`, `-RSB-`, `-COLON-`) with real characters. |
| `make_pair` | one raw row → one pair dict | Joins the row's evidence triples into a single `Page title: sentence` string, cleans the claim and the label, and keeps the id. |
| `is_ok` | pair → `True`/`False` | Rejects empty evidence, claims over 40 words and evidence over 110 words, so texts fit DistilBERT's 128-token window. |
| `drop_repeated_claims` | list of pairs → shorter list | Keeps only the first pair for each distinct claim. |
| `balanced_sample` | list of pairs → list | Shuffles each label's pairs with a fixed seed and takes the same number per label, so the classes are equal in size. |
| `build_split` | one HuggingFace split → list | Runs the steps above in order for one split: make pairs, filter, remove repeated claims, sample balanced. |
| `load_fever` | sizes → `(train, dev, test)` | Loads the dataset, builds the three splits from FEVER's train, validation and test, then removes claims that appear in more than one split so nothing leaks. |

## `src/metrics.py`

Evaluation metrics, written from scratch.

| Function | What it does |
|---|---|
| `f1_for_label` | Calculates the F1 score for a single label. |
| `macro_f1` | Calculates macro F1, the average of the per-label F1 scores. |
| `accuracy` | Calculates accuracy: correct predictions / total predictions. |
| `confusion_matrix` | Calculates the confusion matrix. |

## `src/embed.py`

Turns claims and evidence into embedding vectors and builds the features for the linear model.

| Function | Input → output | What it does |
|---|---|---|
| `embed_batch` | list of texts → list of vectors | Sends texts to Ollama and gets back one 768-number vector per text. |
| `l2_normalise` | vectors → vectors of length 1 | Divides each vector by its length, so a dot product becomes cosine similarity. |
| `embed_texts` | list of texts → matrix `(n, 768)` | Embeds in batches of 32, normalises, and caches the result on disk so a rerun is instant. |
| `pair_features` | claim matrix, evidence matrix → `(n, 3072)` | Builds `[C, E, \|C−E\|, C∗E]` so a linear model can see how claim and evidence agree. |
| `run_emb` | train, dev, test → results dict | Embeds all six text sets, builds features, picks C on dev, refits and predicts. |