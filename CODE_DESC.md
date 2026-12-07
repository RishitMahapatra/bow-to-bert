# BRIEF OVERVIEW OF WHAT EACH FILE CONTAINS 

## src/data.py
- It takes the raw FEVER dataset from HuggingFace and turns it into three small, clean, balanced lists of {id, claim, evidence, label} dicts (train, dev, test) that every later model will use.
- Function-wise Tabular explanation:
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


## src/metrics.py
- This code file has functions namely:
1) `f1_for_label`: This function calculates the f1_score per label.
2) `macro_f1`: This function calculates the macro f1, which is the f1 score average per label. 
3) `accuracy`: This function calculates the accuracy score by following the simple formula : TP/ Total Number of values
4) `confusion_matrix`: This function calculates the confusion matrix. 


