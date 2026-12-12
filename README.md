# Fever-Ladder

Three ways to check a claim against evidence, from cheap to expensive, built one small function at a time to see what each step up actually buys.

<p align = "center">
<img width="1800" height="920" alt="ladder" src="https://github.com/user-attachments/assets/a00c991a-0150-4459-ac50-d5a59d41c758" />
</p>

## What this project is about

The task is **claim verification** on [FEVER](https://fever.ai): given a claim and a sentence of Wikipedia evidence, predict one of three labels:

- **SUPPORTS**: the evidence backs the claim
- **REFUTES**: the evidence contradicts it
- **NEI**: not enough information

The project climbs a three-rung "ladder" and measures every rung the same way (dev macro-F1, trained parameters, training time):

| Rung | Model | How it reads a claim |
|---|---|---|
| 1 | Bag of words | TF-IDF word counts for claim and evidence, kept apart, then logistic regression |
| 2 | Frozen embeddings | One vector per text from a local Ollama model (`nomic-embed-text`), combined as `[C, E, abs(C-E), C*E]`, then logistic regression |
| 3 | Fine-tuned DistilBERT | Claim and evidence fed together as one sequence, so every word can attend to the other |

The goal is to answer three questions:

1. How much accuracy does each rung add, and what does it cost in parameters and time?
2. Which label does each model find hardest, and what does it confuse it with?
3. Does the model actually **use the evidence**, or does the claim wording alone give the answer away? Two diagnostics test this: a claim-only bag-of-words model, and DistilBERT with the evidence **shuffled** between claims.

Everything runs locally. No API keys: embeddings come from Ollama, and DistilBERT trains on CPU.

## Results (dev set, 1,200 claims, 400 per label)

<p align="center">
<img width="1800" height="880" alt="results" src="https://github.com/user-attachments/assets/19062efe-40f8-4a23-aaf0-c3a62960b1c6" />
</p>

| Model | Dev macro-F1 | Trained params | Training time |
|---|---|---|---|
| Bag of words | 0.537 | 164,286 | 5.8 s |
| Frozen embeddings | 0.687 | 9,219 | 8.2 s |
| Fine-tuned DistilBERT | 0.798 | 66,955,779 | 1,805 s (CPU) |
| *Check:* bag of words, claim only | 0.499 | 37,896 | 1.4 s |
| *Check:* DistilBERT, shuffled evidence | 0.175 | same model | none (predict only) |

- Each step up helps, but the last one costs about **7,000x** more trained parameters than rung 2 and about **220x** the training time, for +0.111 macro-F1.
- **Claim-only bag of words** scores 0.499, just 0.038 below the full model and well above the 0.333 chance level. The claim wording alone leaks the label, and bag of words barely uses the evidence.
- With shuffled evidence DistilBERT drops **below** the 0.333 chance level: it predicts NEI for 1,192 of 1,200 pairs. It really does read the evidence.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull nomic-embed-text      # embeddings, Ollama app must be running

python run.py quick               # smoke test, a few minutes
python run.py                     # full ladder, DistilBERT takes about 30 min on CPU
python run.py bert                # DistilBERT only
```

Results are written to `runs/results.json`.

> On Apple Silicon the DistilBERT run is forced onto the CPU, because training on the GPU (MPS) crashed with a PyTorch error.

## Project layout

```
src/
  data.py      load FEVER, clean it, build balanced train / dev / test splits
  metrics.py   F1 per label, macro-F1, accuracy, confusion matrix
  bow.py       vocabulary, TF-IDF, sparse features, logistic regression
  embed.py     Ollama embeddings (cached), pair features, logistic regression
  bert.py      DistilBERT: encode pairs, loss, trainer, predict, shuffled test
run.py         runs the whole ladder and saves the results
notebooks/     exploration
docs/          images used in this README
```

Splits: 7,500 train / 1,200 dev / 1,200 test, balanced across the three labels, seed 42.

## Why "ladder"?

Each rung sees the claim and evidence in a richer way than the one below, and each costs more. Climbing one rung at a time shows where the gains come from, and where they stop being worth the cost.
