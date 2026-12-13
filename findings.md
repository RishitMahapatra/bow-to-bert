# Findings

What the three rungs of the ladder buy, and whether the models use the evidence. All numbers are from one run on the **dev** set (1,200 claims, 400 per label); the full numbers are in `runs/results.json`.

Data: FEVER with gold evidence (`copenlu/fever_gold_evidence`), my own balanced sample of 7,500 train / 1,200 dev / 1,200 test pairs, seed 42. Labels: SUPPORTS, REFUTES, NEI. Chance macro-F1 is 0.333.

## 1. What does each rung buy?

| Model | Dev macro-F1 | Trained params | Training time |
|---|---|---|---|
| Bag of words (BoW) | 0.537 | 164,286 | 5.8 s |
| Frozen embeddings (`nomic-embed-text`) | 0.687 | 9,219 | 8.4 s |
| Fine-tuned DistilBERT | 0.798 | 66,955,779 | 1,805 s (CPU) |

- **BoW to embeddings: +0.150 macro-F1 with about 18x fewer trained parameters** (164,286 vs 9,219). This is clearly worth it. The embeddings are computed once, then cached (283 s the first time on my laptop), so the training itself is as cheap as BoW.
- **Embeddings to DistilBERT: +0.111 macro-F1, but about 7,000x more trained parameters and over 200x the training time.** Worth it only if accuracy is the priority; for a quick, cheap baseline the embeddings rung gives most of the benefit.
- The word-count model keeps claim and evidence apart and never compares them, the embedding model compares two single vectors, and DistilBERT reads both together. The gains follow how much each can relate the claim to the evidence.

<p align = center>
  <img width="1600" height="880" alt="cost" src="https://github.com/user-attachments/assets/f6dc05d6-9620-4c87-bba3-220256abf763" /></p>
  


## 2. Which label is hardest?

| Model | SUPPORTS | REFUTES | NEI | Hardest |
|---|---|---|---|---|
| BoW | 0.507 | 0.595 | 0.508 | SUPPORTS (NEI almost tied) |
| BoW, claim only | 0.483 | 0.581 | 0.434 | NEI |
| Embeddings | 0.710 | 0.641 | 0.711 | REFUTES |
| DistilBERT | not computed | not computed | not computed | not computed |

- BoW is weak on SUPPORTS and NEI, both around 0.51, and does best on REFUTES.
- The embeddings find REFUTES hardest (0.641): contradicting evidence often shares most of its words and meaning with the claim, so the two vectors look alike.
- I did not compute confusion matrices or DistilBERT's per-label scores here, so I make no claim about which labels get mistaken for which.

<p align = center>
  <img width="1600" height="880" alt="per_label" src="https://github.com/user-attachments/assets/2a2183d9-b7df-42db-b0d9-44d77e87d769" />
</p>

## 3. Do the models use the evidence?

| Check | Result |
|---|---|
| BoW with evidence vs claim only | 0.537 vs 0.499 (+0.038) |
| DistilBERT, real vs shuffled evidence | 0.798 vs 0.175 (-0.623) |
| DistilBERT predictions on shuffled evidence | NEI for 1,192 of 1,200 pairs |

- **BoW barely uses the evidence.** Claim-only BoW reaches 0.499, far above the 0.333 chance level, so the claim wording alone leaks the label. The evidence adds only 0.038, and most of that is on NEI (0.434 to 0.508).
- **DistilBERT clearly uses it.** When each claim gets another pair's evidence, macro-F1 falls below chance, because the model sees evidence unrelated to the claim and answers NEI almost every time.
- The claim-only result suggests FEVER's claims carry label hints in their wording (for example negation in refuted claims). I have not yet checked the top BoW features to confirm this.

<p align = center>
  <img width="1600" height="880" alt="evidence" src="https://github.com/user-attachments/assets/c637b173-e88a-4447-bd46-99d113e2f122" />
</p>

## Caveats

- One run, one seed. Differences of about 0.01 are within noise on 1,200 dev claims.
- The regularisation strength C was chosen on the dev set and the scores are reported on the same set, so they are slightly optimistic. The test split is predicted but not scored here.
- Embeddings come from a small local model (`nomic-embed-text`, 768-dim), not a larger hosted one, so rung 2 may be stronger with a bigger embedding model.
