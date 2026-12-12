'''
#   FUNCTION        JOB
1   encode_pair     claim and evidence into one DistilBERT input
2   compute_loss    the cross-entropy the model minimises
3   load_bert       pretrained DistilBERT plus a new 3-way head
4   make_trainer    the HuggingFace Trainer with fixed settings
5   predict_proba   probabilities for each label, from the trained model
6   derangement     shuffle the evidence so no pair keeps its own (for the shuffled test)
7   run_bert        train, predict dev, shuffled dev and test, return the results
(plus a helper class PairDataset that feeds tensors to the Trainer)
'''
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments, set_seed)

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 128
SEED = 0


def encode_pair(tokenizer, claims, evidences, max_len=MAX_LEN):
    """Tokenise as [CLS] claim [SEP] evidence [SEP]; cut only the evidence."""
    return tokenizer(claims, evidences, truncation="only_second",
                     max_length=max_len, padding=True, return_tensors="pt")


class PairDataset(Dataset):
    """Wraps the encoded pairs and labels so the Trainer can read one row at a time."""

    def __init__(self, enc, labels):
        self.enc = enc
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        row = {k: v[i] for k, v in self.enc.items()}
        row["labels"] = torch.tensor(int(self.labels[i]))
        return row


def compute_loss(model, inputs, return_outputs=False):
    """Cross-entropy between the 3 logits and the gold label."""
    outputs = model(input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"])
    loss = F.cross_entropy(outputs.logits, inputs["labels"])
    return (loss, outputs) if return_outputs else loss


class _PairTrainer(Trainer):
    """Trainer that uses our compute_loss above."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        return compute_loss(model, inputs, return_outputs)


def load_bert():
    """Return (tokenizer, model): pretrained DistilBERT with a fresh 3-way head."""
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
    return tokenizer, model


def make_trainer(model, train_ds, epochs=2):
    """Trainer on CPU (avoids the Mac MPS crash), no checkpoints, fixed seed."""
    args = TrainingArguments(
        output_dir="runs/bert",
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=64,
        learning_rate=5e-5,
        seed=SEED,
        use_cpu=True,
        save_strategy="no",
        report_to="none",
        logging_steps=50,
        dataloader_pin_memory=False,
    )
    return _PairTrainer(model=model, args=args, train_dataset=train_ds)


def predict_proba(trainer, tokenizer, claims, evidences):
    """Return an (n, 3) array of label probabilities."""
    enc = encode_pair(tokenizer, claims, evidences)
    ds = PairDataset(enc, [0] * len(claims))      # dummy labels, unused
    logits = trainer.predict(ds).predictions
    return torch.softmax(torch.tensor(logits), dim=1).numpy()


def derangement(n, seed=SEED):
    """Random reordering of 0..n-1 where no index stays in its own place."""
    perm = np.random.default_rng(seed).permutation(n)
    for i in range(n):
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    return perm


def run_bert(train, dev, test, epochs=2, limit=None):
    """train/dev = (claims, evidences, labels); test = (claims, evidences).
    limit = use only the first N training rows (for quick tests)."""
    tr_c, tr_e, tr_y = train
    if limit:
        tr_c, tr_e, tr_y = tr_c[:limit], tr_e[:limit], tr_y[:limit]

    tokenizer, model = load_bert()
    n_params = sum(p.numel() for p in model.parameters())
    train_ds = PairDataset(encode_pair(tokenizer, tr_c, tr_e), tr_y)
    trainer = make_trainer(model, train_ds, epochs)

    t0 = time.time()
    trainer.train()
    seconds = time.time() - t0

    dev_c, dev_e, _ = dev
    perm = derangement(len(dev_c))
    shuf_e = [dev_e[i] for i in perm]

    dev_probs = predict_proba(trainer, tokenizer, dev_c, dev_e)
    shuf_probs = predict_proba(trainer, tokenizer, dev_c, shuf_e)
    test_probs = predict_proba(trainer, tokenizer, test[0], test[1])

    return {
        "n_params": n_params,
        "seconds": seconds,
        "dev_probs": dev_probs,
        "dev_pred": dev_probs.argmax(axis=1),
        "shuf_probs": shuf_probs,
        "shuf_pred": shuf_probs.argmax(axis=1),
        "test_probs": test_probs,
        "test_pred": test_probs.argmax(axis=1),
    }