"""Omonim so'z ma'nosini aniqlash (WSD) uchun BERT fine-tuning.

Model kirishi:  [CLS] omonim so'z [SEP] gap [SEP]
Chiqish:        barcha ma'nolar (sense_id) ustidan klassifikatsiya; logitlar faqat shu so'zning
                nomzod ma'nolari bilan cheklanadi (boshqa so'zlarning ma'nolari maskalanadi).

    python wsd/train.py --model tahrirchi/tahrirchi-bert-base --epochs 3 --out wsd/model
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


class WSDModel(nn.Module):
    def __init__(self, name, n_senses, dropout=0.1):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.enc.config.hidden_size, n_senses)

    def forward(self, input_ids, attention_mask, cand_mask, token_type_ids=None):
        kw = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kw["token_type_ids"] = token_type_ids
        h = self.enc(**kw).last_hidden_state[:, 0]
        logits = self.head(self.drop(h))
        return logits.masked_fill(~cand_mask, -1e4)


def encode(tok, words, ctxs, max_len):
    return tok(list(words), list(ctxs), truncation="only_second", max_length=max_len,
               padding=True, return_tensors="pt")


def batches(df, tok, sid2i, cand, max_len, bs, shuffle, rnd=None):
    idx = list(range(len(df)))
    if shuffle:
        rnd.shuffle(idx)
    for s in range(0, len(idx), bs):
        sub = df.iloc[idx[s:s + bs]]
        enc = encode(tok, sub.word, sub.context, max_len)
        cm = torch.zeros(len(sub), len(sid2i), dtype=torch.bool)
        for r, w in enumerate(sub.word):
            cm[r, cand[w]] = True
        y = torch.tensor([sid2i[x] for x in sub.sense_id])
        yield enc, cm, y


@torch.no_grad()
def evaluate(model, df, tok, sid2i, cand, args):
    model.eval()
    preds, gold = [], []
    for enc, cm, y in batches(df, tok, sid2i, cand, args.max_len, args.bs * 2, False):
        enc.pop("offset_mapping", None)
        lg = model(enc["input_ids"], enc["attention_mask"], cm, enc.get("token_type_ids"))
        preds += lg.argmax(-1).tolist()
        gold += y.tolist()
    preds, gold = np.array(preds), np.array(gold)
    return {"acc": float((preds == gold).mean()),
            "macro_f1": float(f1_score(gold, preds, average="macro")),
            "n": len(gold)}, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="wsd/data/wsd_clean.csv")
    ap.add_argument("--model", default="tahrirchi/tahrirchi-bert-base")
    ap.add_argument("--out", default="wsd/model")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--max_train", type=int, default=0, help="tez sinash uchun train hajmini cheklash")
    ap.add_argument("--max_eval", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, "threads:", torch.get_num_threads(), flush=True)

    df = pd.read_csv(args.data)
    sense_ids = sorted(df.sense_id.unique())
    sid2i = {s: i for i, s in enumerate(sense_ids)}
    cand = {w: sorted(sid2i[s] for s in g.sense_id.unique()) for w, g in df.groupby("word")}
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    if args.max_train:
        tr = tr.sample(min(args.max_train, len(tr)), random_state=0).reset_index(drop=True)
    if args.max_eval:
        va, te = va.head(args.max_eval), te.head(args.max_eval)
    print(f"train={len(tr)} val={len(va)} test={len(te)} senses={len(sense_ids)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = WSDModel(args.model, len(sense_ids)).to(dev)
    opt = torch.optim.AdamW([
        {"params": model.enc.parameters(), "lr": args.lr},
        {"params": model.head.parameters(), "lr": args.head_lr}], weight_decay=0.01)
    steps = args.epochs * ((len(tr) + args.bs - 1) // args.bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    lossf = nn.CrossEntropyLoss()
    rnd = random.Random(args.seed)

    best, step, t0 = -1, 0, time.time()
    os.makedirs(args.out, exist_ok=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        for enc, cm, y in batches(tr, tok, sid2i, cand, args.max_len, args.bs, True, rnd):
            enc = {k: v.to(dev) for k, v in enc.items()}
            lg = model(enc["input_ids"], enc["attention_mask"], cm.to(dev), enc.get("token_type_ids"))
            loss = lossf(lg, y.to(dev))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            step += 1; run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
            if step % 50 == 0:
                print(f"ep{ep} step {step}/{steps} loss {run:.4f} {time.time() - t0:.0f}s", flush=True)
        m, _ = evaluate(model, va, tok, sid2i, cand, args)
        print(f"== epoch {ep} val: {m}", flush=True)
        if m["acc"] > best:
            best = m["acc"]
            torch.save(model.state_dict(), f"{args.out}/model.pt")
            tok.save_pretrained(args.out)
            json.dump({"base_model": args.model, "sense_ids": sense_ids, "max_len": args.max_len},
                      open(f"{args.out}/meta.json", "w", encoding="utf-8"), ensure_ascii=False)

    model.load_state_dict(torch.load(f"{args.out}/model.pt", map_location=dev))
    m, preds = evaluate(model, te, tok, sid2i, cand, args)
    print("== TEST:", m, flush=True)
    te = te.assign(pred=[sense_ids[i] for i in preds])
    te["ok"] = te.pred == te.sense_id
    maj = tr.groupby("word").sense_id.agg(lambda s: s.value_counts().index[0])
    m["majority_baseline_acc"] = float((te.word.map(maj) == te.sense_id).mean())
    m["per_word_acc"] = te.groupby("word").ok.mean().round(3).sort_values().to_dict()
    json.dump(m, open(f"{args.out}/test_metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    te.to_csv(f"{args.out}/test_predictions.csv", index=False)
    print("majority baseline:", m["majority_baseline_acc"])
    print("eng yomon 10 so'z:", dict(list(m["per_word_acc"].items())[:10]))


if __name__ == "__main__":
    main()
