"""Omonim so'z ma'nosini aniqlash (WSD) - GlossBERT uslubidagi BERT fine-tuning.

Har bir (gap, nomzod ma'no) juftligi BERT'ga beriladi:
    [CLS] gap [SEP] omonim so'z: ma'no izohi [SEP]
Model har bir nomzod uchun moslik bahosi chiqaradi, so'zning nomzodlari ustidan softmax olinadi
va eng yuqori baholisi tanlanadi. Parametrlar barcha so'zlar uchun umumiy, shuning uchun
kam misolli ma'nolar ham o'rganiladi.

    python wsd/train.py --model tahrirchi/tahrirchi-bert-base --epochs 2 --out wsd/model
"""
import argparse
import json
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


def gloss_text(gloss: str, limit: int = 200) -> str:
    g = " ".join(str(gloss).split())
    g = re.sub(r"^\s*\d+[.\s]+", "", g)
    return g[:limit]


class GlossScorer(nn.Module):
    def __init__(self, name, dropout=0.1):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, enc):
        h = self.enc(**enc).last_hidden_state[:, 0]
        return self.head(self.drop(h)).squeeze(-1)


def make_pairs(tok, rows, lex, max_len):
    """rows: [(word, context)] -> (tokenizer encoding, har bir misol uchun nomzodlar soni)"""
    a, b, k = [], [], []
    for w, c in rows:
        cands = lex[w]
        k.append(len(cands))
        for s in cands:
            a.append(c[:400])
            b.append(f"{w}: {gloss_text(s['gloss'])}")
    enc = tok(a, b, truncation="longest_first", max_length=max_len, padding=True, return_tensors="pt")
    return enc, k


def group_logits(scores, k):
    out = torch.full((len(k), max(k)), -1e4, device=scores.device)
    i = 0
    for r, n in enumerate(k):
        out[r, :n] = scores[i:i + n]
        i += n
    return out


def gold_pos(df, lex):
    return [[s["id"] for s in lex[w]].index(sid) for w, sid in zip(df.word, df.sense_id)]


@torch.no_grad()
def evaluate(model, df, tok, lex, args, dev):
    model.eval()
    gold = gold_pos(df, lex)
    preds = []
    for s in range(0, len(df), args.bs * 2):
        sub = df.iloc[s:s + args.bs * 2]
        enc, k = make_pairs(tok, list(zip(sub.word, sub.context)), lex, args.max_len)
        lg = group_logits(model({x: y.to(dev) for x, y in enc.items()}), k)
        preds += lg.argmax(-1).tolist()
    pid = [lex[w][p]["id"] for w, p in zip(df.word, preds)]
    ok = np.array([a == b for a, b in zip(pid, df.sense_id)])
    return {"acc": float(ok.mean()), "macro_f1": float(f1_score(df.sense_id, pid, average="macro")),
            "n": len(df)}, pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="wsd/data/wsd_clean.csv")
    ap.add_argument("--lex", default="wsd/data/senses.json")
    ap.add_argument("--model", default="tahrirchi/tahrirchi-bert-base")
    ap.add_argument("--out", default="wsd/model")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16, help="misollar soni (juftliklar ~2x ko'p)")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--max_train", type=int, default=0)
    ap.add_argument("--max_eval", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, "threads:", torch.get_num_threads(), flush=True)

    lex = json.load(open(args.lex, encoding="utf-8"))
    df = pd.read_csv(args.data)
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    if args.max_train:
        tr = tr.sample(min(args.max_train, len(tr)), random_state=0).reset_index(drop=True)
    if args.max_eval:
        va = va.sample(min(args.max_eval, len(va)), random_state=0).reset_index(drop=True)
        te = te.sample(min(args.max_eval, len(te)), random_state=0).reset_index(drop=True)
    print(f"train={len(tr)} val={len(va)} test={len(te)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = GlossScorer(args.model).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(tr) + args.bs - 1) // args.bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    lossf = nn.CrossEntropyLoss()
    rnd = random.Random(args.seed)
    ytr = gold_pos(tr, lex)

    best, step, t0, run = -1, 0, time.time(), None
    os.makedirs(args.out, exist_ok=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        idx = list(range(len(tr)))
        rnd.shuffle(idx)
        for s in range(0, len(idx), args.bs):
            b = idx[s:s + args.bs]
            sub = tr.iloc[b]
            enc, k = make_pairs(tok, list(zip(sub.word, sub.context)), lex, args.max_len)
            lg = group_logits(model({x: y.to(dev) for x, y in enc.items()}), k)
            loss = lossf(lg, torch.tensor([ytr[i] for i in b], device=dev))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            step += 1
            run = loss.item() if run is None else 0.95 * run + 0.05 * loss.item()
            if step % 25 == 0:
                print(f"ep{ep} step {step}/{steps} loss {run:.4f} {time.time() - t0:.0f}s", flush=True)
        m, _ = evaluate(model, va, tok, lex, args, dev)
        print(f"== epoch {ep} val: {m}", flush=True)
        if m["acc"] > best:
            best = m["acc"]
            torch.save(model.state_dict(), f"{args.out}/model.pt")
            tok.save_pretrained(args.out)
            json.dump({"base_model": args.model, "max_len": args.max_len},
                      open(f"{args.out}/meta.json", "w", encoding="utf-8"), ensure_ascii=False)

    model.load_state_dict(torch.load(f"{args.out}/model.pt", map_location=dev))
    m, pid = evaluate(model, te, tok, lex, args, dev)
    print("== TEST:", m, flush=True)
    te = te.assign(pred=pid)
    te["ok"] = te.pred == te.sense_id
    maj = tr.groupby("word").sense_id.agg(lambda s: s.value_counts().index[0])
    m["majority_baseline_acc"] = float((te.word.map(maj) == te.sense_id).mean())
    m["per_word_acc"] = te.groupby("word").ok.mean().round(3).sort_values().to_dict()
    json.dump(m, open(f"{args.out}/test_metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    te.to_csv(f"{args.out}/test_predictions.csv", index=False)
    print("== majority baseline:", m["majority_baseline_acc"])
    print("== eng yomon 10 so'z:", dict(list(m["per_word_acc"].items())[:10]))


if __name__ == "__main__":
    main()
