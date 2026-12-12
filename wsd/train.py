"""Omonim so'z ma'nosini aniqlash (WSD) uchun BERT fine-tuning.

G'oya:
  * kirish: gap (omonim so'z gapda topiladi va uning tokenlari "ajratib olinadi");
  * vektor: omonim so'z tokenlarining o'rtacha yashirin holati (BERT ning oxirgi qatlami);
  * bosh: har bir ma'no (sense_id) uchun vektor; kosinus o'xshashlik * masshtab. Bosh o'qitishdan oldin
    ma'noning o'qitish misollari markazi (prototip) bilan to'ldiriladi -> o'qitish boshidanoq mantiqli natija;
  * logitlar faqat shu so'zning nomzod ma'nolari bilan cheklanadi (boshqa so'zlarning ma'nolari maskalanadi);
  * butun BERT (va bosh) fine-tuning qilinadi.

    python wsd/train.py --model tahrirchi/tahrirchi-bert-base --epochs 3 --out wsd/model
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textutil import find_target  # noqa: E402


def crop(ctx, span, width=220):
    """Juda uzun gaplarda omonim so'z atrofidagi qismni qoldiradi."""
    if len(ctx) <= 2 * width:
        return ctx, span
    if span is None:
        return ctx[:2 * width], None
    s, e = span
    a, b = max(0, s - width), min(len(ctx), e + width)
    return ctx[a:b], (s - a, e - a)


def prepare(words, ctxs):
    texts, spans = [], []
    for w, c in zip(words, ctxs):
        t = find_target(w, c)
        c, sp = crop(c, (t[0], t[1]) if t else None)
        texts.append(c)
        spans.append(sp)
    return texts, spans


def tokenize(tok, texts, spans, max_len):
    enc = tok(texts, truncation=True, max_length=max_len, padding=True, return_offsets_mapping=True,
              return_tensors="pt")
    off = enc.pop("offset_mapping")
    mask = torch.zeros(off.shape[:2], dtype=torch.float)
    for i, sp in enumerate(spans):
        if sp is not None:
            s, e = sp
            m = (off[i, :, 0] < e) & (off[i, :, 1] > s) & (off[i, :, 1] > off[i, :, 0])
            mask[i] = m.float()
        if mask[i].sum() == 0:      # topilmadi -> birinchi token (CLS/<s>)
            mask[i, 0] = 1.0
    return dict(enc), mask


class SenseModel(nn.Module):
    def __init__(self, name, n_senses):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        h = self.enc.config.hidden_size
        self.W = nn.Parameter(torch.randn(n_senses, h) * 0.02)
        self.scale = nn.Parameter(torch.tensor(20.0))

    def embed(self, enc, mask):
        hs = self.enc(**enc).last_hidden_state
        return (hs * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)

    def forward(self, enc, mask, cand):
        z = F.normalize(self.embed(enc, mask), dim=-1)
        logits = self.scale * z @ F.normalize(self.W, dim=-1).T
        return logits.masked_fill(~cand, -1e4)


class Data:
    def __init__(self, df, sid2i, cand_lists):
        self.df = df.reset_index(drop=True)
        self.texts, self.spans = prepare(self.df.word, self.df.context)
        self.y = [sid2i[s] for s in self.df.sense_id]
        self.cand = cand_lists
        self.n = len(sid2i)

    def batch(self, tok, idx, max_len):
        enc, mask = tokenize(tok, [self.texts[i] for i in idx], [self.spans[i] for i in idx], max_len)
        cm = torch.zeros(len(idx), self.n, dtype=torch.bool)
        for r, i in enumerate(idx):
            cm[r, self.cand[self.df.word[i]]] = True
        return enc, mask, cm, torch.tensor([self.y[i] for i in idx])


@torch.no_grad()
def init_prototypes(model, tok, data, args, dev):
    """Har bir ma'no uchun <= proto_per_sense ta misol markazi (frozen BERT) -> bosh vaznlari."""
    model.eval()
    rnd = random.Random(args.seed)
    by = {}
    for i, y in enumerate(data.y):
        by.setdefault(y, []).append(i)
    pick = [i for y, v in by.items() for i in rnd.sample(v, min(len(v), args.proto_per_sense))]
    sums = torch.zeros_like(model.W)
    cnt = torch.zeros(model.W.shape[0])
    for s in range(0, len(pick), 64):
        idx = pick[s:s + 64]
        enc, mask, _, y = data.batch(tok, idx, args.max_len)
        z = F.normalize(model.embed({k: v.to(dev) for k, v in enc.items()}, mask.to(dev)), dim=-1).cpu()
        sums.index_add_(0, y, z)
        cnt.index_add_(0, y, torch.ones(len(y)))
    model.W.data = F.normalize(sums / cnt.clamp(min=1).unsqueeze(1), dim=-1).to(dev)
    print(f"prototiplar tayyor ({len(pick)} misol)", flush=True)


@torch.no_grad()
def evaluate(model, tok, data, args, dev, sense_ids):
    model.eval()
    preds = []
    for s in range(0, len(data.df), 64):
        idx = list(range(s, min(s + 64, len(data.df))))
        enc, mask, cm, _ = data.batch(tok, idx, args.max_len)
        lg = model({k: v.to(dev) for k, v in enc.items()}, mask.to(dev), cm.to(dev))
        preds += lg.argmax(-1).tolist()
    gold = np.array(data.y)
    preds = np.array(preds)
    return {"acc": float((preds == gold).mean()), "macro_f1": float(f1_score(gold, preds, average="macro")),
            "n": len(gold)}, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="wsd/data/wsd_clean.csv")
    ap.add_argument("--model", default="tahrirchi/tahrirchi-bert-base")
    ap.add_argument("--out", default="wsd/model")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head_lr", type=float, default=5e-4)
    ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--proto_per_sense", type=int, default=30)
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

    df = pd.read_csv(args.data)
    sense_ids = sorted(df.sense_id.unique())
    sid2i = {s: i for i, s in enumerate(sense_ids)}
    cand = {w: sorted(sid2i[s] for s in g.sense_id.unique()) for w, g in df.groupby("word")}
    parts = {s: df[df.split == s] for s in ("train", "val", "test")}
    if args.max_train:
        parts["train"] = parts["train"].sample(min(args.max_train, len(parts["train"])), random_state=0)
    if args.max_eval:
        for s in ("val", "test"):
            parts[s] = parts[s].sample(min(args.max_eval, len(parts[s])), random_state=0)
    tr, va, te = (Data(parts[s], sid2i, cand) for s in ("train", "val", "test"))
    print(f"train={len(tr.df)} val={len(va.df)} test={len(te.df)} senses={len(sense_ids)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = SenseModel(args.model, len(sense_ids)).to(dev)
    init_prototypes(model, tok, tr, args, dev)
    m0, _ = evaluate(model, tok, va, args, dev, sense_ids)
    print(f"== fine-tuningdan oldin (faqat prototip) val: {m0}", flush=True)

    head = [model.W, model.scale]
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": args.lr},
                             {"params": head, "lr": args.head_lr, "weight_decay": 0.0}], weight_decay=0.01)
    steps = args.epochs * ((len(tr.df) + args.bs - 1) // args.bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    rnd = random.Random(args.seed)
    best, step, t0, run = m0["acc"], 0, time.time(), None
    os.makedirs(args.out, exist_ok=True)

    def save():
        torch.save(model.state_dict(), f"{args.out}/model.pt")
        tok.save_pretrained(args.out)
        json.dump({"base_model": args.model, "sense_ids": sense_ids, "max_len": args.max_len},
                  open(f"{args.out}/meta.json", "w", encoding="utf-8"), ensure_ascii=False)
    save()

    for ep in range(1, args.epochs + 1):
        model.train()
        idx = list(range(len(tr.df)))
        rnd.shuffle(idx)
        for s in range(0, len(idx), args.bs):
            enc, mask, cm, y = tr.batch(tok, idx[s:s + args.bs], args.max_len)
            lg = model({k: v.to(dev) for k, v in enc.items()}, mask.to(dev), cm.to(dev))
            loss = F.cross_entropy(lg, y.to(dev))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            step += 1
            run = loss.item() if run is None else 0.95 * run + 0.05 * loss.item()
            if step % 25 == 0:
                print(f"ep{ep} step {step}/{steps} loss {run:.4f} {time.time() - t0:.0f}s", flush=True)
        m, _ = evaluate(model, tok, va, args, dev, sense_ids)
        print(f"== epoch {ep} val: {m}", flush=True)
        if m["acc"] > best:
            best = m["acc"]
            save()

    model.load_state_dict(torch.load(f"{args.out}/model.pt", map_location=dev))
    m, preds = evaluate(model, tok, te, args, dev, sense_ids)
    print("== TEST:", m, flush=True)
    t = te.df.assign(pred=[sense_ids[i] for i in preds])
    t["ok"] = t.pred == t.sense_id
    maj = tr.df.groupby("word").sense_id.agg(lambda s: s.value_counts().index[0])
    m["majority_baseline_acc"] = float((t.word.map(maj) == t.sense_id).mean())
    m["per_word_acc"] = t.groupby("word").ok.mean().round(3).sort_values().to_dict()
    json.dump(m, open(f"{args.out}/test_metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    t.to_csv(f"{args.out}/test_predictions.csv", index=False)
    print("== majority baseline:", m["majority_baseline_acc"])
    print("== eng yomon 10 so'z:", dict(list(m["per_word_acc"].items())[:10]))


if __name__ == "__main__":
    main()
