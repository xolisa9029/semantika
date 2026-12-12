"""Mavjud so'zlar uchun avtomatik belgilangan gaplarni tanlab tekshirish (precision) orqali qabul qilish.

Klassifikator (TF-IDF + LR, datasetdagi misollarda o'qitilgan) yangi gaplarga ma'no beradi. Kam uchraydigan
ma'nolarda u xato qilishi mumkin, shuning uchun har bir so'zdan namuna olib qo'lda tekshiriladi va faqat
namunada yetarlicha to'g'ri chiqqan so'zlarning yorliqlari qabul qilinadi.

    python wsd/review_known.py propose --pool P --work W      # nomzodlar va tekshirish namunasi
    python wsd/review_known.py show --work W --batch 0        # namunani o'qish
    python wsd/review_known.py apply --work W --out CSV       # W/review.txt dan natija
review.txt qatori:  so'z | 1 1 0 1 ...   (1 = klassifikator ma'nosi to'g'ri, 0 = xato/noaniq)
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_known import ckey, feats  # noqa: E402
from llm_label import local_window  # noqa: E402
from textutil import find_target  # noqa: E402


def cmd_propose(a):
    clean = pd.read_csv(a.clean)
    pool = pd.read_csv(a.pool).rename(columns={"sentence": "context"})
    have = set(zip(clean.word, clean.context.map(ckey)))
    pool = pool[[(w, ckey(c)) not in have for w, c in zip(pool.word, pool.context)]]
    rng = np.random.RandomState(0)
    cands, items = [], {}
    for w, g in clean.groupby("word"):
        p = pool[pool.word == w].reset_index(drop=True)
        if len(p) == 0:
            continue
        dom = g.sense_id.value_counts().index[0]
        vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"\S+")
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
        X = hstack([vw.fit_transform(feats(g)), vc.fit_transform(g.context)]).tocsr()
        clf = LogisticRegression(max_iter=500, C=10).fit(X, g.sense_id)
        pr = clf.predict_proba(hstack([vw.transform(feats(p)), vc.transform(p.context)]).tocsr())
        p = p.assign(pred=clf.classes_[pr.argmax(1)], prob=pr.max(1))
        minor = p[(p.pred != dom) & (p.prob >= a.minor_thr)]
        if len(minor) < a.min_minor:
            continue
        # tekshirish namunasi: faqat kam uchraydigan ma'no nomzodlari (eng xavfli qism)
        samp = minor.iloc[rng.permutation(len(minor))[:a.n_review]]
        senses = g.drop_duplicates("sense_id")[["sense_id", "pos", "sense"]].reset_index(drop=True)
        sid_pos = {s: i + 1 for i, s in enumerate(senses.sense_id)}
        wins = []
        for s in samp.context:
            t = find_target(w, s)
            wins.append(local_window(s, t) if t else s)
        items[w] = {"senses": [(r.pos, r.sense) for r in senses.itertuples()],
                    "pred": [sid_pos[x] for x in samp.pred], "windows": wins, "sentences": list(samp.context),
                    "n_minor": int(len(minor))}
        p["dominant"] = dom
        cands.append(p.assign(word=w))
    os.makedirs(a.work, exist_ok=True)
    pd.concat(cands).to_csv(f"{a.work}/candidates.csv", index=False)
    json.dump(items, open(f"{a.work}/review_items.json", "w", encoding="utf-8"), ensure_ascii=False)
    ws = list(items)
    json.dump([ws[i:i + a.batch_size] for i in range(0, len(ws), a.batch_size)],
              open(f"{a.work}/review_batches.json", "w", encoding="utf-8"))
    print(f"{len(ws)} so'z tekshiruvga, {sum(len(v['windows']) for v in items.values())} gap")


def cmd_show(a):
    items = json.load(open(f"{a.work}/review_items.json", encoding="utf-8"))
    for w in json.load(open(f"{a.work}/review_batches.json", encoding="utf-8"))[a.batch]:
        it = items[w]
        print(f"\n## {w}")
        for i, (pos, d) in enumerate(it["senses"], 1):
            print(f"  {i}) [{pos}] {d[:a.gloss_len]}")
        for i, (win, pr) in enumerate(zip(it["windows"], it["pred"]), 1):
            print(f"  {i}. ->{pr}  {win[:a.win_len]}")


def cmd_apply(a):
    items = json.load(open(f"{a.work}/review_items.json", encoding="utf-8"))
    cands = pd.read_csv(f"{a.work}/candidates.csv")
    clean = pd.read_csv(a.clean)
    info = clean.drop_duplicates("sense_id").set_index("sense_id")[["pos", "sense"]]
    out, rep = [], []
    for line in open(f"{a.work}/review.txt", encoding="utf-8"):
        if "|" not in line or line.startswith("#"):
            continue
        w, labs = line.split("|", 1)
        w = w.strip()
        labs = [int(x) for x in labs.split()]
        it = items[w]
        assert len(labs) == len(it["windows"]), (w, len(labs), len(it["windows"]))
        prec = sum(labs) / len(labs)
        ok = prec >= a.min_prec
        rep.append((w, len(labs), prec, ok))
        if not ok:
            continue
        c = cands[cands.word == w]
        bad = {s for s, l in zip(it["sentences"], labs) if l == 0}   # tekshirilgan xatolar chiqariladi
        c = c[~c.context.isin(bad)]
        sel = c[(c.pred != c.dominant) & (c.prob >= a.minor_thr)]
        dom = c[(c.pred == c.dominant) & (c.prob >= a.dom_thr)]
        rng = np.random.RandomState(1)
        for df_ in (sel, dom):
            for sid, gg in df_.groupby("pred"):
                out.append(gg.iloc[rng.permutation(len(gg))[:a.cap]].assign(word=w))
    res = pd.concat(out)
    res = res.join(info, on="pred").rename(columns={"pred": "sense_id"})
    res[["word", "pos", "context", "sense_id", "sense", "prob"]].to_csv(a.out, index=False)
    r = pd.DataFrame(rep, columns=["word", "n", "precision", "accepted"])
    print(r.to_string(index=False))
    print(f"qabul qilingan so'zlar: {int(r.accepted.sum())}/{len(r)}; qatorlar: {len(res)} -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("propose")
    s.add_argument("--clean", default="wsd/data/wsd_clean.csv")
    s.add_argument("--pool", default="wsd/data/pool.csv")
    s.add_argument("--work", required=True)
    s.add_argument("--minor_thr", type=float, default=0.6)
    s.add_argument("--min_minor", type=int, default=8)
    s.add_argument("--n_review", type=int, default=10)
    s.add_argument("--batch_size", type=int, default=30)
    s.set_defaults(f=cmd_propose)
    s = sub.add_parser("show")
    s.add_argument("--work", required=True)
    s.add_argument("--batch", type=int, default=0)
    s.add_argument("--gloss_len", type=int, default=80)
    s.add_argument("--win_len", type=int, default=130)
    s.set_defaults(f=cmd_show)
    s = sub.add_parser("apply")
    s.add_argument("--clean", default="wsd/data/wsd_clean.csv")
    s.add_argument("--work", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--min_prec", type=float, default=0.8)
    s.add_argument("--minor_thr", type=float, default=0.6)
    s.add_argument("--dom_thr", type=float, default=0.9)
    s.add_argument("--cap", type=int, default=100)
    s.set_defaults(f=cmd_apply)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
