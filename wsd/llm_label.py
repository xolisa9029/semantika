"""Yangi so'zlar uchun gaplarni qo'lda (LLM yordamida) belgilash vositasi.

1) sample: har bir so'zdan xilma-xil gaplar tanlanadi va tekshirish uchun partiyalarga bo'linadi
       python wsd/llm_label.py sample --pool wsd/data/pool.csv --work <papka>
2) show:   partiyani o'qish uchun chiqaradi (so'z, nomzod ma'nolar, raqamlangan gaplar)
       python wsd/llm_label.py show --work <papka> --batch 0
3) apply:  labels.txt  (har qatorda:  so'z | 1 2 1 0 ...  0 = noaniq/mos emas) dan jadval quradi
       python wsd/llm_label.py apply --work <papka> --out wsd/data/added_new.csv
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textutil import clean_text, find_target, norm_apos, norm_pos  # noqa: E402


def local_window(sent, t, k=8):
    toks = list(re.finditer(r"[\w']+", sent))
    idx = next(i for i, m in enumerate(toks) if m.start() == t[0])
    lo, hi = max(0, idx - k), min(len(toks), idx + k + 1)
    a, b = toks[lo].start(), toks[hi - 1].end()
    txt = sent[a:t[0]] + "[[" + sent[t[0]:t[1]] + "]]" + sent[t[1]:b]
    return ("… " if lo > 0 else "") + txt + (" …" if hi < len(toks) else "")


def senses_of(om, w, lex=None):
    if lex and w in lex:      # datasetdagi tozalangan ma'nolar (id lar mos tushishi uchun)
        return [(x["pos"], x["gloss"]) for x in lex[w]]
    g = om[om.w == w]
    return [(norm_pos(r.pos), clean_text(r.defn) if isinstance(r.defn, str) else "") for r in g.itertuples()]


def cmd_sample(a):
    om = pd.read_excel(a.omonim)
    om.columns = ["n", "omonim", "pos", "defn"]
    om["w"] = om.omonim.astype(str).map(lambda x: norm_apos(x).strip().lower())
    pool = pd.read_csv(a.pool)
    skip = set()
    if a.exclude:
        ex = pd.read_excel(a.exclude)
        skip = {norm_apos(str(w)).strip().lower() for w in ex["words"]}
    nsen = om.groupby("w").size()
    lex = json.load(open(a.lex, encoding="utf-8")) if a.lex else None
    skip |= {norm_apos(x).strip().lower() for x in a.skip_words.split(",") if x.strip()}
    words = [w for w, g in pool.groupby("word")
             if w not in skip and max(nsen.get(w, 0), len(lex.get(w, [])) if lex else 0) >= 2 and len(g) >= a.min_pool]
    os.makedirs(a.work, exist_ok=True)
    items = {}
    for w in sorted(words):
        g = pool[pool.word == w].drop_duplicates("sentence").reset_index(drop=True)
        # xilma-xillik: lokal kontekst bo'yicha klasterlab, har bir klasterdan bitta gap
        wins = []
        for s in g.sentence:
            t = find_target(w, s)
            wins.append(local_window(s, t) if t else s)
        n = min(a.per_word, len(g))
        if len(g) > n:
            X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit_transform(wins)
            lab = KMeans(n, n_init=1, random_state=0).fit_predict(X)
            pick = []
            rng = np.random.RandomState(0)
            for c in range(n):
                m = np.where(lab == c)[0]
                if len(m):
                    pick.append(int(rng.choice(m)))
            g = g.iloc[pick].reset_index(drop=True)
            wins = [wins[i] for i in pick]
        items[w] = {"senses": senses_of(om, w, lex), "sentences": list(g.sentence), "windows": wins}
    json.dump(items, open(f"{a.work}/items.json", "w", encoding="utf-8"), ensure_ascii=False)
    ws = list(items)
    batches = [ws[i:i + a.batch_size] for i in range(0, len(ws), a.batch_size)]
    json.dump(batches, open(f"{a.work}/batches.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(ws)} so'z, {sum(len(v['sentences']) for v in items.values())} gap, {len(batches)} partiya")


def cmd_show(a):
    items = json.load(open(f"{a.work}/items.json", encoding="utf-8"))
    for w in json.load(open(f"{a.work}/batches.json", encoding="utf-8"))[a.batch]:
        it = items[w]
        print(f"\n## {w}")
        for i, (pos, d) in enumerate(it["senses"], 1):
            print(f"  {i}) [{pos}] {d[:a.gloss_len]}")
        for i, win in enumerate(it["windows"], 1):
            print(f"  {i}. {win[:a.win_len]}")


def cmd_apply(a):
    items = json.load(open(f"{a.work}/items.json", encoding="utf-8"))
    rows, bad = [], []
    for line in open(f"{a.work}/labels.txt", encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip() or line.startswith("#"):
            continue
        w, labs = line.split("|", 1)
        w = w.strip()
        it = items.get(w)
        labs = labs.split()
        if not it or len(labs) != len(it["sentences"]):
            bad.append((w, len(labs), len(it["sentences"]) if it else None))
            continue
        for lab, s in zip(labs, it["sentences"]):
            k = int(lab)
            if k <= 0 or k > len(it["senses"]):
                continue
            pos, d = it["senses"][k - 1]
            rows.append((w, pos, s, f"{w}#{k - 1}", d))
    df = pd.DataFrame(rows, columns=["word", "pos", "context", "sense_id", "sense"])
    df.to_csv(a.out, index=False)
    print(f"{len(df)} qator, {df.word.nunique()} so'z -> {a.out}")
    if bad:
        print("uzunligi mos kelmagan qatorlar:", bad[:10])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--pool", default="wsd/data/pool.csv")
    s.add_argument("--omonim", default="omonimlar (5).xlsx")
    s.add_argument("--exclude", default="", help="shu fayldagi so'zlar o'tkazib yuboriladi")
    s.add_argument("--lex", default="", help="senses.json: mavjud so'zlar uchun dataset ma'nolari")
    s.add_argument("--skip_words", default="", help="vergul bilan ajratilgan so'zlar o'tkazib yuboriladi")
    s.add_argument("--per_word", type=int, default=12)
    s.add_argument("--min_pool", type=int, default=3)
    s.add_argument("--batch_size", type=int, default=25)
    s.add_argument("--work", required=True)
    s.set_defaults(f=cmd_sample)
    s = sub.add_parser("show")
    s.add_argument("--work", required=True)
    s.add_argument("--batch", type=int, default=0)
    s.add_argument("--gloss_len", type=int, default=110)
    s.add_argument("--win_len", type=int, default=170)
    s.set_defaults(f=cmd_show)
    s = sub.add_parser("apply")
    s.add_argument("--work", required=True)
    s.add_argument("--out", default="wsd/data/added_new.csv")
    s.set_defaults(f=cmd_apply)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
