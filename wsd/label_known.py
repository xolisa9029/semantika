"""Datasetda allaqachon bor (qo'lda belgilangan) so'zlar uchun yangi gaplarga avtomatik ma'no berish.

Har bir so'z uchun datasetdagi belgilangan misollardan TF-IDF + logistik regressiya o'rgatiladi,
so'ng pool.csv dagi yangi gaplarga faqat yuqori ishonchli (prob >= --thr) yorliqlar beriladi.

    python wsd/label_known.py --pool wsd/data/pool.csv --out wsd/data/added_known.csv
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textutil import find_target, norm_apos  # noqa: E402


def window(word, sent, k=5):
    """Omonim so'z atrofidagi k ta so'z (lokal kontekst): har bir so'z oddiy va chap/o'ng belgisi bilan beriladi."""
    t = find_target(word, sent)
    toks = re.findall(r"[\w']+", norm_apos(sent).lower())
    if not t:
        return " ".join(toks)
    pos = len(re.findall(r"[\w']+", norm_apos(sent[:t[0]])))
    out = ["TARGET"]
    for i in range(max(0, pos - k), min(len(toks), pos + k + 1)):
        if i != pos:
            out += [toks[i], ("L_" if i < pos else "R_") + toks[i]]
    return " ".join(out + toks)


def feats(df):
    return [window(w, s) for w, s in zip(df.word, df.context)]


def ckey(s):
    return re.sub(r"\W+", "", norm_apos(s).lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="wsd/data/wsd_clean.csv")
    ap.add_argument("--pool", default="wsd/data/pool.csv")
    ap.add_argument("--out", default="wsd/data/added_known.csv")
    ap.add_argument("--thr", type=float, default=0.9)
    ap.add_argument("--cap", type=int, default=100, help="har bir ma'no uchun maksimal yangi gap")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    clean = pd.read_csv(a.clean)
    pool = pd.read_csv(a.pool).rename(columns={"sentence": "context"})
    have = set(zip(clean.word, clean.context.map(ckey)))
    pool = pool[[(w, ckey(c)) not in have for w, c in zip(pool.word, pool.context)]]
    rng = np.random.RandomState(a.seed)
    out, stats = [], []
    for w, g in clean.groupby("word"):
        p = pool[pool.word == w]
        if len(p) == 0:
            continue
        vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, token_pattern=r"\S+")
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
        Xg = hstack([vw.fit_transform(feats(g)), vc.fit_transform(g.context)]).tocsr()
        clf = LogisticRegression(max_iter=500, C=10).fit(Xg, g.sense_id)
        Xp = hstack([vw.transform(feats(p)), vc.transform(p.context)]).tocsr()
        pr = clf.predict_proba(Xp)
        top = pr.argmax(1)
        conf = pr.max(1)
        sel = p.assign(sense_id=clf.classes_[top], prob=conf)
        sel = sel[sel.prob >= a.thr]
        # har bir ma'no uchun tasodifiy tanlab, cap bilan cheklash (faqat oson misollar emas, xilma-xillik uchun)
        parts = []
        for sid, gg in sel.groupby("sense_id"):
            parts.append(gg.iloc[rng.permutation(len(gg))[:a.cap]])
        sel = pd.concat(parts) if parts else sel.iloc[:0]
        info = g.drop_duplicates("sense_id").set_index("sense_id")[["pos", "sense"]]
        sel = sel.join(info, on="sense_id")
        sel["word"] = w
        out.append(sel[["word", "pos", "context", "sense_id", "sense", "prob"]])
        stats.append((w, len(p), len(sel)))
    res = pd.concat(out)
    res.to_csv(a.out, index=False)
    st = pd.DataFrame(stats, columns=["word", "pool", "added"])
    print(f"{len(res)} yangi belgilangan gap, {res.word.nunique()} so'z -> {a.out}")
    print(f"pool (dublikatsiz): {st.pool.sum()}, qabul qilingan: {st.added.sum()}")
    print(res.sense_id.value_counts().describe())


if __name__ == "__main__":
    main()
