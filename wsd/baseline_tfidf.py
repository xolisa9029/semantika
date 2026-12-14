"""So'z bo'yicha TF-IDF (belgi n-gram 2-5) + logistik regressiya bazaviy usuli.
Ishlatish: python wsd/baseline_tfidf.py   (wsd/data/wsd_clean.csv dagi bo'linishda;
McNemar uchun wsd/model/test_predictions.csv mavjud bo'lsa taqqoslaydi)."""
import os
import warnings

import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(ROOT, "data", "wsd_clean.csv"))
tr, te = d[d.split == "train"], d[d.split == "test"]
pred = {}
for w, g in te.groupby("word"):
    t = tr[tr.word == w]
    if t.sense_id.nunique() < 2:
        pred.update({i: t.sense_id.iloc[0] for i in g.index})
        continue
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    m = LogisticRegression(C=10, max_iter=1000).fit(v.fit_transform(t.context), t.sense_id)
    pred.update(dict(zip(g.index, m.predict(v.transform(g.context)))))
te = te.assign(p=pd.Series(pred))
ok = (te.p == te.sense_id).values
print(f"TF-IDF acc {ok.mean():.4f}  macro-F1 {f1_score(te.sense_id, te.p, average='macro'):.4f}")
pp = os.path.join(ROOT, "model", "test_predictions.csv")
if os.path.exists(pp):
    p = pd.read_csv(pp)
    if len(p) == len(te) and (p.context.values == te.context.values).all():
        b, c = int((ok & ~p.ok.values).sum()), int((~ok & p.ok.values).sum())
        print(f"faqat TF-IDF to'g'ri: {b}, faqat BERT to'g'ri: {c}, McNemar p={binomtest(b, b + c, 0.5).pvalue:.2g}")
