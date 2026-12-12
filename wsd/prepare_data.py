"""dataset (1).xlsx  ->  tozalangan WSD (omonim ma'nosini aniqlash) dataseti.

Ishlatish:
    python wsd/prepare_data.py --xlsx "dataset (1).xlsx" --out wsd/data

Chiqish:
    wsd/data/wsd_clean.csv    word, pos, context, sense_id, sense, split
    wsd/data/senses.json      lug'at: so'z -> [{id, pos, gloss}]  (predict.py shuni ishlatadi)
    wsd/data/report.json      tozalash statistikasi
"""
import argparse
import json
import re
import random
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import pandas as pd

# Kirill harflari lotin harflariga o'xshab ketib, bir xil ma'noni ikkiga bo'lib yuboradi (masalan "хaltadan")
HOMOGLYPHS = str.maketrans({"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y",
                            "к": "k", "н": "h", "т": "t", "м": "m", "в": "b", "і": "i", "ё": "e"})
APOS = str.maketrans({"’": "'", "‘": "'", "ʻ": "'", "ʼ": "'", "`": "'", "´": "'"})

POS_MAP = {
    "ot": "ot", "fe'l": "fe'l", "sifat": "sifat", "ravish": "ravish", "olmosh": "olmosh",
    "yuklama": "yuklama", "ko'makchi": "ko'makchi", "bog'lovchi": "bog'lovchi",
    "taqlid so'z": "taqlid so'z", "taq.so'z": "taqlid so'z",
    "undov so'z": "undov so'z", "da'vat ifodalovchi so'z": "da'vat so'z",
    "modal so'z": "modal so'z", "taqkid so'z": "taqkid so'z",
}


def norm_apos(s: str) -> str:
    return s.translate(APOS)


def clean_text(s: str) -> str:
    s = str(s).replace("\xa0", " ")
    return " ".join(s.split())


def norm_pos(p: str) -> str:
    p = norm_apos(clean_text(p)).lower()
    return POS_MAP.get(p, p)


def sense_key(s: str) -> str:
    """Ma'no matnini taqqoslash uchun normallashtirish (raqamlar, tire-bo'linish, registr, kirill harflar)."""
    s = norm_apos(clean_text(s)).lower().translate(HOMOGLYPHS).replace("-", "")
    s = re.sub(r"[^\w]+", " ", s)
    s = re.sub(r"\b\d+\b", " ", s)
    return " ".join(s.split())


def cluster_senses(keys, thr=0.88):
    """Bir so'z ichida deyarli bir xil ma'no matnlarini birlashtiradi (union-find)."""
    keys = list(keys)
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if SequenceMatcher(None, keys[i], keys[j]).ratio() >= thr:
                parent[find(j)] = find(i)
    return {k: keys[find(i)] for i, k in enumerate(keys)}


def target_found(word: str, context: str) -> bool:
    """So'z (qo'shimchalar bilan) gapda uchraydimi? (taxminiy tekshiruv)"""
    w = norm_apos(word).lower()
    stem = w[:-3] if w.endswith("moq") and len(w) > 6 else w
    ctx = norm_apos(context).lower()
    return stem in ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default="dataset (1).xlsx")
    ap.add_argument("--out", default="wsd/data")
    ap.add_argument("--min_per_sense", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rep = {}

    df = pd.read_excel(a.xlsx, sheet_name=0)
    rep["raw_rows"] = len(df)
    df = df.dropna(subset=["words", "context", "senses", "pos"]).copy()
    rep["after_dropna"] = len(df)

    # manba: "asl" = qo'lda belgilangan; boshqalar (avto-tekshirilgan, qo'lda-LLM) faqat train'ga tushadi
    df["auto"] = (df["manba"].fillna("asl") != "asl") if "manba" in df.columns else False
    df["word"] = df["words"].map(lambda x: norm_apos(clean_text(x)).lower())
    df["context"] = df["context"].map(clean_text)
    df["pos"] = df["pos"].map(norm_pos)
    df["sense_raw"] = df["senses"].map(clean_text)
    df["skey"] = df["sense_raw"].map(sense_key)

    # 1) aniq dublikatlar (so'z + gap + ma'no) va registr/belgi farqli gap dublikatlari
    df["ckey"] = df["context"].map(lambda c: re.sub(r"\W+", "", norm_apos(c).lower()))
    before = len(df)
    df = df.drop_duplicates(["word", "ckey", "skey"])
    rep["dropped_exact_duplicates"] = before - len(df)

    # 2) ma'no variantlarini birlashtirish (har bir so'z ichida)
    canon = {}
    for w, g in df.groupby("word"):
        m = cluster_senses(sorted(g["skey"].unique(), key=lambda k: -(g["skey"] == k).sum()))
        for k, c in m.items():
            canon[(w, k)] = c
    df["ckey_sense"] = [canon[(w, k)] for w, k in zip(df["word"], df["skey"])]
    df = df.drop_duplicates(["word", "ckey", "ckey_sense"])

    # 3) bir xil gapga turli ma'no berilgan (ziddiyatli yorliq) -> olib tashlanadi
    n_lab = df.groupby(["word", "ckey"])["ckey_sense"].transform("nunique")
    rep["dropped_conflicting_labels"] = int((n_lab > 1).sum())
    df = df[n_lab == 1]

    # 4) juda kam misolli ma'nolar va 1 ma'noli so'zlar olib tashlanadi
    cnt = df.groupby(["word", "ckey_sense"])["ckey"].transform("size")
    rep["dropped_rare_sense_rows"] = int((cnt < a.min_per_sense).sum())
    df = df[cnt >= a.min_per_sense]
    ns = df.groupby("word")["ckey_sense"].transform("nunique")
    rep["dropped_single_sense_word_rows"] = int((ns < 2).sum())
    df = df[ns >= 2].copy()

    # 5) sense_id va ma'no matni (klasterdagi eng ko'p uchragan toza matn)
    lex = defaultdict(list)
    sid = {}
    for w, g in df.groupby("word"):
        for ck, gg in sorted(g.groupby("ckey_sense"), key=lambda x: -len(x[1])):
            gloss = gg["sense_raw"].value_counts().index[0]
            pos = gg["pos"].value_counts().index[0]
            sense_id = f"{w}#{len(lex[w])}"
            lex[w].append({"id": sense_id, "pos": pos, "gloss": gloss})
            sid[(w, ck)] = (sense_id, gloss, pos)
    df["sense_id"] = [sid[(w, k)][0] for w, k in zip(df["word"], df["ckey_sense"])]
    df["sense"] = [sid[(w, k)][1] for w, k in zip(df["word"], df["ckey_sense"])]
    df["pos"] = [sid[(w, k)][2] for w, k in zip(df["word"], df["ckey_sense"])]

    # 6) so'z gapda topilmaydigan qatorlar haqida statistika (o'chirilmaydi)
    df["found"] = [target_found(w, c) for w, c in zip(df["word"], df["context"])]
    rep["target_not_found_in_context"] = int((~df["found"]).sum())

    # 7) stratifikatsiyalangan split: har bir ma'no bo'yicha 80/10/10
    rnd = random.Random(a.seed)
    split = {i: "train" for i in df.index[df["auto"]]}
    for sid_, g in df[~df["auto"]].groupby("sense_id"):
        idx = list(g.index)
        rnd.shuffle(idx)
        n = len(idx)
        k = max(1, round(0.1 * n))
        for i in idx[:k]:
            split[i] = "test"
        for i in idx[k:2 * k] if n >= 5 else []:
            split[i] = "val"
        for i in idx[(2 * k if n >= 5 else k):]:
            split[i] = "train"
    # faqat avto-qatorlardan iborat ma'nolar (qo'lda belgilangani yo'q) ham train'da qoladi
    df["split"] = df.index.map(split)

    out = df[["word", "pos", "context", "sense_id", "sense", "split", "auto"]].reset_index(drop=True)
    import os
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(f"{a.out}/wsd_clean.csv", index=False)
    with open(f"{a.out}/senses.json", "w", encoding="utf-8") as f:
        json.dump(lex, f, ensure_ascii=False, indent=1)

    rep.update({
        "final_rows": len(out), "words": out.word.nunique(), "senses": out.sense_id.nunique(),
        "split_sizes": out.split.value_counts().to_dict(),
        "senses_per_word": dict(Counter(len(v) for v in lex.values())),
    })
    # majority-baseline: har bir so'z uchun train'dagi eng ko'p uchragan ma'no
    maj = out[out.split == "train"].groupby("word").sense_id.agg(lambda s: s.value_counts().index[0])
    te = out[out.split == "test"]
    rep["majority_baseline_acc"] = float((te.word.map(maj) == te.sense_id).mean())
    with open(f"{a.out}/report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
