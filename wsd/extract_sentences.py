"""Katta matn fayllaridan (qonun, qaror kabi hujjatlar) gaplarni ajratib, omonim so'z qatnashganlarini topadi.

    python wsd/extract_sentences.py --omonim "omonimlar (5).xlsx" --out wsd/data/pool_docs.csv FAYL1 FAYL2 ...
Chiqish: word, sentence, form, source, cyr (kirilldan o'girilgan bo'lsa True)
"""
import argparse
import os
import re
import sys
from collections import defaultdict

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textutil import clean_text, find_target, is_proper_name, norm_apos  # noqa: E402
from translit import is_uzbek_cyrillic, to_latin  # noqa: E402

CYR = re.compile(r"[Ѐ-ӿ]")
SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-ZА-ЯЎҚҒҲ\"“«(0-9])|\n+")


def sentences(text):
    """(gap, kirillmi) -- kirill gaplar faqat o'zbekcha bo'lsa (ў қ ғ ҳ bor) lotinga o'giriladi."""
    for part in SPLIT.split(text):
        s = clean_text(part)
        if not 25 <= len(s) <= 400:
            continue
        if not CYR.search(s):
            yield s, False
        elif is_uzbek_cyrillic(s):
            yield clean_text(to_latin(s)), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--omonim", default="omonimlar (5).xlsx")
    ap.add_argument("--out", default="wsd/data/pool_docs.csv")
    a = ap.parse_args()
    om = pd.read_excel(a.omonim)
    om.columns = ["n", "omonim", "pos", "defn"]
    lex = sorted({norm_apos(str(w)).strip().lower() for w in om.omonim if len(str(w).strip()) >= 3})
    by_prefix = defaultdict(list)           # tez qidirish: birinchi 3 harf
    for w in lex:
        by_prefix[w[:3]].append(w)
    tok = re.compile(r"[\w']+")
    rows, seen, total, cyr = [], set(), 0, 0
    for f in a.files:
        raw = open(f, encoding="utf-8", errors="replace").read()
        cyr += len(CYR.findall(raw))
        src = os.path.basename(f).split("-", 1)[-1]
        for s, was_cyr in sentences(raw):
            total += 1
            key = re.sub(r"\W+", "", norm_apos(s).lower())
            if key in seen:
                continue
            seen.add(key)
            found = set()
            for t in tok.findall(norm_apos(s).lower()):
                for w in by_prefix.get(t[:3], ()):
                    if w in found:
                        continue
                    r = find_target(w, s)
                    if r and not is_proper_name(s, r[0], r[1]) and r[2].lower().translate(str.maketrans("", "", "'")) \
                            and norm_apos(r[2]).lower().startswith(w[:max(3, len(w) - 3)]):
                        found.add(w)
                        rows.append((w, s, r[2], src, was_cyr))
    df = pd.DataFrame(rows, columns=["word", "sentence", "form", "source", "cyr"])
    df.to_csv(a.out, index=False)
    print(f"lotin gaplar: {total}, kirill harflar: {cyr}, omonim topilgan qatorlar: {len(df)}, so'z: {df.word.nunique()}")
    print(df.word.value_counts().head(25).to_dict())


if __name__ == "__main__":
    main()
