"""`tasks` branchidagi arxivlar (har bir omonim so'z uchun alohida .txt, ichida gaplar) -> bitta jadval.

Muhim: bu fayllar so'z bo'yicha emas, qism-satr bo'yicha yig'ilgan ("un" faylida "Novotnining" ham bor).
Shuning uchun faqat omonim so'z haqiqatan qatnashgan gaplar (aynan yoki qo'shimchali shaklda) olinadi.

Arxivlarni avval alohida bo'sh papkaga oching (zip: unzip, rar: bsdtar -xf), so'ng:
    python wsd/build_pool.py --src <ochilgan_papka> --omonim "omonimlar (5).xlsx" --out wsd/data/pool.csv

Chiqish: word, sentence, form (gapdagi shakl)
"""
import argparse
import glob
import os
import re
import sys
from collections import defaultdict

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textutil import clean_text, find_target, is_proper_name, norm_apos  # noqa: E402


def decode_name(s):
    """Fayl nomlaridagi '#U2018' kabi kodlangan belgilarni qaytaradi."""
    return re.sub(r"#u([0-9a-f]{4})", lambda m: chr(int(m.group(1), 16)), s, flags=re.I)


def sent_key(s):
    return re.sub(r"\W+", "", norm_apos(s).lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--omonim", default="omonimlar (5).xlsx")
    ap.add_argument("--out", default="wsd/data/pool.csv")
    ap.add_argument("--min_len", type=int, default=15)
    a = ap.parse_args()

    om = pd.read_excel(a.omonim)
    om.columns = ["n", "omonim", "pos", "defn"]
    known = {norm_apos(str(w)).strip().lower() for w in om.omonim}

    sents = defaultdict(dict)
    skipped = defaultdict(int)
    for p in glob.glob(f"{a.src}/**/*.txt", recursive=True):
        w = norm_apos(decode_name(re.sub(r"\s*\.txt$", "", os.path.basename(p)))).strip().lower()
        if w not in known:
            skipped[w] += 1
            continue
        for line in open(p, encoding="utf-8", errors="replace"):
            line = clean_text(line)
            if len(line) >= a.min_len:
                sents[w].setdefault(sent_key(line), line)

    rows, dropped = [], 0
    for w, d in sents.items():
        for s in d.values():
            t = find_target(w, s)
            if t and not is_proper_name(s, t[0], t[1]):
                rows.append((w, s, t[2]))
            else:
                dropped += 1
    df = pd.DataFrame(rows, columns=["word", "sentence", "form"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} gap, {df.word.nunique()} so'z -> {a.out} (so'z qatnashmagani yoki xususiy ism bo'lgani uchun tashlandi: {dropped})")
    print("omonimlar (5) da yo'q fayl nomlari (o'tkazib yuborildi):", sorted(skipped))


if __name__ == "__main__":
    main()
