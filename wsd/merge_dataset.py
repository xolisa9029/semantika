"""Yangi (avtomatik/yarim avtomatik) belgilangan qatorlarni dataset (1).xlsx ga qo'shadi.

    python wsd/merge_dataset.py --xlsx "dataset (1).xlsx" --out "dataset (1).xlsx" \
        --add wsd/data/added_known.csv:avto-tekshirilgan --add wsd/data/added_new.csv:qo'lda-LLM

Asl ustunlar (words, context, pos, senses) o'zgarmaydi; `manba` ustuni qo'shiladi: asl qatorlar -> "asl".
Qo'shilgan gaplar datasetda mavjud bo'lsa (so'z + gap bo'yicha) qayta qo'shilmaydi.
"""
import argparse
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textutil import norm_apos  # noqa: E402


def ckey(s):
    return re.sub(r"\W+", "", norm_apos(str(s)).lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default="dataset (1).xlsx")
    ap.add_argument("--out", default="dataset (1).xlsx")
    ap.add_argument("--add", action="append", required=True, help="fayl.csv:manba")
    a = ap.parse_args()

    base = pd.read_excel(a.xlsx, sheet_name=0)
    # asl so'z yozilishi (bosh/kichik harf): eng ko'p uchragan shakl
    low = base["words"].astype(str).map(lambda x: norm_apos(x).strip().lower())
    form = {k: g.value_counts().index[0] for k, g in base["words"].groupby(low)}
    have = set(zip(base["words"].astype(str).map(lambda x: norm_apos(x).strip().lower()), base["context"].map(ckey)))

    new = []
    for spec in a.add:
        path, manba = spec.rsplit(":", 1)
        d = pd.read_csv(path)
        n0 = 0
        for r in d.itertuples():
            k = (norm_apos(r.word).strip().lower(), ckey(r.context))
            if k in have:
                continue
            have.add(k)
            n0 += 1
            new.append({"words": form.get(k[0], r.word.capitalize()), "context": r.context, "pos": r.pos,
                        "senses": r.sense, "manba": manba})
        print(f"{path}: {n0} yangi qator ({manba})")
    from openpyxl import load_workbook
    wb = load_workbook(a.xlsx)
    ws = wb.worksheets[0]
    if ws.cell(1, 5).value != "manba":
        ws.cell(1, 5, "manba")
        for r in range(2, ws.max_row + 1):
            if ws.cell(r, 1).value is not None:
                ws.cell(r, 5, "asl")
    for r in new:
        ws.append([r["words"], r["context"], r["pos"], r["senses"], r["manba"]])
    wb.save(a.out)
    out = new
    print(f"jami {len(base) + len(new)} qator ({len(base)} asl + {len(new)} yangi) -> {a.out}")


if __name__ == "__main__":
    main()
