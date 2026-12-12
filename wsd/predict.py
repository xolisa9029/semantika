"""Gap ichidagi omonim so'zlarni topib, ma'nosini aniqlaydi.

    python wsd/predict.py --text "Bozorda yog' narxi oshdi."
    python wsd/predict.py            # interaktiv rejim
"""
import argparse
import json
import re
import sys

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from train import GlossScorer, make_pairs  # noqa: E402
from prepare_data import norm_apos  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def find_homonyms(sentence, lex):
    """Gapdagi token lug'atdagi so'zning o'zi yoki uning qo'shimchali shakli bo'lsa topiladi.
    -moq bilan tugagan fe'llar uchun o'zak (-moq siz) olinadi. Eng uzun mos kelgan so'z tanlanadi."""
    found = []
    for m in re.finditer(r"[\w'`‘’ʻʼ-]+", sentence):
        tok = norm_apos(m.group()).lower()
        best = None
        for w in lex:
            stem = w[:-3] if w.endswith("moq") and len(w) > 6 else w
            if tok == w or (tok.startswith(stem) and len(tok) - len(stem) <= 6 and len(stem) >= 3):
                if best is None or len(stem) > len(best[1]):
                    best = (w, stem)
        if best:
            found.append((m.group(), best[0], m.start()))
    return found


class Disambiguator:
    def __init__(self, model_dir="wsd/model", lex_path="wsd/data/senses.json"):
        self.lex = json.load(open(lex_path, encoding="utf-8"))
        meta = json.load(open(f"{model_dir}/meta.json", encoding="utf-8"))
        self.max_len = meta["max_len"]
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = GlossScorer(meta["base_model"])
        self.model.load_state_dict(torch.load(f"{model_dir}/model.pt", map_location="cpu"))
        self.model.eval()

    @torch.no_grad()
    def __call__(self, sentence):
        out = []
        for surface, word, pos in find_homonyms(sentence, self.lex):
            enc, _ = make_pairs(self.tok, [(word, sentence)], self.lex, self.max_len)
            p = torch.softmax(self.model(enc), -1)
            top = int(p.argmax())
            g = self.lex[word][top]
            out.append({"so'z": surface, "omonim": word, "so'z_turkumi": g["pos"],
                        "ma'no": g["gloss"], "ishonch": round(float(p[top]), 3)})
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text")
    ap.add_argument("--model_dir", default="wsd/model")
    a = ap.parse_args()
    d = Disambiguator(a.model_dir)
    texts = [a.text] if a.text else iter(lambda: input("gap> "), "")
    for t in texts:
        res = d(t)
        print(json.dumps(res, ensure_ascii=False, indent=1) if res else "Gapda lug'atdagi omonim so'z topilmadi.")


if __name__ == "__main__":
    main()
