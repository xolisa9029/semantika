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
from train import WSDModel  # noqa: E402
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
        self.sense_ids = meta["sense_ids"]
        self.sid2i = {s: i for i, s in enumerate(self.sense_ids)}
        self.max_len = meta["max_len"]
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = WSDModel(meta["base_model"], len(self.sense_ids))
        self.model.load_state_dict(torch.load(f"{model_dir}/model.pt", map_location="cpu"))
        self.model.eval()
        self.glosses = {s["id"]: s for v in self.lex.values() for s in v}

    @torch.no_grad()
    def __call__(self, sentence):
        out = []
        for surface, word, pos in find_homonyms(sentence, self.lex):
            enc = self.tok(word, sentence, truncation="only_second", max_length=self.max_len, return_tensors="pt")
            cm = torch.zeros(1, len(self.sense_ids), dtype=torch.bool)
            cm[0, [self.sid2i[s["id"]] for s in self.lex[word]]] = True
            lg = self.model(enc["input_ids"], enc["attention_mask"], cm, enc.get("token_type_ids"))
            p = torch.softmax(lg, -1)[0]
            top = int(p.argmax())
            g = self.glosses[self.sense_ids[top]]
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
