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
from train import SenseModel, prepare, tokenize  # noqa: E402
from textutil import find_target, is_proper_name  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def find_homonyms(sentence, lex):
    """Gapdagi omonimlarni topadi (textutil.find_target: faqat so'z shakllanishidagi qo'shimchalar,
    gap boshidan keyingi bosh harfli tokenlar -- atoqli ot -- hisobga olinmaydi)."""
    found, seen = [], set()
    for w in lex:
        t = find_target(w, sentence)
        if t and not is_proper_name(sentence, t[0], t[1]) and t[0] not in seen:
            seen.add(t[0])
            found.append((sentence[t[0]:t[1]], w, t[0]))
    return sorted(found, key=lambda x: x[2])


class Disambiguator:
    def __init__(self, model_dir="wsd/model", lex_path="wsd/data/senses.json"):
        self.lex = json.load(open(lex_path, encoding="utf-8"))
        meta = json.load(open(f"{model_dir}/meta.json", encoding="utf-8"))
        self.max_len = meta["max_len"]
        self.sense_ids = meta["sense_ids"]
        self.sid2i = {s: i for i, s in enumerate(self.sense_ids)}
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = SenseModel(meta["base_model"], len(self.sense_ids))
        self.model.load_state_dict(torch.load(f"{model_dir}/model.pt", map_location="cpu"))
        self.model.eval()
        self.gloss = {s["id"]: s for v in self.lex.values() for s in v}

    @torch.no_grad()
    def __call__(self, sentence):
        out = []
        for surface, word, _ in find_homonyms(sentence, self.lex):
            cands = [self.sid2i[s["id"]] for s in self.lex[word] if s["id"] in self.sid2i]
            if len(cands) < 2:
                continue
            texts, spans = prepare([word], [sentence])
            enc, mask = tokenize(self.tok, texts, spans, self.max_len)
            cm = torch.zeros(1, len(self.sense_ids), dtype=torch.bool)
            cm[0, cands] = True
            p = torch.softmax(self.model(enc, mask, cm), -1)[0]
            top = int(p.argmax())
            g = self.gloss[self.sense_ids[top]]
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
