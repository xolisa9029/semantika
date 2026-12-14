"""Umumiy yordamchi funksiyalar: apostrof normallashtirish, gapda omonim so'zni topish, POS kodlari."""
import re

APOS = str.maketrans({"’": "'", "‘": "'", "ʻ": "'", "ʼ": "'", "`": "'", "´": "'"})
TOKEN = re.compile(r"[\w']+")


def norm_apos(s: str) -> str:
    return s.translate(APOS)


def clean_text(s) -> str:
    return " ".join(str(s).replace("\xa0", " ").split())


# Faqat sintaktik (egalik, kelishik, ko'plik) qo'shimchalar. So'z yasovchi (-cha, -li, -lik, -siz, -chi, -dek ...)
# qo'shimchalar ma'noni o'zgartirgani uchun ataylab kiritilmagan ("bar" + "cha" = "barcha").
_NOUN_SUF = [
    "", "lar", "ning", "ni", "da", "dan", "dagi", "niki", "ga", "ka", "qa",
    "i", "si", "im", "ing", "imiz", "ingiz", "lari", "ini", "ida", "idan", "iga", "ining",
    "larni", "larning", "lardan", "larda", "larga", "imni", "ingni", "gacha",
]
_SUF = sorted(set(_NOUN_SUF), key=len, reverse=True)


def _suffix_ok(word: str, rest: str) -> bool:
    if rest not in _SUF:
        return False
    # jo'nalish kelishigi: -ka faqat k dan, -qa faqat q dan keyin; -ga qolgan hollarda
    if rest.startswith("ka") and not word.endswith("k"):
        return False
    if rest.startswith("qa") and not word.endswith("q"):
        return False
    if rest.startswith("ga") and word[-1:] in ("k", "q"):
        return False
    return True


def stem_of(word: str) -> str:
    w = norm_apos(word).lower()
    return w[:-3] if w.endswith("moq") and len(w) > 6 else w


def is_proper_name(sentence: str, start: int, end: int) -> bool:
    """Gap boshida bo'lmagan bosh harfli (yoki KATTA harfli) shakl odatda xususiy ism (Amin, Barak, AMR ...)."""
    tok = sentence[start:end]
    before = sentence[:start].strip(" «»\"“”'‘’([{…-–—")
    if not before or before[-1] in ".!?;:":  # gap boshi (yoki oldingi gap tugagan): bosh harf oddiy holat
        return False
    return tok[:1].isupper()


def find_target(word: str, sentence: str):
    """Gapda `word` ning (qo'shimchali) shakli uchrasa (start, end, shakl) qaytaradi, aks holda None.
    Qisqa (<=2 harf) so'zlar faqat aynan mos kelganda hisoblanadi. -moq fe'llari o'zak bo'yicha qidiriladi."""
    w = norm_apos(word).lower()
    stem = stem_of(w)
    best = None
    s = norm_apos(sentence)
    for m in TOKEN.finditer(s):
        t = m.group().lower()
        if t == w:
            return m.start(), m.end(), m.group()
        if len(stem) >= 3 and t.startswith(stem) and best is None:
            rest = t[len(stem):]
            if (stem != w and len(rest) <= 6) or _suffix_ok(stem, rest):
                best = (m.start(), m.end(), m.group())
    return best


_POS = {"n": "ot", "v": "fe'l", "jj": "sifat", "im": "olmosh"}


def norm_pos(p) -> str:
    p = norm_apos(clean_text(p)).lower()
    m = re.fullmatch(r"(n|v|jj|im)\d*", p)
    if m:
        return _POS[m.group(1)]
    p = p.replace("от", "ot").replace("равиш", "ravish")
    return {"taqlidiy so'z": "taqlid so'z", "taq.so'z": "taqlid so'z", "taklid s": "taqlid so'z",
            "undov": "undov so'z", "fe'l": "fe'l"}.get(p, p)
