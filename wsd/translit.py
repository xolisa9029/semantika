"""O'zbek kirill yozuvini lotinga o'girish (1995 yil o'zbek lotin alifbosi, ʻ/ʼ belgilari bilan)."""
import re

_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ж": "j", "з": "z", "и": "i", "й": "y", "к": "k",
    "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f",
    "х": "x", "ч": "ch", "ш": "sh", "э": "e", "ю": "yu", "я": "ya", "ё": "yo", "ў": "oʻ", "қ": "q",
    "ғ": "gʻ", "ҳ": "h", "ъ": "ʼ", "ь": "", "ц": "ts",
}
_VOW = set("аеёиоуэюяўАЕЁИОУЭЮЯЎ")
UZ_SPECIAL = re.compile(r"[ўқғҳЎҚҒҲ]")
RU_ONLY = re.compile(r"[ыщЫЩ]")
CYR = re.compile(r"[Ѐ-ӿ]")
_LAT = re.compile(r"[A-Za-z]")


def to_latin(text):
    out = []
    n = len(text)
    for i, ch in enumerate(text):
        low = ch.lower()
        if low not in _MAP and low != "е":
            out.append(ch)
            continue
        prev = text[i - 1] if i else " "
        nxt = text[i + 1] if i + 1 < n else " "
        if low == "е":
            lat = "ye" if (not prev.isalpha() or prev in _VOW or prev in "ъЪ") else "e"
        elif low == "ц":
            lat = "ts" if (prev in _VOW) else "s"
        else:
            lat = _MAP[low]
        if ch != low and lat:                     # bosh harf
            lat = lat.upper() if (len(lat) > 1 and nxt.isupper()) else lat[0].upper() + lat[1:]
        out.append(lat)
    return "".join(out)


def is_uzbek_cyrillic(s):
    """Gapda o'zbekcha maxsus harflar (ў қ ғ ҳ) bor, ruscha-only (ы щ) harflar yo'q, lotin harflari kam."""
    return bool(UZ_SPECIAL.search(s)) and not RU_ONLY.search(s) and len(_LAT.findall(s)) < 0.1 * max(1, len(s))
