"""Arabic text normalisation, one switch per rule so each can be priced.

Every rule here is something an Arabic search pipeline might do. The point of
the harness is to find out which of them earn their place.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")
TATWEEL = "\u0640"
ALEF_FORMS = {"\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627", "\u0671": "\u0627"}
YA_FORMS = {"\u0649": "\u064A", "\u0626": "\u064A", "\u0624": "\u0648"}
TA_MARBUTA = "\u0629"
HA = "\u0647"
ARABIC_DIGITS = {str(d): str(d) for d in range(10)}
for _ascii, _arabic in zip("0123456789", "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"):
    ARABIC_DIGITS[_arabic] = _ascii

STOPWORDS = frozenset(
    """من في على إلى عن أن إن كان كانت هذا هذه ذلك تلك هو هي هم مع ما لا لم لن قد كل بعض غير بين
    أو ثم حتى إذا كما عند لدى بعد قبل أي وهو وهي التي الذي الذين اللذين كانوا يكون تكون""".split()
)

PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ك", "ل")
SUFFIXES = ("تها", "هما", "كما", "ات", "ون", "ين", "ان", "ها", "هم", "هن", "نا", "ه", "ي", "ة")


@dataclass(frozen=True)
class Normalizer:
    """Which rules are on. The defaults are the full orthographic pass."""

    diacritics: bool = True
    tatweel: bool = True
    alef: bool = True
    ya: bool = True
    ta_marbuta: bool = False
    digits: bool = True
    punctuation: bool = True
    stopwords: bool = False
    stem: bool = False

    def text(self, value: str) -> str:
        value = unicodedata.normalize("NFKC", value)
        if self.diacritics:
            value = DIACRITICS.sub("", value)
        if self.tatweel:
            value = value.replace(TATWEEL, "")
        if self.alef:
            value = "".join(ALEF_FORMS.get(ch, ch) for ch in value)
        if self.ya:
            value = "".join(YA_FORMS.get(ch, ch) for ch in value)
        if self.ta_marbuta:
            value = value.replace(TA_MARBUTA, HA)
        if self.digits:
            value = "".join(ARABIC_DIGITS.get(ch, ch) for ch in value)
        if self.punctuation:
            value = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in value)
        return " ".join(value.split())

    def tokens(self, value: str) -> list[str]:
        tokens = self.text(value).split()
        if self.stopwords:
            tokens = [token for token in tokens if token not in STOPWORDS]
        if self.stem:
            tokens = [light_stem(token) for token in tokens]
        return tokens


def light_stem(token: str) -> str:
    """Strip one common prefix and one common suffix, never below three letters."""
    for prefix in PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            token = token[len(prefix):]
            break
    for suffix in SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    return token
