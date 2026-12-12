"""Indonesian text normalization utilities for sentiment classification."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List

from sklearn.base import BaseEstimator, TransformerMixin

SLANG_MAP = {
    "gak": "tidak",
    "ga": "tidak",
    "gk": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "enggak": "tidak",
    "engga": "tidak",
    "kagak": "tidak",
    "tdk": "tidak",
    "g": "tidak",
    "bgt": "banget",
    "bgtt": "banget",
    "bangett": "banget",
    "pake": "pakai",
    "pke": "pakai",
    "cepet": "cepat",
    "cpt": "cepat",
    "gercep": "cepat tanggap",
    "nyampe": "sampai",
    "sampe": "sampai",
    "smpe": "sampai",
    "dtg": "datang",
    "dtng": "datang",
    "bbrp": "beberapa",
    "dgn": "dengan",
    "dg": "dengan",
    "yg": "yang",
    "utk": "untuk",
    "buat": "untuk",
    "krn": "karena",
    "karna": "karena",
    "jd": "jadi",
    "jdi": "jadi",
    "jg": "juga",
    "jga": "juga",
    "lg": "lagi",
    "lgi": "lagi",
    "blm": "belum",
    "blom": "belum",
    "sdh": "sudah",
    "udh": "sudah",
    "udah": "sudah",
    "abis": "habis",
    "bgtu": "begitu",
    "bener": "benar",
    "bner": "benar",
    "beneran": "benaran",
    "rekomen": "direkomendasikan",
    "recommended": "direkomendasikan",
    "recomended": "direkomendasikan",
    "makasih": "terima kasih",
    "mksh": "terima kasih",
    "tks": "terima kasih",
    "thx": "terima kasih",
    "tq": "terima kasih",
    "brg": "barang",
    "psn": "pesan",
    "psnan": "pesanan",
    "msh": "masih",
    "cm": "cuma",
    "cuman": "cuma",
    "tp": "tapi",
    "tpi": "tapi",
    "klo": "kalau",
    "kl": "kalau",
    "kalo": "kalau",
    "org": "orang",
    "sy": "saya",
    "aq": "aku",
    "ak": "aku",
    "km": "kamu",
    "ny": "nya",
    "hrs": "harus",
    "bkn": "bukan",
    "jgn": "jangan",
    "bs": "bisa",
    "bsa": "bisa",
    "bgtlah": "banget",
    "mantul": "mantap",
    "ok": "oke",
    "oky": "oke",
    "tlat": "telat",
    "jringan": "jaringan",
    "ngecek": "cek",
    "mengecek": "cek",
    "ngeluh": "keluh",
    "mengeluh": "keluh",
    "bersihin": "bersihkan",
    "nyikat": "sikat",
    "ngepel": "pel",
    "bawain": "bawa",
    "fotoin": "foto",
    "diinfoin": "diinfo",
    "beliin": "beli",
    "nyariin": "cari",
    "anterin": "antar",
    "ditaruh": "taruh",
    "dikasih": "kasih",
    "pisan": "sekali",
    "baguss": "bagus",
    "lamaa": "lama",
    "kecewaa": "kecewa",
    "on time": "tepat waktu",
    "ontime": "tepat waktu",
    "fast respon": "respon cepat",
    "fast response": "respon cepat",
    "fastrespons": "respon cepat",
}

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_ELONGATED_RE = re.compile(r"(.)\1{2,}")
_NON_WORD_RE = re.compile(r"[^0-9a-zA-Z\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


_NEGATION_WORDS = {"tidak", "kurang", "belum", "bukan", "jangan", "tanpa"}


def _apply_negation_joining(tokens: List[str]) -> List[str]:
    """Join negation/contrast markers with the following token to preserve polarity."""
    joined: List[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok in _NEGATION_WORDS and i + 1 < n:
            nxt = tokens[i + 1]
            if nxt in {"pernah", "ada", "bisa", "mau"} and i + 2 < n:
                joined.append(f"{tok}_{nxt}_{tokens[i + 2]}")
                i += 3
                continue
            joined.append(f"{tok}_{nxt}")
            i += 2
            continue
        joined.append(tok)
        i += 1
    return joined


def normalize_text(text: object) -> str:
    """Normalize a single Indonesian customer review while keeping negation signals."""
    if not isinstance(text, str):
        return ""
    cleaned = unicodedata.normalize("NFKC", text).lower().strip()
    if not cleaned:
        return ""

    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _ELONGATED_RE.sub(r"\1", cleaned)
    cleaned = _NON_WORD_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()

    for phrase in ("on time", "fast respon", "fast response"):
        if phrase in cleaned:
            cleaned = cleaned.replace(phrase, SLANG_MAP[phrase])

    tokens = [SLANG_MAP.get(tok, tok) for tok in cleaned.split()]
    tokens = _apply_negation_joining(tokens)
    return " ".join(tokens)


class IndonesianTextNormalizer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer applying Indonesian text normalization."""

    def fit(self, X: Iterable[str], y=None):
        return self

    def transform(self, X: Iterable[str]) -> List[str]:
        return [normalize_text(item) for item in X]
