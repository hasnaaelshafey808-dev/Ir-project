"""Text preprocessing: lowercase -> tokenize -> stop-word removal -> stemming (Chapter 2)."""
import re
from nltk.stem import PorterStemmer

import os
import sys


def _load_stopwords():
    """Bundled list first (identical results in the .exe and on any machine), then NLTK, then a tiny fallback."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, "data", "stopwords_en.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return {w.strip() for w in fh if w.strip()}
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except Exception:
        return set("""a an and are as at be but by for from has have he in is it its of on or
        that the their there these they this to was were which will with we our can not no""".split())


STOP = _load_stopwords()

_stemmer = PorterStemmer()
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Lowercase and split into alphanumeric tokens (surface forms, stop words kept)."""
    return _TOKEN.findall(text.lower())


def stem(token):
    return _stemmer.stem(token)


def preprocess(text):
    """Full pipeline. Returns the list of index terms (stemmed, stop words removed)."""
    return [stem(t) for t in tokenize(text) if t not in STOP]


def preprocess_with_surface(text):
    """Same as preprocess but returns (stem, surface_form) pairs; used for truncation."""
    return [(stem(t), t) for t in tokenize(text) if t not in STOP]
