"""Positional inverted index (Chapters 1-2). One index per field plus a combined 'all' index."""
import math
from collections import defaultdict

FIELDS = ("title", "author", "abstract", "keywords")
FIELD_GAP = 50  # position gap between fields so phrases never match across two fields


class PositionalIndex:
    def __init__(self):
        self.postings = defaultdict(dict)      # term -> {doc_id: [positions]}
        self.doc_len = {}                      # doc_id -> number of indexed terms
        self.surface = defaultdict(set)        # stem -> surface forms (for truncation)
        self.vocab_surface = {}                # surface form -> stem
        self._norms = None

    # ---- building -------------------------------------------------------
    def add(self, doc_id, texts):
        """texts: list of strings (one per field). Positions continue across texts with a gap."""
        from preprocess import preprocess_with_surface
        pos, n = 0, 0
        for text in texts:
            for term, surf in preprocess_with_surface(text):
                self.postings[term].setdefault(doc_id, []).append(pos)
                self.surface[term].add(surf)
                self.vocab_surface[surf] = term
                pos += 1
                n += 1
            pos += FIELD_GAP
        self.doc_len[doc_id] = n
        self._norms = None

    # ---- statistics -----------------------------------------------------
    @property
    def N(self):
        return len(self.doc_len)

    @property
    def avgdl(self):
        return sum(self.doc_len.values()) / self.N if self.N else 0.0

    def df(self, term):
        return len(self.postings.get(term, ()))

    def tf(self, term, doc_id):
        return len(self.postings.get(term, {}).get(doc_id, ()))

    def idf(self, term):
        df = self.df(term)
        return math.log(self.N / df) if df else 0.0

    def docs(self, term):
        return set(self.postings.get(term, ()))

    def doc_norm(self, doc_id):
        """Euclidean length of the doc's tf-idf vector (for cosine similarity)."""
        if self._norms is None:
            sq = defaultdict(float)
            for term, plist in self.postings.items():
                idf = self.idf(term)
                for d, positions in plist.items():
                    w = (1 + math.log(len(positions))) * idf
                    sq[d] += w * w
            self._norms = {d: math.sqrt(v) for d, v in sq.items()}
        return self._norms.get(doc_id, 0.0)

    # ---- lookups used by Boolean retrieval ------------------------------
    def phrase_docs(self, terms):
        """Documents where `terms` occur at consecutive positions."""
        if not terms:
            return set()
        candidates = self.docs(terms[0])
        for t in terms[1:]:
            candidates &= self.docs(t)
        hits = set()
        for d in candidates:
            starts = set(self.postings[terms[0]][d])
            for i, t in enumerate(terms[1:], start=1):
                starts &= {p - i for p in self.postings[t][d]}
                if not starts:
                    break
            if starts:
                hits.add(d)
        return hits

    def prefix_docs(self, prefix):
        """Truncation: all docs containing any word that starts with `prefix`."""
        stems = {stem for surf, stem in self.vocab_surface.items() if surf.startswith(prefix)}
        out = set()
        for s in stems:
            out |= self.docs(s)
        return out
