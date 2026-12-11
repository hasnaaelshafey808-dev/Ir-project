"""Facade tying everything together: load data, build indexes, run any retrieval model."""
import json
from indexer import PositionalIndex, FIELDS
from query_parser import BooleanParser
import models


class SearchEngine:
    def __init__(self, papers):
        self.papers = {p["id"]: p for p in papers}
        self.indexes = {f: PositionalIndex() for f in FIELDS}
        self.indexes["all"] = PositionalIndex()
        for p in papers:
            for f in FIELDS:
                self.indexes[f].add(p["id"], [self._field_text(p, f)])
            self.indexes["all"].add(p["id"], [self._field_text(p, f) for f in FIELDS])
        self.boolean = BooleanParser(self.indexes, self.papers.keys())

    @classmethod
    def from_json(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh))

    @staticmethod
    def _field_text(p, field):
        v = p.get(field, "")
        return ", ".join(v) if isinstance(v, list) else str(v)

    def _year_ok(self, doc_id, year_from, year_to):
        y = self.papers[doc_id]["year"]
        return (year_from is None or y >= year_from) and (year_to is None or y <= year_to)

    def search(self, query, model="bm25", field="all", year_from=None, year_to=None,
               top_k=10, k1=1.5, b=0.75):
        """Returns a list of (paper, score). Boolean results have score None (unranked)."""
        model = model.lower()
        allowed = {d for d in self.papers if self._year_ok(d, year_from, year_to)}
        idx = self.indexes[field]
        if model == "boolean":
            docs = self.boolean.evaluate(query, default_field=field) & allowed
            return [(self.papers[d], None) for d in sorted(docs, key=lambda d: (-self.papers[d]["year"], d))][:top_k]
        if model == "tfidf":
            ranked = models.tfidf_cosine(idx, query, candidates=allowed)
        elif model == "bm25":
            ranked = models.bm25(idx, query, k1=k1, b=b, candidates=allowed)
        else:
            raise ValueError("model must be 'boolean', 'tfidf' or 'bm25'")
        return [(self.papers[d], s) for d, s in ranked[:top_k]]
