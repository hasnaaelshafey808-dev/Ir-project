"""Ranked retrieval models (Chapter 4 + BM25 lecture)."""
import math
from preprocess import preprocess


def tfidf_cosine(index, query, candidates=None):
    """TF-IDF with cosine similarity. w = (1 + log tf) * idf for both query and documents."""
    q_terms = preprocess(query)
    q_tf = {}
    for t in q_terms:
        q_tf[t] = q_tf.get(t, 0) + 1
    q_w = {t: (1 + math.log(c)) * index.idf(t) for t, c in q_tf.items() if index.df(t)}
    q_norm = math.sqrt(sum(w * w for w in q_w.values()))
    if not q_norm:
        return []
    scores = {}
    for t, wq in q_w.items():
        idf = index.idf(t)
        for d, positions in index.postings[t].items():
            if candidates is not None and d not in candidates:
                continue
            wd = (1 + math.log(len(positions))) * idf
            scores[d] = scores.get(d, 0.0) + wq * wd
    ranked = []
    for d, dot in scores.items():
        dn = index.doc_norm(d)
        if dn:
            ranked.append((d, dot / (dn * q_norm)))
    return sorted(ranked, key=lambda x: (-x[1], x[0]))


def bm25(index, query, k1=1.5, b=0.75, candidates=None):
    """Okapi BM25.  score = sum idf * tf*(k1+1) / (tf + k1*(1 - b + b*|d|/avgdl)).
    k1 controls term-frequency saturation, b controls document-length normalisation."""
    avgdl = index.avgdl
    N = index.N
    scores = {}
    for t in set(preprocess(query)):
        df = index.df(t)
        if not df:
            continue
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
        for d, positions in index.postings[t].items():
            if candidates is not None and d not in candidates:
                continue
            tf = len(positions)
            denom = tf + k1 * (1 - b + b * index.doc_len[d] / avgdl)
            scores[d] = scores.get(d, 0.0) + idf * tf * (k1 + 1) / denom
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))
