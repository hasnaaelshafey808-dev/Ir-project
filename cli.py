"""Command-line demo of the search engine.  Usage:
    python cli.py "bm25 length normalization" --model bm25
    python cli.py "manage* AND NOT survey" --model boolean --from 2018
    python cli.py 'title:"inverted index"' --model boolean
"""
import argparse
from search_engine import SearchEngine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--model", default="bm25", choices=["boolean", "tfidf", "bm25"])
    ap.add_argument("--field", default="all", choices=["all", "title", "author", "abstract", "keywords"])
    ap.add_argument("--from", dest="year_from", type=int)
    ap.add_argument("--to", dest="year_to", type=int)
    ap.add_argument("--k1", type=float, default=1.5)
    ap.add_argument("--b", type=float, default=0.75)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--data", default="data/papers.json")
    a = ap.parse_args()
    engine = SearchEngine.from_json(a.data)
    results = engine.search(a.query, a.model, a.field, a.year_from, a.year_to, a.top, a.k1, a.b)
    print(f"Results for {a.query!r} [{a.model}]")
    for paper, score in results:
        s = "" if score is None else f"{score:.4f}  "
        print(f"  {s}[{paper['id']}] {paper['title']} - {paper['author']} ({paper['year']})")


if __name__ == "__main__":
    main()
