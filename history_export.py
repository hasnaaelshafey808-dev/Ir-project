"""Search history (query, date, model, field, year range) and BibTeX export."""
import json
import os
import re
from datetime import datetime


def default_history_path():
    folder = os.path.join(os.path.expanduser("~"), ".paper_search")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "history.json")


class SearchHistory:
    def __init__(self, path=None, limit=200):
        self.path = path or default_history_path()
        self.limit = limit
        self.items = []
        self._load()

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as fh:
                self.items = json.load(fh)
        except (OSError, ValueError):
            self.items = []

    def _save(self):
        try:
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(self.items, fh, indent=1)
        except OSError:
            pass

    def add(self, query, model, field="all", year_from=None, year_to=None):
        self.items.insert(0, {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "query": query, "model": model, "field": field,
            "year_from": year_from, "year_to": year_to,
        })
        del self.items[self.limit:]
        self._save()

    def remove(self, index):
        if 0 <= index < len(self.items):
            del self.items[index]
            self._save()

    def clear(self):
        self.items = []
        self._save()


def _escape(text):
    for ch in "&%$#_{}":
        text = text.replace(ch, "\\" + ch)
    return text


def bibtex_key(paper):
    surname = re.sub(r"[^a-z]", "", paper["author"].split(",")[0].split()[-1].lower())
    first = next((w for w in re.findall(r"[a-z]+", paper["title"].lower()) if len(w) > 3), "paper")
    return f"{surname}{paper['year']}{first}"


def to_bibtex(papers):
    """Format papers as @article entries. (Collection has no venue, so @misc would also be valid.)"""
    out, used = [], set()
    for p in papers:
        key = bibtex_key(p)
        while key in used:
            key += "x"
        used.add(key)
        kws = ", ".join(p["keywords"]) if isinstance(p["keywords"], list) else p["keywords"]
        out.append(
            f"@article{{{key},\n"
            f"  author   = {{{_escape(p['author'])}}},\n"
            f"  title    = {{{_escape(p['title'])}}},\n"
            f"  year     = {{{p['year']}}},\n"
            f"  keywords = {{{_escape(kws)}}},\n"
            f"  abstract = {{{_escape(p['abstract'])}}}\n}}"
        )
    return "\n\n".join(out) + "\n"
