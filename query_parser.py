"""Boolean query parser / evaluator (Chapter 3 + 5).

Grammar (precedence NOT > AND > OR, adjacent terms mean AND):
    expr   := term_or ( OR term_or )*
    and    := not ( [AND] not )*
    not    := NOT not | atom
    atom   := '(' expr ')' | [field ':'] ( "phrase" | word* | word )
Terms that are stop words are ignored (evaluate to None).
"""
import re
from preprocess import preprocess, tokenize, STOP

TOKEN_RE = re.compile(r'\s*(\(|\)|\w+:"[^"]*"|"[^"]*"|[^\s()"]+)')
FIELDS = {"title", "author", "abstract", "keywords", "all"}


def lex(query):
    return TOKEN_RE.findall(query)


class BooleanParser:
    def __init__(self, indexes, all_docs):
        self.indexes = indexes          # {"all": PositionalIndex, "title": ..., ...}
        self.all_docs = set(all_docs)

    def evaluate(self, query, default_field="all"):
        self.toks = lex(query)
        self.i = 0
        self.default_field = default_field
        if not self.toks:
            return set()
        result = self._or()
        if self.i < len(self.toks):
            raise ValueError(f"Unexpected token: {self.toks[self.i]!r}")
        return result if result is not None else set()

    # --- helpers ---
    def _peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def _next(self):
        t = self._peek()
        self.i += 1
        return t

    @staticmethod
    def _combine(a, b, op):
        if a is None:
            return b
        if b is None:
            return a
        return a & b if op == "and" else a | b

    # --- grammar ---
    def _or(self):
        left = self._and()
        while (self._peek() or "").upper() == "OR":
            self._next()
            left = self._combine(left, self._and(), "or")
        return left

    def _and(self):
        left = self._not()
        while True:
            t = self._peek()
            if t is None or t == ")" or t.upper() == "OR":
                return left
            if t.upper() == "AND":
                self._next()
            left = self._combine(left, self._not(), "and")

    def _not(self):
        t = self._peek()
        if t is not None and t.upper() == "NOT":
            self._next()
            inner = self._not()
            return None if inner is None else self.all_docs - inner
        return self._atom()

    def _atom(self):
        t = self._next()
        if t is None:
            raise ValueError("Query ended unexpectedly")
        if t == "(":
            inner = self._or()
            if self._next() != ")":
                raise ValueError("Missing closing parenthesis")
            return inner
        if t == ")":
            raise ValueError("Unexpected ')'")
        field = self.default_field
        m = re.match(r'^(\w+):(.+)$', t)
        if m and m.group(1).lower() in FIELDS:
            field, t = m.group(1).lower(), m.group(2)
        idx = self.indexes[field]
        if t.startswith('"') and t.endswith('"') and len(t) >= 2:
            return idx.phrase_docs(preprocess(t[1:-1]))
        if t.endswith("*"):
            words = tokenize(t[:-1])
            return idx.prefix_docs(words[0]) if words else set()
        terms = preprocess(t)
        if not terms:
            return None  # stop word: ignored
        return idx.docs(terms[0])
