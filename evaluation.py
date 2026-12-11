"""Evaluation module: Precision / Recall (+F1) for Boolean, TF-IDF and BM25 on the same queries.

NOTE: the relevance judgments below were made for the 25-paper sample collection.
If you replace data/papers.json, re-judge the queries (edit QUERIES) before trusting the numbers.
"""
from matplotlib.figure import Figure

MODELS = ("boolean", "tfidf", "bm25")
MODEL_LABELS = {"boolean": "Boolean", "tfidf": "TF-IDF + Cosine", "bm25": "BM25"}
MODEL_COLORS = {"boolean": "#8A94A6", "tfidf": "#F2A33A", "bm25": "#2F6FED"}

# text -> query string used by all three models
# The Boolean model gets the same words joined with AND (no hand-tuned expressions), so the comparison is fair.
QUERIES = [
    {"id": "Q1", "text": "bm25 length normalization", "relevant": {1, 9, 19}},
    {"id": "Q2", "text": "cosine similarity vector space model", "relevant": {2, 12, 24}},
    {"id": "Q3", "text": "inverted index phrase search", "relevant": {4, 15, 23}},
    {"id": "Q4", "text": "precision and recall evaluation", "relevant": {6, 17}},
    {"id": "Q5", "text": "query expansion to improve recall", "relevant": {7, 11}},
    {"id": "Q6", "text": "boolean retrieval operators", "relevant": {3, 20, 25}},
    {"id": "Q7", "text": "stemming and stop word preprocessing", "relevant": {5, 16}},
    {"id": "Q8", "text": "year filter in search interface", "relevant": {14, 22}},
    {"id": "Q9", "text": "neural ranking for academic search", "relevant": {10}},
    {"id": "Q10", "text": "metadata field search", "relevant": {8, 21}},
]


def precision_recall(retrieved, relevant):
    retrieved, relevant = set(retrieved), set(relevant)
    hits = len(retrieved & relevant)
    p = hits / len(retrieved) if retrieved else 0.0
    r = hits / len(relevant) if relevant else 0.0
    return p, r


def f1(p, r):
    return 2 * p * r / (p + r) if (p + r) else 0.0


def evaluate(engine, k=3, k1=1.5, b=0.75, queries=QUERIES):
    """Run every model on every query. Ranked models are cut at top-k; Boolean returns its full unranked set."""
    rows = []
    for q in queries:
        row = {"id": q["id"], "text": q["text"], "relevant": q["relevant"], "scores": {}}
        for m in MODELS:
            query = " AND ".join(q["text"].split()) if m == "boolean" else q["text"]
            top = 10 ** 6 if m == "boolean" else k
            try:
                res = engine.search(query, m, top_k=top, k1=k1, b=b)
            except ValueError:
                res = []
            p, r = precision_recall([paper["id"] for paper, _ in res], q["relevant"])
            row["scores"][m] = {"precision": p, "recall": r, "f1": f1(p, r)}
        rows.append(row)
    avg = {m: {key: sum(r["scores"][m][key] for r in rows) / len(rows) for key in ("precision", "recall", "f1")}
           for m in MODELS}
    return {"rows": rows, "average": avg, "k": k, "k1": k1, "b": b}


def make_figure(summary, dpi=100):
    """Two panels: average P/R/F1 per model, and per-query precision. Returns a matplotlib Figure."""
    fig = Figure(figsize=(10, 2.8), dpi=dpi, facecolor="white")
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.6]})
    metrics = ("precision", "recall", "f1")
    width = 0.26
    for i, m in enumerate(MODELS):
        xs = [j + (i - 1) * width for j in range(3)]
        vals = [summary["average"][m][k] for k in metrics]
        bars = ax1.bar(xs, vals, width, label=MODEL_LABELS[m], color=MODEL_COLORS[m])
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax1.set_xticks(range(3))
    ax1.set_xticklabels(["Precision", "Recall", "F1"])
    ax1.set_ylim(0, 1.3)
    ax1.set_title(f"Average over {len(summary['rows'])} queries (top-{summary['k']})", fontsize=10)
    ax1.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", columnspacing=1)
    ids = [r["id"] for r in summary["rows"]]
    for m in MODELS:
        style = {"boolean": ("o", "-", 1.8), "tfidf": ("s", "--", 2.6), "bm25": ("^", "-", 1.4)}[m]
        ax2.plot(ids, [r["scores"][m]["precision"] for r in summary["rows"]], marker=style[0], ls=style[1], lw=style[2],
                 ms=4, label=MODEL_LABELS[m], color=MODEL_COLORS[m])
    ax2.set_ylim(-0.05, 1.15)
    ax2.set_title("Precision per query", fontsize=10)
    ax2.legend(fontsize=7, frameon=False, ncol=3, loc="lower left")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig
