# Academic Paper Search System (IR course project)

Desktop search engine for academic abstracts with three retrieval models (Boolean, TF-IDF + cosine, BM25),
a Tkinter GUI, evaluation (Precision / Recall / F1 with charts), search history and BibTeX export.

## Status

| Part | Status |
|------|--------|
| Preprocessing (lowercase, tokenize, stop words, Porter stemming) | Done |
| Positional inverted index, per field + combined | Done |
| Boolean retrieval (AND / OR / NOT, parentheses, implicit AND) | Done |
| Phrase search, truncation (`manage*`) | Done |
| Field search (`author:haddad`, `title:"inverted index"`) + year filter | Done |
| TF-IDF + cosine similarity | Done |
| BM25 with tunable k1 and b | Done |
| Evaluation module (Precision / Recall / F1, charts, 10 judged queries) | Done |
| Search history (date, query, model, field, years) + BibTeX export | Done |
| Tkinter GUI (Search / Evaluation / History tabs) | Done |
| PyInstaller build script (`build_exe.bat`) | Done - must be run on Windows |
| Replace the sample dataset with the team's real papers | TODO |
| Re-judge the evaluation queries for the real dataset (`evaluation.py`, `QUERIES`) | TODO |

`data/papers.json` holds 25 SAMPLE papers. Replace it with real data using the same fields:
id, title, author, year, keywords (list), abstract. The relevance judgments in `evaluation.py`
belong to the sample papers, so update them when the data changes.

## Run

    pip install -r requirements.txt
    python main.py                      # GUI
    python -m unittest discover -s tests -v
    python cli.py "bm25 length normalization" --model bm25

## Build the .exe (Windows)

    build_exe.bat        # creates dist\PaperSearch.exe

History is stored per user in `~/.paper_search/history.json`.

## Notes

- Stop words are removed before positions are assigned, so the phrase "information of retrieval"
  matches "information retrieval". This is a documented design choice.
- Stop words inside Boolean queries are ignored (not treated as "match nothing").
- Positions have a gap between fields so a phrase can never match across title and abstract.
- The stop-word list is bundled in `data/stopwords_en.txt`, so results are identical in the .exe.
