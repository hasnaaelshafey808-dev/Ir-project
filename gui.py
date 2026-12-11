"""Tkinter GUI: Search / Evaluation / History tabs with a clean, modern look."""
import os
import sys
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import evaluation
from history_export import SearchHistory, to_bibtex
from search_engine import SearchEngine

# ---- design tokens -----------------------------------------------------------
BG, CARD, HEADER = "#F3F5F9", "#FFFFFF", "#1B2A49"
ACCENT, ACCENT_DK = "#2F6FED", "#2559C4"
TEXT, MUTED, LINE, ERROR = "#1B2333", "#6B7686", "#DDE2EA", "#C0392B"
ROW_ALT, SELECT = "#F7F9FC", "#DCE8FF"
FONT = "Segoe UI" if sys.platform.startswith("win") else "Helvetica"
MODELS = [("bm25", "BM25"), ("tfidf", "TF-IDF + Cosine"), ("boolean", "Boolean")]
MODEL_NAME = dict(MODELS)
FIELDS = [("all", "All fields"), ("title", "Title"), ("author", "Author"),
          ("abstract", "Abstract"), ("keywords", "Keywords")]
FIELD_NAME = dict(FIELDS)


def resource_path(rel):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, rel)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Academic Paper Search System")
        self.geometry("1240x800")
        self.minsize(1050, 680)
        self.configure(bg=BG)
        self.engine = SearchEngine.from_json(resource_path("data/papers.json"))
        self.history = SearchHistory()
        self.current = []          # papers currently shown (row id -> paper)
        self.rows = {}
        self.fig_canvas = None
        self.summary = None
        self._style()
        self._header()
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=16, pady=(12, 0))
        self.search_tab, self.eval_tab, self.hist_tab = (ttk.Frame(self.tabs, style="Page.TFrame") for _ in range(3))
        self.tabs.add(self.search_tab, text="  Search  ")
        self.tabs.add(self.eval_tab, text="  Evaluation  ")
        self.tabs.add(self.hist_tab, text="  History  ")
        self._build_search()
        self._build_eval()
        self._build_history()
        self.status = tk.StringVar(value=f"Ready · {len(self.engine.papers)} papers indexed")
        bar = tk.Frame(self, bg=CARD, highlightthickness=1, highlightbackground=LINE)
        bar.pack(fill="x", side="bottom")
        self.status_lbl = tk.Label(bar, textvariable=self.status, bg=CARD, fg=MUTED, anchor="w",
                                   font=(FONT, 9), padx=16, pady=6)
        self.status_lbl.pack(fill="x")
        self.tabs.pack_forget()   # re-pack after the status bar so the bar is never pushed off-screen
        self.tabs.pack(fill="both", expand=True, padx=16, pady=(12, 0))
        self.bind("<Control-l>", lambda e: (self.q_entry.focus_set(), self.q_entry.select_range(0, "end")))
        self.q_entry.focus_set()

    # ---- styling ----------------------------------------------------------------
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=TEXT, font=(FONT, 10))
        s.configure("Page.TFrame", background=BG)
        s.configure("Card.TFrame", background=CARD)
        s.configure("Card.TLabel", background=CARD, foreground=TEXT)
        s.configure("Section.TLabel", background=CARD, foreground=MUTED, font=(FONT, 8, "bold"))
        s.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=(FONT, 9))
        s.configure("Card.TRadiobutton", background=CARD, font=(FONT, 10), padding=(0, 3))
        s.map("Card.TRadiobutton", background=[("active", CARD)])
        s.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
        s.configure("TNotebook.Tab", background=BG, foreground=MUTED, padding=(14, 8), font=(FONT, 10, "bold"), borderwidth=0)
        s.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", ACCENT)])
        s.configure("Accent.TButton", background=ACCENT, foreground="white", font=(FONT, 10, "bold"),
                    padding=(18, 8), borderwidth=0)
        s.map("Accent.TButton", background=[("active", ACCENT_DK), ("pressed", ACCENT_DK)])
        s.configure("Ghost.TButton", background=CARD, foreground=ACCENT, font=(FONT, 10), padding=(12, 7),
                    bordercolor=LINE, lightcolor=CARD, darkcolor=CARD)
        s.map("Ghost.TButton", background=[("active", SELECT)])
        s.configure("Treeview", background=CARD, fieldbackground=CARD, foreground=TEXT, rowheight=28,
                    borderwidth=0, font=(FONT, 10))
        s.configure("Treeview.Heading", background=BG, foreground=MUTED, font=(FONT, 9, "bold"),
                    padding=(8, 7), relief="flat")
        s.map("Treeview", background=[("selected", SELECT)], foreground=[("selected", TEXT)])
        s.configure("TCombobox", padding=5, fieldbackground=CARD, background=CARD, arrowcolor=MUTED)
        s.map("TCombobox", fieldbackground=[("readonly", CARD)], background=[("readonly", CARD)])
        s.configure("TSpinbox", padding=5, fieldbackground=CARD)
        s.configure("TEntry", padding=6, fieldbackground=CARD)
        s.configure("Horizontal.TScale", background=CARD, troughcolor=LINE)

    def _header(self):
        h = tk.Frame(self, bg=HEADER)
        h.pack(fill="x")
        tk.Label(h, text="Academic Paper Search", bg=HEADER, fg="white", font=(FONT, 17, "bold"),
                 padx=24, pady=14).pack(side="left")
        tk.Label(h, text="Boolean · TF-IDF · BM25", bg=HEADER, fg="#9FB3D9", font=(FONT, 10)).pack(side="left", pady=(6, 0))

    @staticmethod
    def _card(parent, **kw):
        f = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=LINE, **kw)
        return f

    def _set_status(self, msg, error=False):
        self.status.set(msg)
        self.status_lbl.configure(fg=ERROR if error else MUTED)

    # ---- search tab -------------------------------------------------------------
    def _build_search(self):
        t = self.search_tab
        t.columnconfigure(1, weight=1)
        t.rowconfigure(0, weight=1)
        side = self._card(t, width=270)
        side.grid(row=0, column=0, sticky="ns", padx=(0, 14), pady=14)
        side.grid_propagate(False)
        pad = {"padx": 18, "sticky": "w"}
        r = 0

        def section(text):
            nonlocal r
            ttk.Label(side, text=text.upper(), style="Section.TLabel").grid(row=r, column=0, columnspan=2, pady=(18, 6), **pad)
            r += 1

        self.model = tk.StringVar(value="bm25")
        section("Retrieval model")
        for val, label in MODELS:
            ttk.Radiobutton(side, text=label, value=val, variable=self.model, style="Card.TRadiobutton",
                            command=self._on_model).grid(row=r, column=0, columnspan=2, **pad)
            r += 1
        section("Search in")
        self.field = tk.StringVar(value="All fields")
        ttk.Combobox(side, textvariable=self.field, values=[n for _, n in FIELDS], state="readonly",
                     width=24).grid(row=r, column=0, columnspan=2, **pad)
        r += 1
        section("Publication year")
        yr = ttk.Frame(side, style="Card.TFrame")
        yr.grid(row=r, column=0, columnspan=2, **pad)
        self.y_from, self.y_to = tk.StringVar(), tk.StringVar()
        ttk.Entry(yr, textvariable=self.y_from, width=7, justify="center").pack(side="left")
        ttk.Label(yr, text="  to  ", style="Muted.TLabel").pack(side="left")
        ttk.Entry(yr, textvariable=self.y_to, width=7, justify="center").pack(side="left")
        r += 1
        section("BM25 parameters")
        self.k1 = tk.DoubleVar(value=1.5)
        self.b = tk.DoubleVar(value=0.75)
        self.k1_val, self.b_val = tk.StringVar(value="1.50"), tk.StringVar(value="0.75")
        self.bm_widgets = []
        for name, var, lab, hi in (("k1  (saturation)", self.k1, self.k1_val, 3.0), ("b  (length norm.)", self.b, self.b_val, 1.0)):
            ttk.Label(side, text=name, style="Card.TLabel").grid(row=r, column=0, pady=(2, 0), **pad)
            ttk.Label(side, textvariable=lab, style="Muted.TLabel").grid(row=r, column=1, padx=18, sticky="e")
            r += 1
            sc = ttk.Scale(side, from_=0, to=hi, variable=var, length=220,
                           command=lambda v, var=var, lab=lab: lab.set(f"{float(v):.2f}"))
            sc.grid(row=r, column=0, columnspan=2, pady=(0, 6), **pad)
            self.bm_widgets.append(sc)
            r += 1
        section("Show top")
        self.top_k = tk.StringVar(value="10")
        ttk.Combobox(side, textvariable=self.top_k, values=["5", "10", "20", "50"], state="readonly",
                     width=8).grid(row=r, column=0, **pad)

        main = ttk.Frame(t, style="Page.TFrame")
        main.grid(row=0, column=1, sticky="nsew", pady=14)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(2, weight=3)
        main.rowconfigure(3, weight=2)
        bar = self._card(main)
        bar.grid(row=0, column=0, sticky="ew")
        bar.columnconfigure(0, weight=1)
        self.q = tk.StringVar()
        self.q_entry = ttk.Entry(bar, textvariable=self.q, font=(FONT, 12))
        self.q_entry.grid(row=0, column=0, sticky="ew", padx=(14, 8), pady=12)
        self.q_entry.bind("<Return>", lambda e: self.run_search())
        ttk.Button(bar, text="Search", style="Accent.TButton", command=self.run_search).grid(row=0, column=1, padx=(0, 14))
        ttk.Label(main, text='Try:  manage* AND NOT survey   ·   "inverted index"   ·   author:haddad   ·   title:tuning',
                  foreground=MUTED, font=(FONT, 9)).grid(row=1, column=0, sticky="w", pady=(6, 8))

        box = self._card(main)
        box.grid(row=2, column=0, sticky="nsew")
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)
        cols = ("rank", "score", "title", "author", "year")
        self.tree = ttk.Treeview(box, columns=cols, show="headings", selectmode="extended")
        for c, text, w, anc in (("rank", "#", 44, "center"), ("score", "Score", 80, "center"),
                                ("title", "Title", 520, "w"), ("author", "Author", 150, "w"), ("year", "Year", 60, "center")):
            self.tree.heading(c, text=text, anchor="w" if anc == "w" else "center")
            self.tree.column(c, width=w, anchor=anc, stretch=(c == "title"))
        sb = ttk.Scrollbar(box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        self.tree.tag_configure("alt", background=ROW_ALT)
        self.tree.bind("<<TreeviewSelect>>", self._show_detail)

        det = self._card(main)
        det.grid(row=3, column=0, sticky="nsew", pady=(12, 0))
        det.columnconfigure(0, weight=1)
        det.rowconfigure(1, weight=1)
        top = tk.Frame(det, bg=CARD)
        top.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 0))
        tk.Label(top, text="PAPER DETAILS", bg=CARD, fg=MUTED, font=(FONT, 8, "bold")).pack(side="left")
        ttk.Button(top, text="Export BibTeX…", style="Accent.TButton", command=self.export_bibtex).pack(side="right")
        ttk.Button(top, text="Copy BibTeX", style="Ghost.TButton", command=self.copy_bibtex).pack(side="right", padx=8)
        self.detail = tk.Text(det, wrap="word", bg=CARD, fg=TEXT, relief="flat", font=(FONT, 10), height=6,
                              padx=14, pady=8, state="disabled", cursor="arrow")
        self.detail.grid(row=1, column=0, sticky="nsew")
        self.detail.tag_configure("h", font=(FONT, 12, "bold"), spacing3=4)
        self.detail.tag_configure("m", foreground=MUTED, spacing3=6)
        self._write_detail([("Select one or more results to see details and export them as BibTeX.", "m")])
        self._on_model()

    def _on_model(self):
        state = "normal" if self.model.get() == "bm25" else "disabled"
        for w in self.bm_widgets:
            w.configure(state=state)

    def _write_detail(self, parts):
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        for text, tag in parts:
            self.detail.insert("end", text, tag)
        self.detail.configure(state="disabled")

    def _field_key(self):
        return next(k for k, n in FIELDS if n == self.field.get())

    def _year(self, var, label):
        v = var.get().strip()
        if not v:
            return None
        if not v.isdigit():
            raise ValueError(f"'{label}' year must be a number")
        return int(v)

    def run_search(self, record=True):
        query = self.q.get().strip()
        if not query:
            self._set_status("Type a query first.", error=True)
            return
        try:
            yf, yt = self._year(self.y_from, "From"), self._year(self.y_to, "To")
            t0 = time.perf_counter()
            res = self.engine.search(query, self.model.get(), self._field_key(), yf, yt,
                                     int(self.top_k.get()), self.k1.get(), self.b.get())
        except ValueError as e:
            self._set_status(f"Query error: {e}", error=True)
            return
        ms = (time.perf_counter() - t0) * 1000
        self.tree.delete(*self.tree.get_children())
        self.rows = {}
        for i, (p, score) in enumerate(res, 1):
            iid = self.tree.insert("", "end", values=(i, "—" if score is None else f"{score:.3f}", p["title"], p["author"], p["year"]),
                                   tags=("alt",) if i % 2 == 0 else ())
            self.rows[iid] = p
        if res:
            self._write_detail([("Select one or more results to see details and export them as BibTeX.", "m")])
            self._set_status(f"{MODEL_NAME[self.model.get()]} · {ms:.1f} ms")
        else:
            self._write_detail([("No papers match this search. Try fewer terms, a wider year range, or truncation (e.g. manage*).", "m")])
            self._set_status(f"No matches · {MODEL_NAME[self.model.get()]}")
        if record:
            self.history.add(query, self.model.get(), self._field_key(), yf, yt)
            self._refresh_history()

    def _selected(self):
        return [self.rows[i] for i in self.tree.selection() if i in self.rows]

    def _show_detail(self, _=None):
        sel = self._selected()
        if len(sel) == 1:
            p = sel[0]
            self._write_detail([(p["title"] + "\n", "h"),
                                (f"{p['author']}  ·  {p['year']}  ·  {', '.join(p['keywords'])}\n", "m"),
                                (p["abstract"], "")])
        elif len(sel) > 1:
            self._write_detail([(f"{len(sel)} papers selected for export.", "m")])

    def _bib_or_warn(self):
        sel = self._selected()
        if not sel:
            messagebox.showinfo("Export BibTeX", "Select at least one result first.")
            return None
        return to_bibtex(sel)

    def export_bibtex(self):
        bib = self._bib_or_warn()
        if bib is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".bib", initialfile="references.bib",
                                            filetypes=[("BibTeX", "*.bib"), ("Text", "*.txt")])
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(bib)
            self._set_status(f"Exported to {os.path.basename(path)}")

    def copy_bibtex(self):
        bib = self._bib_or_warn()
        if bib is not None:
            self.clipboard_clear()
            self.clipboard_append(bib)
            self._set_status("BibTeX copied to clipboard")

    # ---- evaluation tab ---------------------------------------------------------
    def _build_eval(self):
        t = self.eval_tab
        t.columnconfigure(0, weight=1)
        t.rowconfigure(2, weight=1)
        bar = self._card(t)
        bar.grid(row=0, column=0, sticky="ew", pady=(14, 12))
        tk.Label(bar, text="Cut-off for ranked models (top-k)", bg=CARD, fg=TEXT, font=(FONT, 10)).pack(side="left", padx=(16, 8), pady=12)
        self.eval_k = tk.StringVar(value="3")
        ttk.Combobox(bar, textvariable=self.eval_k, values=["3", "5", "10"], state="readonly", width=5).pack(side="left")
        tk.Label(bar, text="Uses the BM25 k1 / b values from the Search tab", bg=CARD, fg=MUTED, font=(FONT, 9)).pack(side="left", padx=16)
        ttk.Button(bar, text="Save chart…", style="Ghost.TButton", command=self.save_chart).pack(side="right", padx=(0, 14))
        ttk.Button(bar, text="Run evaluation", style="Accent.TButton", command=self.run_eval).pack(side="right", padx=8)

        box = self._card(t)
        box.grid(row=1, column=0, sticky="nsew")
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)
        cols = ("q", "bp", "br", "tp", "tr", "mp", "mr")
        self.etree = ttk.Treeview(box, columns=cols, show="headings", selectmode="browse", height=11)
        heads = {"q": "Query", "bp": "Boolean P", "br": "Boolean R", "tp": "TF-IDF P", "tr": "TF-IDF R", "mp": "BM25 P", "mr": "BM25 R"}
        for c in cols:
            self.etree.heading(c, text=heads[c], anchor="w" if c == "q" else "center")
            self.etree.column(c, width=360 if c == "q" else 90, anchor="w" if c == "q" else "center", stretch=(c == "q"))
        self.etree.tag_configure("avg", background=SELECT, font=(FONT, 10, "bold"))
        self.etree.tag_configure("alt", background=ROW_ALT)
        self.etree.grid(row=0, column=0, sticky="nsew")
        esb = ttk.Scrollbar(box, orient="vertical", command=self.etree.yview)
        self.etree.configure(yscrollcommand=esb.set)
        esb.grid(row=0, column=1, sticky="ns")
        self.chart_box = self._card(t)
        self.chart_box.grid(row=2, column=0, sticky="nsew", pady=(12, 14))
        self.chart_box.configure(height=240)
        self.chart_box.pack_propagate(False)
        tk.Label(self.chart_box, text="Press “Run evaluation” to compare the three models on the test queries.",
                 bg=CARD, fg=MUTED, font=(FONT, 10)).pack(expand=True)

    def run_eval(self):
        self.summary = evaluation.evaluate(self.engine, int(self.eval_k.get()), self.k1.get(), self.b.get())
        self.etree.delete(*self.etree.get_children())
        for i, r in enumerate(self.summary["rows"]):
            s = r["scores"]
            self.etree.insert("", "end", tags=("alt",) if i % 2 else (), values=(
                f"{r['id']}  {r['text']}", *(f"{s[m][k]:.2f}" for m in evaluation.MODELS for k in ("precision", "recall"))))
        a = self.summary["average"]
        self.etree.insert("", "end", tags=("avg",), values=(
            "Average", *(f"{a[m][k]:.2f}" for m in evaluation.MODELS for k in ("precision", "recall"))))
        for w in self.chart_box.winfo_children():
            w.destroy()
        self.fig = evaluation.make_figure(self.summary)
        self.fig_canvas = FigureCanvasTkAgg(self.fig, master=self.chart_box)
        self.fig_canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)
        self.fig_canvas.draw()
        self._set_status(f"Evaluation finished · top-{self.eval_k.get()} · k1={self.k1.get():.2f}, b={self.b.get():.2f}")

    def save_chart(self):
        if not self.summary:
            messagebox.showinfo("Save chart", "Run the evaluation first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", initialfile="evaluation.png",
                                            filetypes=[("PNG image", "*.png"), ("PDF", "*.pdf")])
        if path:
            self.fig.savefig(path, dpi=200, bbox_inches="tight")
            self._set_status(f"Chart saved to {os.path.basename(path)}")

    # ---- history tab ------------------------------------------------------------
    def _build_history(self):
        t = self.hist_tab
        t.columnconfigure(0, weight=1)
        t.rowconfigure(1, weight=1)
        bar = self._card(t)
        bar.grid(row=0, column=0, sticky="ew", pady=(14, 12))
        tk.Label(bar, text="Double-click a row to run that search again.", bg=CARD, fg=MUTED, font=(FONT, 9)).pack(side="left", padx=16, pady=12)
        ttk.Button(bar, text="Clear all", style="Ghost.TButton", command=self.clear_history).pack(side="right", padx=(0, 14))
        ttk.Button(bar, text="Delete selected", style="Ghost.TButton", command=self.delete_history).pack(side="right", padx=8)
        box = self._card(t)
        box.grid(row=1, column=0, sticky="nsew", pady=(0, 14))
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)
        cols = ("date", "query", "model", "field", "years")
        self.htree = ttk.Treeview(box, columns=cols, show="headings", selectmode="extended")
        for c, text, w in (("date", "Date", 140), ("query", "Query", 420), ("model", "Model", 130), ("field", "Field", 110), ("years", "Years", 110)):
            self.htree.heading(c, text=text, anchor="w")
            self.htree.column(c, width=w, anchor="w", stretch=(c == "query"))
        self.htree.tag_configure("alt", background=ROW_ALT)
        self.htree.grid(row=0, column=0, sticky="nsew")
        hsb = ttk.Scrollbar(box, orient="vertical", command=self.htree.yview)
        self.htree.configure(yscrollcommand=hsb.set)
        hsb.grid(row=0, column=1, sticky="ns")
        self.htree.bind("<Double-1>", self._rerun)
        self._refresh_history()

    def _refresh_history(self):
        self.htree.delete(*self.htree.get_children())
        for i, h in enumerate(self.history.items):
            yf, yt = h.get("year_from"), h.get("year_to")
            years = "Any" if yf is None and yt is None else f"{yf or '…'} – {yt or '…'}"
            self.htree.insert("", "end", iid=str(i), tags=("alt",) if i % 2 else (), values=(
                h["date"], h["query"], MODEL_NAME.get(h["model"], h["model"]), FIELD_NAME.get(h["field"], h["field"]), years))

    def _rerun(self, _=None):
        sel = self.htree.selection()
        if not sel:
            return
        h = self.history.items[int(sel[0])]
        self.q.set(h["query"])
        self.model.set(h["model"])
        self.field.set(FIELD_NAME.get(h["field"], "All fields"))
        self.y_from.set("" if h.get("year_from") is None else str(h["year_from"]))
        self.y_to.set("" if h.get("year_to") is None else str(h["year_to"]))
        self._on_model()
        self.tabs.select(self.search_tab)
        self.run_search(record=False)

    def delete_history(self):
        for i in sorted((int(x) for x in self.htree.selection()), reverse=True):
            self.history.remove(i)
        self._refresh_history()

    def clear_history(self):
        if self.history.items and messagebox.askyesno("Clear history", "Delete all saved searches?"):
            self.history.clear()
            self._refresh_history()


def run():
    App().mainloop()
