"""
Try out write_pgf_plot and write_pgf_inset_plot: builds the csv files and tex snippets, compiles them in small
documents (an A4 page, a two column paper and a beamer slide) and opens the resulting pdfs.

    python pgf_test.py                          # scan (log-log), detail (linear), inset and collapse plot of synthetic data
    python pgf_test.py --kind inset --scan-summary a/summary.csv --detail-summary b/summary.csv
                                                # experiment summaries, as used in the plot_*.py scripts
    python pgf_test.py --out some/dir --no-open

Everything is written to the folder pgf_test_output next to this file (or --out).
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from homotopydecoding.simulation import scan_data, threshold_plot_detail
from homotopydecoding.pgfplotting import (
    write_scan_csv, write_collapse_csv,
    write_pgf_plot, write_pgf_inset_plot, write_pgf_collapse_plot, write_pgf_double_inset_plot,
)

# size of PGF_SIZES: the document it is shown in
DOCUMENTS = {
    "full": "article_a4",
    "column": "article_twocolumn",
    "presentation": "beamer",
}

PREAMBLE = r"""\usepackage{{xcolor}}
\usepackage{{amsmath}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.17}}
\usepgfplotslibrary{{groupplots}}
"""

ARTICLE = r"\documentclass[{options}]{{article}}" + "\n" + PREAMBLE + r"""\begin{{document}}
Text width \the\textwidth, column width \the\columnwidth.

\begin{{figure}}[h]
    \centering
    \input{{{tex}}}
    \caption{{size \texttt{{{size}}}}}
\end{{figure}}

\end{{document}}
"""

BEAMER = r"\documentclass[aspectratio=169]{{beamer}}" + "\n" + PREAMBLE + r"""\begin{{document}}
\begin{{frame}}{{size \texttt{{{size}}}, text width \the\textwidth}}
    \centering
    \input{{{tex}}}
\end{{frame}}
\end{{document}}
"""

TEMPLATES = {
    "article_a4": (ARTICLE, {"options": "a4paper"}),
    "article_twocolumn": (ARTICLE, {"options": "a4paper,twocolumn"}),
    "beamer": (BEAMER, {}),
}


def synthetic_scan_data():
    """logical failure rate ~ (p / pT)^((d + 1) / 2) with pT = 0.1, d = 3, 5, 7, 9"""
    probabilities, distances, failures, runs = [], [], [], []
    rng = np.random.default_rng(0)
    for d in [3, 5, 7, 9]:
        for p in np.geomspace(0.005, 0.1, 8):
            n = 100_000
            probabilities.append(float(p))
            distances.append(d)
            runs.append(n)
            failures.append(int(rng.binomial(n, min(1, (p / 0.1) ** ((d + 1) / 2)))))
    return probabilities, distances, failures, runs


def synthetic_detail_data():
    """zoom in around the threshold pT = 0.1: failure rate a function of (p - pT) * d^(1/nu), curves cross"""
    probabilities, distances, failures, runs = [], [], [], []
    rng = np.random.default_rng(1)
    nu = 1.4
    for d in [3, 5, 7, 9]:
        for p in np.linspace(0.085, 0.115, 7):
            n = 100_000
            x = (p - 0.1) * d ** (1 / nu)
            probabilities.append(float(p))
            distances.append(d)
            runs.append(n)
            failures.append(int(rng.binomial(n, 0.5 / (1 + np.exp(-40 * x)))))
    return probabilities, distances, failures, runs


def summary_data(path: str, min_failures: int):
    df = pd.read_csv(path).drop(columns=["runs", "loops"])
    df = df.groupby(["distance", "probability"], as_index=False)[["totalRuns", "invalids", "failures"]].sum()
    df = df[df["failures"] > min_failures]
    return df["probability"].to_list(), df["distance"].to_list(), df["failures"].to_list(), df["totalRuns"].to_list()


# the two datasets: file name of the csv files, the failures filter of the plot_*.py scripts and synthetic data
DATASETS = {
    "scan": {"csv": "curves", "min_failures": 1, "synthetic": synthetic_scan_data},
    "detail": {"csv": "detail", "min_failures": 10, "synthetic": synthetic_detail_data},
}

# the plot kinds: file name of the tex file
PLOTS = {"scan": "plot", "detail": "detail", "inset": "inset", "collapse": "collapse", "double": "double"}


def write_plot(kind: str, csvs: dict, tex: str, size: str, mark: float | None, mark_error: float | None):
    if kind == "scan":
        return write_pgf_plot(csvs["scan"], tex, size=size)
    if kind == "detail":
        return write_pgf_plot(csvs["detail"], tex, size=size, log=False)
    if kind == "collapse":
        # curves is the same near-threshold data the collapse/fit was computed from (not the wide-range scan
        # data), so its left/top panel matches threshold_plot_detail's own linear-axes "Landscape plot"
        return write_pgf_collapse_plot(csvs["detail"], csvs["collapse"], tex, size=size)
    if kind == "double":
        return write_pgf_double_inset_plot(
            [
                {"curves": csvs["scan"], "inset": csvs["detail"], "mark": mark, "mark_error": mark_error},
                {"curves": csvs["scan"], "inset": csvs["detail"]},
            ],
            tex, size=size,
        )
    return write_pgf_inset_plot(csvs["scan"], csvs["detail"], tex, size=size, mark=mark, mark_error=mark_error)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=[*PLOTS, "all"], default="all",
                        help="scan: log-log plot, detail: linear plot around the threshold, "
                             "inset: scan plot with the detail plot as a miniature, "
                             "collapse: scan plot and the collapsed plot of the detail data (fit of p_t and nu), "
                             "double: two inset plots side by side or stacked")
    parser.add_argument("--scan-summary", help="summary.csv of a scan experiment, synthetic data if not given")
    parser.add_argument("--detail-summary", help="summary.csv of a detail experiment, synthetic data if not given")
    parser.add_argument("--mark", type=float,
                        help="probability marked in the inset plot, the threshold 0.1 of the synthetic data "
                             "if not given (nothing is marked for --detail-summary)")
    parser.add_argument("--mark-error", type=float, help="uncertainty of --mark, 0.004 for the synthetic threshold")
    parser.add_argument("--out", default=str(Path(__file__).parent / "pgf_test_output"))
    parser.add_argument("--no-open", action="store_true", help="do not open the pdfs")
    args = parser.parse_args()

    # the tex files refer to the csv files by relative path, so work inside the output folder
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)

    mark = args.mark if args.mark is not None else (None if args.detail_summary else 0.1)
    mark_error = args.mark_error if args.mark_error is not None else (0.004 if args.mark is None and mark else None)

    # mark/mark_error are also persisted alongside the curve csv files (write_scan_csv/write_collapse_csv), so
    # they travel with the data on disk instead of only living in this script's mark/mark_error variables
    summaries = {"scan": args.scan_summary, "detail": args.detail_summary}
    csvs = {}
    for name, dataset in DATASETS.items():
        if summaries[name]:
            probabilities, distances, failures, runs = summary_data(summaries[name], dataset["min_failures"])
        else:
            probabilities, distances, failures, runs = dataset["synthetic"]()
        if name == "detail" and args.kind in ("collapse", "all"):
            fig, data = threshold_plot_detail(probabilities, distances, failures, runs, "")
            plt.close(fig)
            collapse = write_collapse_csv(data["collapse"], "collapse", mark=mark, mark_error=mark_error)
            csvs["collapse"] = collapse
            print("collapse:", collapse["curves"], collapse["fit"], "mark:", collapse["mark"])
        else:
            data = {"curves": scan_data(probabilities, distances, failures, runs)}
        result = write_scan_csv(data["curves"], dataset["csv"], mark=mark, mark_error=mark_error)
        csvs[name] = result["curves"]
        print(f"{name} csv:", csvs[name], "mark:", result["mark"])

    pdfs = []
    for kind in PLOTS if args.kind == "all" else [args.kind]:
        for size, document_kind in DOCUMENTS.items():
            tex = write_plot(kind, csvs, f"{PLOTS[kind]}_{size}.tex", size, mark, mark_error)
            document = f"document_{size}.tex" if kind == "scan" else f"document_{kind}_{size}.tex"
            template, fields = TEMPLATES[document_kind]
            Path(document).write_text(template.format(tex=tex, size=f"{kind}, {size}", **fields))

            result = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", document],
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                print(result.stdout[-2000:], file=sys.stderr)
                return 1
            pdfs.append(document.replace(".tex", ".pdf"))
            print(f"{kind}, {size}: {tex} -> {pdfs[-1]}")

    if not args.no_open:
        subprocess.run(["open", *pdfs])  # macOS

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
