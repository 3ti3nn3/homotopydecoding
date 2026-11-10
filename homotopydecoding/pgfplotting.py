import os
import re
import csv
import math
import pandas as pd

from .simulation import format


# sizes of the single pgfplots figures: axis, fonts, ticks, markers, legend and the miniature (inset) in the corner
PGF_SIZES = {
    "full": {  # full text width of an A4 page
        "width": r"\textwidth", "height": r"0.6\textwidth",
        "font": r"\small", "label_font": r"\normalsize", "tick_font": r"\normalsize", "tick_length": "5pt",
        "legend_font": r"\small", "mark_size": "2pt",
        "inset_width": 0.42, "inset_font": r"\scriptsize", "inset_mark_size": "1pt", "inset_shift": ("-6pt", "16pt"),
    },
    "column": {  # one column of a two column paper
        "width": r"\columnwidth", "height": r"0.75\columnwidth",
        "font": r"\footnotesize", "label_font": r"\normalsize", "tick_font": r"\small", "tick_length": "4pt",
        "legend_font": r"\scriptsize", "mark_size": "1.5pt",
        "inset_width": 0.52, "inset_font": r"\scriptsize", "inset_mark_size": "1pt", "inset_shift": ("-5pt", "15pt"),
    },
    "presentation": {  # text width of a slide, everything larger to be readable from afar
        "width": r"\textwidth", "height": r"0.55\textwidth",
        "font": r"\large", "label_font": r"\Large", "tick_font": r"\large", "tick_length": "6pt",
        "legend_font": r"\large", "mark_size": "3pt",
        "inset_width": 0.42, "inset_font": r"\small", "inset_mark_size": "2pt", "inset_shift": ("-8pt", "22pt"),
    },
}

# sizes of the two-panel collapse figures (write_pgf_collapse_plot): a PGF_SIZES base, the layout ("side" or
# "stacked"), the total width, the height of one panel and the font of the fit label; other keys override the base
PGF_PANELS = {
    "full": {
        "base": "column", "layout": "side", "width": r"\textwidth", "height": r"0.5\textwidth", "label_font": r"\scriptsize",
        "inset_width": 0.6, "inset_font": r"\tiny", "inset_shift": ("-4pt", "13pt"),
    },
    "column": {"base": "column", "layout": "stacked", "width": r"\columnwidth", "height": r"0.7\columnwidth", "label_font": r"\scriptsize"},
    "presentation": {"base": "presentation", "layout": "side", "width": r"\textwidth", "height": r"0.45\textwidth", "label_font": r"\footnotesize"},
}

# sizes of the two-panel inset figures (write_pgf_double_inset_plot): a PGF_SIZES base, the layout, and the width
# and height of one panel; other keys override the base
PGF_DOUBLE_PANELS = {
    "full": {"base": "column", "layout": "side", "width": r"0.49\textwidth", "height": r"0.62\textwidth"},
    "column": {"base": "column", "layout": "stacked", "width": r"\columnwidth", "height": r"0.85\columnwidth"},
    "presentation": {
        "base": "presentation", "layout": "side", "width": r"0.49\textwidth", "height": r"0.55\textwidth",
        "inset_width": 0.52, "inset_font": r"\scriptsize", "inset_shift": ("-6pt", "17pt"),
    },
}

# corners of the collapsed plot for the boxed fit label: node anchor -> position in rel axis cs
PGF_LABEL_POS = {
    "south east": "0.97,0.04",
    "south west": "0.03,0.04",
    "north east": "0.97,0.96",
    "north west": "0.03,0.96",
}

# curve colours and markers: the first four match the thesis colours (dzero/done/dtwo/dthree in general/setup.tex),
# the rest are colour blind safe (Okabe-Ito)
PGF_COLORS = ["0B3D91", "F2811D", "E6007E", "8E24AA", "009E73", "56B4E9", "F0E442", "000000"]
PGF_MARKS = ["*", "square*", "triangle*", "diamond*", "pentagon*", "star", "otimes*", "oplus*"]

# default opacity of the grey band showing the uncertainty of a mark (e.g. the threshold), see _pgf_mark
PGF_MARK_OPACITY = 0.12


# reading the experiment summaries
def summary_data(path: str, min_failures: int, min_distance: int, max_distances: int):
    """
    Reads an experiment summary csv file, sums the runs per distance and probability, and filters them.

    PARAMETERS
        path (str): the summary csv file
        min_failures (int): only keep points with more failures than this
        min_distance (int): only keep distances larger than this
        max_distances (int): only keep distances smaller than this
    RETURN
        probabilities (list[float]), distances (list[int]), failures (list[int]), total_runs (list[int])
    """
    df = pd.read_csv(path).drop(columns=["runs", "loops"])
    df = df.groupby(["distance", "probability"], as_index=False)[["totalRuns", "invalids", "failures"]].sum()
    df = df[df["failures"] > min_failures]
    df = df[(df["distance"] > min_distance) & (df["distance"] < max_distances)]
    return df["probability"].to_list(), df["distance"].to_list(), df["failures"].to_list(), df["totalRuns"].to_list()


# csv files of a single marked value (e.g. a fitted threshold)
def write_mark_csv(mark: float, mark_error: float | None, path: str):
    """
    Writes a value with its optional uncertainty to a csv file with the columns mark, mark_error.

    PARAMETERS
        mark (float): the value, e.g. a fitted threshold
        mark_error (float | None): its uncertainty
        path (str): the csv file to write
    RETURN
        path (str): the written csv file
    """
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mark", "mark_error"])
        writer.writerow([mark, "" if mark_error is None else mark_error])

    return path


def read_mark_csv(path: str):
    """
    Reads a csv file written by write_mark_csv back.

    PARAMETERS
        path (str): the csv file to read
    RETURN
        mark (float), mark_error (float | None)
    """
    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["mark", "mark_error"]:
            raise ValueError(f"{path} is not a write_mark_csv file, header is {reader.fieldnames}")
        row = next(reader)

    return float(row["mark"]), (float(row["mark_error"]) if row["mark_error"] else None)


def _write_optional_mark(mark: float | None, mark_error: float | None, path_prefix: str):
    """
    Writes the mark to {path_prefix}_mark.csv if it is given.

    PARAMETERS
        mark (float | None): the value, None for no file
        mark_error (float | None): its uncertainty, only allowed together with mark
        path_prefix (str): prefix of the csv file
    RETURN
        path (str | None): the written csv file, None if mark is None
    """
    if mark is None:
        if mark_error is not None:
            raise ValueError("mark_error needs mark")
        return None

    return write_mark_csv(mark, mark_error, f"{path_prefix}_mark.csv")


# csv files of the curves, read by the pgfplots figures below
def write_scan_csv(data: dict, path_prefix: str, mark: float | None = None, mark_error: float | None = None):
    """
    Writes the curves of scan_data to csv files, one per curve, with the columns p, pf, err_minus, err_plus.

    PARAMETERS
        data (dict): output of scan_data
        path_prefix (str): the files are named {path_prefix}_d{d}.csv or {path_prefix}_{method}_d{d}.csv
        mark (float | None): value to store in {path_prefix}_mark.csv, e.g. a fitted threshold
        mark_error (float | None): its uncertainty, only allowed together with mark
    RETURN
        result (dict): {"curves": list of the curve files, "mark": the mark file or None}
    """
    paths = []
    for key, curve in data.items():
        suffix = f"d{key}" if not isinstance(key, tuple) else f"{key[0]}_d{key[1]}"
        path = f"{path_prefix}_{suffix}.csv"
        with open(path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["p", "pf", "err_minus", "err_plus"])
            writer.writerows(zip(curve["x"], curve["y"], curve["yerr_minus"], curve["yerr_plus"]))
        paths.append(path)

    return {"curves": paths, "mark": _write_optional_mark(mark, mark_error, path_prefix)}


def write_collapse_csv(collapse: dict, path_prefix: str, mark: float | None = None, mark_error: float | None = None):
    """
    Writes the collapsed plot of threshold_plot_detail to csv files, one per distance (x, pf) and one for the fit (x, y).

    PARAMETERS
        collapse (dict): data["collapse"] of threshold_plot_detail
        path_prefix (str): the files are named {path_prefix}_d{d}.csv and {path_prefix}_fit.csv
        mark (float | None): value to store in {path_prefix}_mark.csv, e.g. a fitted threshold
        mark_error (float | None): its uncertainty, only allowed together with mark
    RETURN
        collapse (dict): {"curves": {legend label: csv path}, "fit": csv path, "params": {name: (value, error)},
            "mark": the mark file or None}, as needed by write_pgf_collapse_plot
    """
    curves = {}
    for d, curve in collapse["curves"].items():
        path = f"{path_prefix}_d{d}.csv"
        with open(path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["x", "pf"])
            writer.writerows(zip(curve["x"], curve["y"]))
        curves[rf"$d = {d}$"] = path

    fit_path = f"{path_prefix}_fit.csv"
    with open(fit_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["x", "y"])
        writer.writerows(zip(collapse["fit"]["x"], collapse["fit"]["y"]))

    return {
        "curves": curves, "fit": fit_path, "params": collapse["params"],
        "mark": _write_optional_mark(mark, mark_error, path_prefix),
    }


# reading the inputs of the pgfplots figures back
def _pgf_size(size: str):
    """
    Looks up a size of PGF_SIZES.

    PARAMETERS
        size (str): key of PGF_SIZES
    RETURN
        cfg (dict): the sizes of the figure
    """
    if size not in PGF_SIZES:
        raise ValueError(f"unknown size {size!r}, choose one of {list(PGF_SIZES)}")

    return PGF_SIZES[size]


def _pgf_curves(curves: dict[str, str] | list[str]):
    """
    Normalizes the curves to a dict {legend label: csv path}, labelling bare ..._d{d}.csv paths "$d = {d}$".

    PARAMETERS
        curves (dict[str, str] | list[str] | dict): {label: path}, a list of paths, or the output of write_scan_csv
    RETURN
        curves (dict[str, str]): {legend label: csv path}, sorted by d if labelled here
    """
    if isinstance(curves, dict) and "curves" in curves and "mark" in curves:
        curves = curves["curves"]

    if isinstance(curves, dict):
        return curves

    labelled = []
    for path in curves:
        match = re.search(r"_d(\d+)\.csv$", str(path))
        if match is None:
            raise ValueError(f"cannot read the distance from {path!r}, pass a dict {{label: path}} instead")
        labelled.append((int(match.group(1)), path))

    return {rf"$d = {d}$": path for d, path in sorted(labelled)}


def _pgf_mark_of(spec):
    """
    Reads the mark stored by write_scan_csv/write_collapse_csv in the "mark" entry of spec.

    PARAMETERS
        spec: output of write_scan_csv/write_collapse_csv, or anything else
    RETURN
        mark (float | None), mark_error (float | None): both None if spec carries no mark
    """
    if isinstance(spec, dict) and spec.get("mark"):
        return read_mark_csv(spec["mark"])

    return None, None


def _pgf_read(curves: dict[str, str]):
    """
    Reads the csv files written by write_scan_csv, checking their header.

    PARAMETERS
        curves (dict[str, str]): {legend label: csv path}
    RETURN
        xs (list[float]): the probabilities of all points
        ys (list[float]): the lower and upper ends of the error bars of all points
    """
    xs, ys = [], []
    for path in curves.values():
        with open(path, newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != ["p", "pf", "err_minus", "err_plus"]:
                raise ValueError(f"{path} is not a write_scan_csv file, header is {reader.fieldnames}")
            for row in reader:
                p, pf, minus, plus = (float(row[key]) for key in reader.fieldnames)
                xs.append(p)
                ys += [pf - minus, pf + plus]

    return xs, ys


def _pgf_read_pairs(path: str, columns: list[str]):
    """
    Reads a two-column csv file written by write_collapse_csv, checking its header.

    PARAMETERS
        path (str): the csv file
        columns (list[str]): the expected header, e.g. ["x", "pf"]
    RETURN
        pairs (list[tuple[float, float]]): the rows
    """
    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != columns:
            raise ValueError(f"{path} is not a write_collapse_csv file, header is {reader.fieldnames}")
        return [(float(row[columns[0]]), float(row[columns[1]])) for row in reader]


# building blocks of a pgfplots axis: ticks, the axis options, the curves and the dashed mark
def _pgf_precision(values: list[float]):
    """
    Number of digits of the tick labels of a linear axis, enough that neighbouring ticks get different labels.

    PARAMETERS
        values (list[float]): the data along the axis
    RETURN
        precision (int): at least 2
    """
    values = [v for v in values if not math.isnan(v)]
    width = max(values) - min(values) if values else 0

    return max(2, math.ceil(-math.log10(width)) + 2) if width > 0 else 2


def _pgf_linear_ticks(xs: list[float], ys: list[float]):
    """
    Tick label options of a linear axis, fixed point without a common factor 10^-n and with enough digits.

    PARAMETERS
        xs (list[float]): the data along the x-axis
        ys (list[float]): the data along the y-axis
    RETURN
        lines (list[str]): the axis options
    """
    return [
        r"    scaled ticks=false,",
        rf"    x tick label style={{/pgf/number format/fixed, /pgf/number format/precision={_pgf_precision(xs)}}},",
        rf"    y tick label style={{/pgf/number format/fixed, /pgf/number format/precision={_pgf_precision(ys)}}},",
    ]


def _pgf_log_ticks(ys: list[float]):
    """
    A labelled tick at every decade of a logarithmic y-axis, unless the data lies within one decade (then pgfplots' own).

    PARAMETERS
        ys (list[float]): the data along the y-axis
    RETURN
        lines (list[str]): the axis options, possibly empty
    """
    positive = [y for y in ys if not math.isnan(y) and y > 0]
    if len(positive) < 2 or math.floor(math.log10(min(positive))) == math.floor(math.log10(max(positive))):
        return []

    return [r"    ytick distance=10,"]


def _pgf_main_axis(cfg: dict, xlabel: str, ylabel: str, log: bool, xs: list[float], ys: list[float], name: str | None = None, legend_pos: str = "north west", legend_style: list[str] | None = None):
    """
    The opening lines of an axis of width #1, with labels, ticks, grid and legend.

    PARAMETERS
        cfg (dict): the sizes, see PGF_SIZES
        xlabel (str): label of the x-axis
        ylabel (str): label of the y-axis
        log (bool): logarithmic axes if True, linear if False
        xs (list[float]): the data along the x-axis
        ys (list[float]): the data along the y-axis
        name (str | None): tikz name of the axis, None for none
        legend_pos (str): pgfplots legend pos
        legend_style (list[str] | None): legend option lines replacing the default ones, None for the default
    RETURN
        lines (list[str]): "\\begin{axis}[" up to its closing "]"
    """
    if log:
        axis_scale = [
            r"    xmode=log, ymode=log,",
            *_pgf_log_ticks(ys),
        ]
    else:
        axis_scale = _pgf_linear_ticks(xs, ys)

    return [
        r"\begin{axis}[",
        r"    width=#1,",
        rf"    height={cfg['height']},",
        *([rf"    name={name},"] if name else []),
        *axis_scale,
        rf"    xlabel={{{xlabel}}}, ylabel={{{ylabel}}},",
        rf"    font={cfg['font']},",
        rf"    label style={{font={cfg['label_font']}}},",
        rf"    tick label style={{font={cfg['tick_font']}}},",
        rf"    major tick length={cfg['tick_length']}, minor tick length=0.5*{cfg['tick_length']},",
        r"    grid=major, grid style={gray!25},",
        r"    unbounded coords=jump,",
        *(legend_style if legend_style is not None else [
            rf"    legend style={{font={cfg['legend_font']}, cells={{anchor=west}}}},",
            rf"    legend pos={legend_pos},",
        ]),
        r"]",
    ]


def _pgf_as_group(axis_lines: list[str]):
    """
    Turns the opening lines of _pgf_main_axis into those of a groupplot subplot, which needs no "\\end{axis}".

    PARAMETERS
        axis_lines (list[str]): output of _pgf_main_axis
    RETURN
        lines (list[str]): "\\nextgroupplot[" up to its closing "]"
    """
    return [r"\nextgroupplot[", *axis_lines[1:]]


def _pgf_index(labels, known: dict[str, int] | None = None):
    """
    Assigns every label an index (i.e. colour and marker); known labels keep theirs, new ones get the next free one.

    PARAMETERS
        labels: the legend labels
        known (dict[str, int] | None): indices already assigned, e.g. in the main plot
    RETURN
        index (dict[str, int]): {label: index}
    """
    index = dict(known or {})
    for label in labels:
        if label not in index:
            index[label] = max(index.values(), default=-1) + 1

    return index


def _pgf_plots(curves: dict[str, str], index: dict[str, int], mark_size: str, line: bool, legend: bool):
    """
    The \\addplot of every curve, markers with error bars and optionally a line, in the colour of its index.

    PARAMETERS
        curves (dict[str, str]): {legend label: csv path}
        index (dict[str, int]): output of _pgf_index
        mark_size (str): size of the markers
        line (bool): connect the points by a line if True, only markers if False
        legend (bool): add a legend entry per curve
    RETURN
        lines (list[str]): the \\addplot commands
    """
    lines = []
    for label, path in curves.items():
        color = f"scanColor{index[label] % len(PGF_COLORS)}"
        mark = PGF_MARKS[index[label] % len(PGF_MARKS)]
        lines += [
            rf"\addplot+[color={color}, {'solid' if line else 'only marks'}, mark={mark}, mark size={mark_size},",
            rf"    mark options={{solid, fill={color}}},",
            r"    error bars/.cd, y dir=both, y explicit]",
            rf"    table[x=p, y=pf, y error minus=err_minus, y error plus=err_plus, col sep=comma] {{{path}}};",
        ]
        if legend:
            lines.append(rf"\addlegendentry{{{label}}}")

    return lines


def _pgf_mark(x: float, error: float | None = None, y: float = 1, opacity: float = PGF_MARK_OPACITY):
    """
    A dashed vertical line over the full height of the axis at x, with a shaded band of half width error around it.

    PARAMETERS
        x (float): position of the line
        error (float | None): half width of the band, None or 0 for no band
        y (float): any y within the plotted range of the axis, only to make the coordinate valid (pgfplots overflows
            for a y far outside the range)
        opacity (float): opacity of the grey band, lower is lighter
    RETURN
        lines (list[str]): the \\fill and \\draw commands
    """
    if error is not None and error < 0:
        raise ValueError(f"mark_error={error} is negative")

    def top(v):
        """
        The point at x = v on the top edge of the axis.
        """
        return rf"({{axis cs:{v:.12f},{y!r}}}|-{{rel axis cs:0,1}})"

    def bottom(v):
        """
        The point at x = v on the bottom edge of the axis.
        """
        return rf"({{axis cs:{v:.12f},{y!r}}}|-{{rel axis cs:0,0}})"

    lines = []
    if error:
        lines.append(rf"\fill[black, fill opacity={opacity}] {bottom(x - error)} rectangle {top(x + error)};")
    lines.append(rf"\draw[dashed, black!70] {bottom(x)} -- {top(x)};")

    return lines


# wrapping a picture into the tex file: colours, table search path and width fitting
def _pgf_header(out_path: str):
    """
    The requirements comment, the colours, and plots/<folder> and ../plots/<folder> on the table search path.

    PARAMETERS
        out_path (str): the tex file to write, its folder is where the csv files are looked up
    RETURN
        lines (list[str]): the header lines
    """
    folder = os.path.basename(os.path.dirname(os.path.abspath(out_path)))
    return [
        "% generated by write_pgf_plot, needs \\usepackage{pgfplots} and \\pgfplotsset{compat=1.17}",
        rf"\pgfplotsset{{table/search path={{plots/{folder},../plots/{folder}}}}}",
        *[rf"\definecolor{{scanColor{i}}}{{HTML}}{{{c}}}%" for i, c in enumerate(PGF_COLORS)],
    ]


def _pgf_group(picture: list[str], width: str, n: int = 1):
    """
    Typesets the picture twice, measuring and correcting #1 so that its n subplots side by side are exactly width wide.

    PARAMETERS
        picture (list[str]): the body of the tikzpicture, using #1 as the width of one subplot
        width (str): the total width, e.g. \\textwidth
        n (int): number of subplots side by side
    RETURN
        lines (list[str]): the tex lines
    """
    twice = f"2{width}" if width.startswith("\\") else f"({width})*2"
    if n == 1:
        first = width
        scanplotwidth = rf"\edef\scanplotwidth{{\the\dimexpr {twice}-\wd0\relax}}%"
    else:
        # \dimexpr needs the dimension before the operator (({width})*2, not 2*({width}))
        first = rf"\the\dimexpr ({width})/{n}\relax"
        scanplotwidth = rf"\edef\scanplotwidth{{\the\dimexpr ({twice}-\wd0)/{n}\relax}}%"

    return [
        r"\begingroup%",
        r"\def\scanplotbody#1{%",
        r"\begin{tikzpicture}",
        *picture,
        r"\end{tikzpicture}%",
        r"}%",
        rf"\setbox0\hbox{{\scanplotbody{{{first}}}}}%",
        scanplotwidth,
        r"\scanplotbody{\scanplotwidth}%",
        r"\endgroup%",
    ]


def _pgf_wrap(picture: list[str], cfg: dict, out_path: str):
    """
    The header and the picture fitted to the width of the size.

    PARAMETERS
        picture (list[str]): the body of the tikzpicture
        cfg (dict): the sizes, see PGF_SIZES
        out_path (str): the tex file to write
    RETURN
        lines (list[str]): the whole tex file
    """
    return [*_pgf_header(out_path), *_pgf_group(picture, cfg["width"]), ""]


# single plot
def write_pgf_plot(curves: dict[str, str] | list[str], out_path: str, size: str = "full", xlabel: str = r"$p$", ylabel: str = r"$p_l$", log: bool = True, line: bool = True):
    """
    Writes a pgfplots figure of csv files from write_scan_csv, with error bars, one colour per curve and a legend.
    The document needs \\usepackage{pgfplots} and \\pgfplotsset{compat=1.17}.

    PARAMETERS
        curves (dict[str, str] | list[str]): {legend label: csv path} or a list of csv paths ..._d{d}.csv
        out_path (str): the tex file to write
        size (str): key of PGF_SIZES ("full", "column" or "presentation")
        xlabel (str): label of the x-axis
        ylabel (str): label of the y-axis
        log (bool): logarithmic axes (scan plot) if True, linear (detail plot) if False
        line (bool): connect the points of a curve by a line if True, only markers if False
    RETURN
        out_path (str): the written tex file
    """
    cfg = _pgf_size(size)
    curves = _pgf_curves(curves)
    xs, ys = _pgf_read(curves)
    index = _pgf_index(curves)

    picture = [
        *_pgf_main_axis(cfg, xlabel, ylabel, log, xs, ys),
        *_pgf_plots(curves, index, cfg["mark_size"], line, legend=True),
        r"\end{axis}",
    ]

    with open(out_path, "w") as file:
        file.write("\n".join(_pgf_wrap(picture, cfg, out_path)))

    return out_path


# scan plot with the detail plot as a miniature, alone or as two panels
def _pgf_params_legend(cfg: dict, params: dict | None, mark: float | None, name: str):
    """
    A framed box of the fit parameters at the top left of the axis, with the legend of the distances right below it.

    PARAMETERS
        cfg (dict): the sizes, see PGF_SIZES
        params (dict | None): {"pT": (value, error), "nu": (value, error)}, either key optional, None for no box
        mark (float | None): if given, p_t gets the dashed line of the mark in front of it
        name (str): tikz name of the axis
    RETURN
        legend_style (list[str] | None): the legend options of the axis, None for the default legend
        axis_lines (list[str]): the box, inside the axis
        after_lines (list[str]): the dashed line in front of p_t, after the axis
    """
    if params is None:
        return None, [], []
    unknown = set(params) - {"pT", "nu"}
    if unknown:
        raise ValueError(f"unknown params {sorted(unknown)}, only pT and nu are supported")

    dashed = mark is not None and "pT" in params
    # room for the dashed line in front of the texts, as wide as the legend images of the distances
    indent = r"\hspace*{0.6cm}\ " if dashed else ""
    text = r" \\ ".join(
        rf"{indent}${label} = {format(*params[key])}$" for label, key in [("p_t", "pT"), (r"\nu", "nu")] if key in params
    )

    top = f"{name}params"
    legend_style = [
        # row/column sep: pinning a pgfplots legend to an external node's anchor (at=,
        # anchor=, below) rather than a built-in legend pos loses pgfplots' own tight
        # row/column spacing and falls back to a much larger default, so both have to
        # be set explicitly here to get the usual compact legend back.
        rf"    legend style={{font={cfg['legend_font']}, cells={{anchor=west}}, row sep=-3pt, column sep=-3pt,",
        rf"        at={{({top}.south west)}}, anchor=north west, yshift=-3pt}},",
    ]
    # inner xsep lines the texts up with the ones of the legend below
    axis_lines = [
        rf"\node[anchor=north west, draw, fill=white, inner xsep=3.25pt, inner ysep=2pt, font={cfg['legend_font']}, align=left] ({top})",
        rf"    at (rel axis cs:0.03,0.97) {{{text}}};",
    ]
    after_lines = []
    if dashed:
        after_lines.append(rf"\draw[dashed, black!70] ([yshift=0.5ex]{top}.base west) ++(3.25pt,0) -- ++(0.6cm,0);")

    return legend_style, axis_lines, after_lines


def _pgf_inset_axis(cfg: dict, inset: dict[str, str], index: dict[str, int], line: bool, mark: float | None, mark_error: float | None, at: str, mark_opacity: float = PGF_MARK_OPACITY):
    """
    The axis of a detail plot (linear, no labels, no legend) as a miniature with its bottom right corner at the anchor at.

    PARAMETERS
        cfg (dict): the sizes, see PGF_SIZES
        inset (dict[str, str]): {legend label: csv path} of the miniature
        index (dict[str, int]): colour indices of the main plot, continued by the miniature
        line (bool): connect the points by a line if True, only markers if False
        mark (float | None): probability to mark by a dashed line, None for none
        mark_error (float | None): half width of the shaded band around the mark
        at (str): tikz anchor of the bottom right corner, e.g. "main.south east"
        mark_opacity (float): opacity of the grey band of mark_error around the mark, lower is lighter
    RETURN
        lines (list[str]): "\\begin{axis}[" up to "\\end{axis}"
    """
    inset_xs, inset_ys = _pgf_read(inset)
    inset_index = _pgf_index(inset, index)

    # three ticks on the x-axis of the miniature, it is too small for more
    x_min, x_max = min(inset_xs), max(inset_xs)
    xticks = ", ".join(f"{x:.{_pgf_precision(inset_xs)}f}" for x in [x_min, (x_min + x_max) / 2, x_max])
    shift_x, shift_y = cfg["inset_shift"]

    inset_mark_lines = []
    if mark is not None:
        if not x_min <= mark <= x_max:
            raise ValueError(f"mark={mark} is outside the range [{x_min}, {x_max}] of the miniature")
        inset_mark_lines = _pgf_mark(mark, mark_error, y=max(inset_ys), opacity=mark_opacity)

    return [
        r"\begin{axis}[",
        rf"    at={{({at})}}, anchor=south east,",
        rf"    xshift={shift_x}, yshift={shift_y},",
        rf"    width={cfg['inset_width']}*#1, height={0.75 * cfg['inset_width']:.3f}*#1,",
        rf"    xtick={{{xticks}}},",
        *_pgf_linear_ticks(inset_xs, inset_ys),
        rf"    font={cfg['inset_font']},",
        r"    major tick length=2pt, minor tick length=1pt,",
        r"    axis background/.style={fill=white},",
        r"    grid=major, grid style={gray!25},",
        r"    unbounded coords=jump,",
        r"]",
        *_pgf_plots(inset, inset_index, cfg["inset_mark_size"], line, legend=False),
        *inset_mark_lines,
        r"\end{axis}",
    ]


def _pgf_inset_picture(cfg: dict, curves: dict[str, str], inset: dict[str, str], xlabel: str, ylabel: str, line: bool, mark: float | None, mark_error: float | None, name: str = "main", params: dict | None = None, mark_opacity: float = PGF_MARK_OPACITY):
    """
    The body of an inset plot: a logarithmic scan plot with its detail plot as a miniature in the bottom right corner.

    PARAMETERS
        cfg (dict): the sizes, see PGF_SIZES
        curves (dict[str, str]): {legend label: csv path} of the scan plot
        inset (dict[str, str]): {legend label: csv path} of the miniature
        xlabel (str): label of the x-axis
        ylabel (str): label of the y-axis
        line (bool): connect the points by a line if True, only markers if False
        mark (float | None): probability to mark by a dashed line in both, None for none
        mark_error (float | None): half width of the shaded band around the mark
        name (str): tikz name of the scan axis, distinct per panel
        params (dict | None): fit parameters for the box above the legend, see _pgf_params_legend
        mark_opacity (float): opacity of the grey band of mark_error around the mark, lower is lighter
    RETURN
        lines (list[str]): the body of the tikzpicture
    """
    xs, ys = _pgf_read(curves)
    index = _pgf_index(curves)

    main_mark_lines = []
    if mark is not None:
        if not min(xs) <= mark <= max(xs):
            raise ValueError(f"mark={mark} is outside the range [{min(xs)}, {max(xs)}] of the plot")
        # the anchor y has to lie within each axis' own plotted range (see _pgf_mark), which differs between
        # the logarithmic main axis and the linear inset, so the two axes need their own mark lines
        main_mark_lines = _pgf_mark(mark, mark_error, y=max(ys), opacity=mark_opacity)
    elif mark_error is not None:
        raise ValueError("mark_error needs mark")

    legend_style, legend_lines, after_legend_lines = _pgf_params_legend(cfg, params, mark, name)

    return [
        *_pgf_main_axis(cfg, xlabel, ylabel, True, xs, ys, name=name, legend_style=legend_style),
        *legend_lines,
        *_pgf_plots(curves, index, cfg["mark_size"], line, legend=True),
        *main_mark_lines,
        r"\end{axis}",
        *after_legend_lines,
        *_pgf_inset_axis(cfg, inset, index, line, mark, mark_error, f"{name}.south east", mark_opacity),
    ]


def write_pgf_inset_plot(curves: dict[str, str] | list[str], inset: dict[str, str] | list[str], out_path: str, size: str = "full", xlabel: str = r"$p$", ylabel: str = r"$p_l$", line: bool = True, mark: float | None = None, mark_error: float | None = None, params: dict | None = None, mark_opacity: float = PGF_MARK_OPACITY):
    """
    Writes a pgfplots figure of the scan plot (logarithmic) with the detail plot (linear) as a miniature in its
    bottom right corner. The colour of a distance is the same in both, the document needs as write_pgf_plot.

    PARAMETERS
        curves (dict[str, str] | list[str]): csv files of the scan plot, as write_pgf_plot
        inset (dict[str, str] | list[str]): csv files of the miniature, same format
        out_path (str): the tex file to write
        size (str): key of PGF_SIZES
        xlabel (str): label of the x-axis
        ylabel (str): label of the y-axis
        line (bool): connect the points of a curve by a line if True, only markers if False
        mark (float | None): probability to mark by a dashed line in both, e.g. the threshold; if it and mark_error
            are None, the mark stored in curves or inset by write_scan_csv/write_collapse_csv is used
        mark_error (float | None): half width of the shaded band around the mark
        params (dict | None): fit parameters {"pT": (value, error), "nu": (value, error)} in a box above the
            legend, None for none
        mark_opacity (float): opacity of the grey band of mark_error around the mark, lower is lighter
    RETURN
        out_path (str): the written tex file
    """
    cfg = _pgf_size(size)
    if mark is None and mark_error is None:
        mark, mark_error = _pgf_mark_of(curves)
        if mark is None:
            mark, mark_error = _pgf_mark_of(inset)

    curves = _pgf_curves(curves)
    inset = _pgf_curves(inset)

    picture = _pgf_inset_picture(cfg, curves, inset, xlabel, ylabel, line, mark, mark_error, params=params,
                                  mark_opacity=mark_opacity)

    with open(out_path, "w") as file:
        file.write("\n".join(_pgf_wrap(picture, cfg, out_path)))

    return out_path


def write_pgf_double_inset_plot(panels: list[dict], out_path: str, size: str = "full", xlabel: str = r"$p$", ylabel: str = r"$p_l$", line: bool = True, mark_opacity: float = PGF_MARK_OPACITY):
    """
    Writes a pgfplots figure with two panels, each an inset plot as write_pgf_inset_plot.

    PARAMETERS
        panels (list[dict]): exactly two dicts with the keys "curves" and "inset" and optionally "mark",
            "mark_error" and "params", each as the argument of the same name of write_pgf_inset_plot
        out_path (str): the tex file to write
        size (str): key of PGF_DOUBLE_PANELS ("full" and "presentation" side by side, "column" stacked)
        xlabel (str): label of the x-axis of both panels
        ylabel (str): label of the y-axis of both panels
        line (bool): connect the points of a curve by a line if True, only markers if False
        mark_opacity (float): opacity of the grey band of mark_error around the mark, lower is lighter
    RETURN
        out_path (str): the written tex file
    """
    if len(panels) != 2:
        raise ValueError(f"panels has {len(panels)} entries, write_pgf_double_inset_plot needs exactly 2")
    if size not in PGF_DOUBLE_PANELS:
        raise ValueError(f"unknown size {size!r}, choose one of {list(PGF_DOUBLE_PANELS)}")
    panel_cfg = PGF_DOUBLE_PANELS[size]
    overrides = {k: v for k, v in panel_cfg.items() if k not in ("base", "layout")}
    cfg = {**PGF_SIZES[panel_cfg["base"]], **overrides}

    def panel_mark(panel):
        """
        The mark of a panel, given or stored in its curves or inset files, see write_pgf_inset_plot.
        """
        mark, mark_error = panel.get("mark"), panel.get("mark_error")
        if mark is None and mark_error is None:
            mark, mark_error = _pgf_mark_of(panel["curves"])
            if mark is None:
                mark, mark_error = _pgf_mark_of(panel["inset"])
        return mark, mark_error

    pictures = [
        _pgf_inset_picture(cfg, _pgf_curves(panel["curves"]), _pgf_curves(panel["inset"]), xlabel, ylabel, line,
                            *panel_mark(panel), params=panel.get("params"), mark_opacity=mark_opacity)
        for panel in panels
    ]

    separator = r"\hfill%" if panel_cfg["layout"] == "side" else r"\par\medskip"
    lines = [
        *_pgf_header(out_path),
        *_pgf_group(pictures[0], panel_cfg["width"]),
        separator,
        *_pgf_group(pictures[1], panel_cfg["width"]),
        "",
    ]

    with open(out_path, "w") as file:
        file.write("\n".join(lines))

    return out_path


# data plot next to the collapsed plot of the threshold fit
def write_pgf_collapse_plot(curves: dict[str, str] | list[str], collapse: dict, out_path: str, size: str = "full", xlabel: str = r"$p$", ylabel: str = r"$p_l$", collapse_xlabel: str = r"$(p - p_t)\,d^{1/\nu}$", line: bool = True, log: bool = False, mark: float | None = None, mark_error: float | None = None, inset: dict[str, str] | list[str] | None = None, label_pos: str = "south east", xticks: list[float] | None = None, mark_opacity: float = PGF_MARK_OPACITY):
    """
    Writes a pgfplots figure with two panels, the data near the threshold and the collapsed plot with the fit and
    its parameters. The document additionally needs \\usepgfplotslibrary{groupplots}.

    PARAMETERS
        curves (dict[str, str] | list[str]): csv files of the left/top plot, as write_pgf_plot
        collapse (dict): csv files of the collapsed plot, as returned by write_collapse_csv
        out_path (str): the tex file to write
        size (str): key of PGF_PANELS ("full" and "presentation" side by side, "column" stacked)
        xlabel (str): label of the x-axis of the left/top plot
        ylabel (str): label of the y-axis of both plots
        collapse_xlabel (str): label of the x-axis of the collapsed plot
        line (bool): connect the points of the left/top plot by a line if True, only markers if False
        log (bool): logarithmic axes for the left/top plot if True, linear if False
        mark (float | None): probability to mark by a dashed line in the left/top plot; if it and mark_error
            are None, the mark stored in curves, inset or collapse is used
        mark_error (float | None): half width of the shaded band around the mark
        inset (dict[str, str] | list[str] | None): csv files of a miniature in the left/top plot, None for none
        label_pos (str): corner of the collapsed plot for the fit label, key of PGF_LABEL_POS
        xticks (list[float] | None): x ticks of the left/top plot, None for pgfplots' automatic ones
        mark_opacity (float): opacity of the grey band of mark_error around the mark, lower is lighter
    RETURN
        out_path (str): the written tex file
    """
    if label_pos not in PGF_LABEL_POS:
        raise ValueError(f"unknown label_pos {label_pos!r}, choose one of {list(PGF_LABEL_POS)}")
    if size not in PGF_PANELS:
        raise ValueError(f"unknown size {size!r}, choose one of {list(PGF_PANELS)}")
    panel = PGF_PANELS[size]
    cfg = {**PGF_SIZES[panel["base"]], **{k: v for k, v in panel.items() if k not in ("base", "layout", "label_font")}}

    if mark is None and mark_error is None:
        mark, mark_error = _pgf_mark_of(curves)
        if mark is None and inset is not None:
            mark, mark_error = _pgf_mark_of(inset)
        if mark is None:
            mark, mark_error = _pgf_mark_of(collapse)

    curves = _pgf_curves(curves)
    xs, ys = _pgf_read(curves)
    index = _pgf_index(curves)

    # the inset is its own axis on top of the groupplot, anchored to the left/top subplot (group c1r1)
    inset_lines = [] if inset is None else _pgf_inset_axis(cfg, _pgf_curves(inset), index, line, mark, mark_error, "group c1r1.south east", mark_opacity)

    mark_lines = []
    if mark is not None:
        if not min(xs) <= mark <= max(xs):
            raise ValueError(f"mark={mark} is outside the range [{min(xs)}, {max(xs)}] of the plot")
        mark_lines = _pgf_mark(mark, mark_error, y=max(ys), opacity=mark_opacity)
    elif mark_error is not None:
        raise ValueError("mark_error needs mark")

    points = {label: _pgf_read_pairs(path, ["x", "pf"]) for label, path in collapse["curves"].items()}
    fit = _pgf_read_pairs(collapse["fit"], ["x", "y"])
    collapse_xs = [x for pts in points.values() for x, _ in pts] + [x for x, _ in fit]
    collapse_ys = [y for pts in points.values() for _, y in pts] + [y for _, y in fit]
    collapse_index = _pgf_index(points, index)

    params = collapse["params"]
    label = r"\\ ".join([
        r"$A + Bx + Cx^2$",
        *[rf"${name} = {format(*params[key])}$" for name, key in [("p_t", "pT"), (r"\nu", "nu")]],
    ])

    # a groupplot (needs \usepgfplotslibrary{groupplots}) aligns the actual axis frames of its subplots to the
    # same size, which two independently sized tikzpictures cannot guarantee when their tick labels differ in
    # width (e.g. the left/top plot's y ticks are usually narrower than the right/bottom one's)
    cols, rows = (2, 1) if panel["layout"] == "side" else (1, 2)
    sep = "horizontal sep=1.3cm" if panel["layout"] == "side" else "vertical sep=1.7cm"

    plot_axis = _pgf_as_group(_pgf_main_axis(cfg, xlabel, ylabel, log, xs, ys))
    if xticks is not None:
        # right after "\nextgroupplot[", the options of the axis are unordered
        plot_axis.insert(1, rf"    xtick={{{', '.join(repr(float(x)) for x in xticks)}}},")
    collapse_axis = _pgf_as_group(_pgf_main_axis(cfg, collapse_xlabel, ylabel, False, collapse_xs, collapse_ys))

    collapse_plots = []
    for name, path in collapse["curves"].items():
        color = f"scanColor{collapse_index[name] % len(PGF_COLORS)}"
        marker = PGF_MARKS[collapse_index[name] % len(PGF_MARKS)]
        collapse_plots += [
            rf"\addplot+[forget plot, color={color}, only marks, mark={marker}, mark size={cfg['mark_size']},",
            rf"    mark options={{solid, fill={color}}}]",
            rf"    table[x=x, y=pf, col sep=comma] {{{path}}};",
        ]

    picture = [
        r"\begin{groupplot}[",
        rf"    group style={{group name=group, group size={cols} by {rows}, {sep}}},",
        r"]",
        *plot_axis,
        *_pgf_plots(curves, index, cfg["mark_size"], line, legend=True),
        *mark_lines,
        *collapse_axis,
        *collapse_plots,
        # a legend cannot hold several lines, the fit and its parameters are a boxed label in the corner label_pos
        r"\addplot[black, no marks, line width=1pt]",
        rf"    table[x=x, y=y, col sep=comma] {{{collapse['fit']}}};",
        rf"\node[anchor={label_pos}, align=left, draw, fill=white, fill opacity=0.9, text opacity=1, inner sep=3pt, font={panel['label_font']}]",
        rf"    at (rel axis cs:{PGF_LABEL_POS[label_pos]}) {{{label}}};",
        r"\end{groupplot}",
        *inset_lines,
    ]

    lines = [
        *_pgf_header(out_path),
        "% write_pgf_collapse_plot also needs \\usepgfplotslibrary{groupplots}",
        *_pgf_group(picture, panel["width"], n=cols),
        "",
    ]

    with open(out_path, "w") as file:
        file.write("\n".join(lines))

    return out_path


def write_pgf_inset_collapse_plot(curves: dict[str, str] | list[str], inset: dict[str, str] | list[str], collapse: dict, out_path: str, size: str = "full", xlabel: str = r"$p$", ylabel: str = r"$p_l$", collapse_xlabel: str = r"$(p - p_t)\,d^{1/\nu}$", line: bool = True, mark: float | None = None, mark_error: float | None = None, label_pos: str = "south east", xticks: list[float] | None = None, mark_opacity: float = PGF_MARK_OPACITY):
    """
    Writes write_pgf_collapse_plot with a logarithmic scan plot and the detail plot as its miniature in the left/top panel.

    PARAMETERS
        curves (dict[str, str] | list[str]): csv files of the scan plot, as write_pgf_inset_plot
        inset (dict[str, str] | list[str]): csv files of the miniature, as write_pgf_inset_plot
        collapse (dict): csv files of the collapsed plot, as returned by write_collapse_csv
        out_path (str): the tex file to write
        size (str): key of PGF_PANELS
        xlabel (str): label of the x-axis of the scan plot
        ylabel (str): label of the y-axis of both plots
        collapse_xlabel (str): label of the x-axis of the collapsed plot
        line (bool): connect the points of a curve by a line if True, only markers if False
        mark (float | None): probability to mark by a dashed line in the scan plot and the miniature; if it and
            mark_error are None, the mark stored in curves, inset or collapse is used
        mark_error (float | None): half width of the shaded band around the mark
        label_pos (str): corner of the collapsed plot for the fit label, key of PGF_LABEL_POS
        xticks (list[float] | None): x ticks of the scan plot, None for pgfplots' automatic ones
        mark_opacity (float): opacity of the grey band of mark_error around the mark, lower is lighter
    RETURN
        out_path (str): the written tex file
    """
    return write_pgf_collapse_plot(curves, collapse, out_path, size=size, xlabel=xlabel, ylabel=ylabel, collapse_xlabel=collapse_xlabel,
                                   line=line, log=True, mark=mark, mark_error=mark_error, inset=inset, label_pos=label_pos, xticks=xticks, mark_opacity=mark_opacity)
