"""
Building pgfplots (.tex) figures from the fit data of simulation.py, for plots with full LaTeX control
(colours, fonts, sizes) instead of sinter's own matplotlib plots.
"""
import os
import re
import csv
import math

from .simulation import format


def write_mark_csv(mark: float, mark_error: float | None, path: str):
    """
    Writes a single value with its optional uncertainty (e.g. a fitted threshold, see write_pgf_inset_plot's
    mark/mark_error) to a small csv file with the columns mark, mark_error, so it travels alongside the curve
    data on disk instead of only living in memory. Read back with read_mark_csv.
    """
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mark", "mark_error"])
        writer.writerow([mark, "" if mark_error is None else mark_error])

    return path


def read_mark_csv(path: str):
    """
    Reads a csv file written by write_mark_csv (or the mark of write_scan_csv/write_collapse_csv) back.

    RETURNS
        mark (float), mark_error (float | None)
    """
    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["mark", "mark_error"]:
            raise ValueError(f"{path} is not a write_mark_csv file, header is {reader.fieldnames}")
        row = next(reader)

    return float(row["mark"]), (float(row["mark_error"]) if row["mark_error"] else None)


def _write_optional_mark(mark: float | None, mark_error: float | None, path_prefix: str):
    """ write_mark_csv to "{path_prefix}_mark.csv" if mark is given, None otherwise. """
    if mark is None:
        if mark_error is not None:
            raise ValueError("mark_error needs mark")
        return None

    return write_mark_csv(mark, mark_error, f"{path_prefix}_mark.csv")


def write_scan_csv(data: dict, path_prefix: str, mark: float | None = None, mark_error: float | None = None):
    """
    Writes the curves of scan_data to csv files, one file per curve, with the columns p, pf, err_minus,
    err_plus (e.g. for \\addplot table[x=p, y=pf, y error minus=err_minus, y error plus=err_plus]).

    PARAMETERS
        data (dict): output of scan_data
        path_prefix (str): the files are named {path_prefix}_d{d}.csv or {path_prefix}_{method}_d{d}.csv, the
            mark file (if any) {path_prefix}_mark.csv
        mark (float | None): value to persist alongside the curves, e.g. a fitted threshold to later mark with
            write_pgf_inset_plot/write_pgf_double_inset_plot, see write_mark_csv
        mark_error (float | None): its uncertainty, only allowed together with mark
    RETURNS
        result (dict): {"curves": paths (list[str], the curve files, as before), "mark": path of the mark file,
            or None if mark is None}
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


# sizes of the pgfplots figures: axis width/height, font of the axis, the axis labels, the tick labels and the legend,
# tick length, marker size, and the width (relative to the axis), font, marker size and offset from the corner
# of the inset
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

# sizes of the figures with two panels (write_pgf_collapse_plot): the sizes of PGF_SIZES for fonts and markers,
# and the layout, total width (of both panels together, a pgfplots groupplot aligns their frames to the same
# size for us) and the height of one panel, and the font of the label of the fit. "side": next to each other
# over the text width, "stacked": under each other in one column. Like PGF_DOUBLE_PANELS, a size can override
# any PGF_SIZES key of its base, e.g. the miniature of write_pgf_inset_collapse_plot in the narrow side panels
PGF_PANELS = {
    "full": {
        "base": "column", "layout": "side", "width": r"\textwidth", "height": r"0.5\textwidth", "label_font": r"\scriptsize",
        "inset_width": 0.6, "inset_font": r"\tiny", "inset_shift": ("-4pt", "13pt"),
    },
    "column": {"base": "column", "layout": "stacked", "width": r"\columnwidth", "height": r"0.7\columnwidth", "label_font": r"\scriptsize"},
    "presentation": {"base": "presentation", "layout": "side", "width": r"\textwidth", "height": r"0.45\textwidth", "label_font": r"\footnotesize"},
}

# sizes of the figures with two inset-plot panels (write_pgf_double_inset_plot): the size of PGF_SIZES for fonts,
# markers and the inset, and the layout, width and height of one panel. Same "side"/"stacked" convention as
# PGF_PANELS, but each panel needs more height, since it holds a miniature of its own
# a panel can override any PGF_SIZES key of its base, e.g. because it is narrower than a normal single plot
PGF_DOUBLE_PANELS = {
    "full": {"base": "column", "layout": "side", "width": r"0.49\textwidth", "height": r"0.62\textwidth"},
    "column": {"base": "column", "layout": "stacked", "width": r"\columnwidth", "height": r"0.85\columnwidth"},
    "presentation": {
        "base": "presentation", "layout": "side", "width": r"0.49\textwidth", "height": r"0.55\textwidth",
        "inset_width": 0.52, "inset_font": r"\scriptsize", "inset_shift": ("-6pt", "17pt"),
    },
}

# corners of the collapsed plot for its boxed label of the fit (write_pgf_collapse_plot): the node anchor and
# its position in rel axis cs, slightly inside the frame
PGF_LABEL_POS = {
    "south east": "0.97,0.04",
    "south west": "0.03,0.04",
    "north east": "0.97,0.96",
    "north west": "0.03,0.96",
}

# colour blind safe palette (Okabe-Ito) and markers, cycled through the curves
PGF_COLORS = ["0072B2", "D55E00", "009E73", "CC79A7", "E69F00", "56B4E9", "F0E442", "000000"]
PGF_MARKS = ["*", "square*", "triangle*", "diamond*", "pentagon*", "star", "otimes*", "oplus*"]


def _pgf_curves(curves: dict[str, str] | list[str]):
    """
    A dict {legend label: csv path}, given either as such, as a list of csv paths of the form ..._d{d}.csv
    (sorted by d and labelled "$d = {d}$"), or as the dict returned by write_scan_csv ({"curves": ..., "mark":
    ...}), whose "curves" entry is unwrapped the same way. See _pgf_mark_of for reading back its embedded mark.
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
    (mark, mark_error) embedded in spec's "mark" entry by write_scan_csv/write_collapse_csv, read back with
    read_mark_csv, or (None, None) if spec isn't such a dict or carries no mark.
    """
    if isinstance(spec, dict) and spec.get("mark"):
        return read_mark_csv(spec["mark"])

    return None, None


def _pgf_read(curves: dict[str, str]):
    """
    Checks that the csv files are written by write_scan_csv and returns the values of the x-axis and the
    lower and upper ends of the error bars of all curves.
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


def _pgf_precision(values: list[float]):
    """
    Number of digits of the tick labels of a linear axis, as many as the range of the values needs, such that
    neighbouring ticks are not rounded to the same label (0.105 and 0.11).
    """
    values = [v for v in values if not math.isnan(v)]
    width = max(values) - min(values) if values else 0

    return max(2, math.ceil(-math.log10(width)) + 2) if width > 0 else 2


def _pgf_linear_ticks(xs: list[float], ys: list[float]):
    """ Tick labels of a linear axis without a common factor 10^-2 (0.05 instead of 5), with enough digits. """
    return [
        r"    scaled ticks=false,",
        rf"    x tick label style={{/pgf/number format/fixed, /pgf/number format/precision={_pgf_precision(xs)}}},",
        rf"    y tick label style={{/pgf/number format/fixed, /pgf/number format/precision={_pgf_precision(ys)}}},",
    ]


def _pgf_index(labels, known: dict[str, int] | None = None):
    """ Index (i.e. colour and marker) of every label. Known labels keep theirs, new ones get the next free one. """
    index = dict(known or {})
    for label in labels:
        if label not in index:
            index[label] = max(index.values(), default=-1) + 1

    return index


def _pgf_plots(curves: dict[str, str], index: dict[str, int], mark_size: str, line: bool, legend: bool):
    """ The \\addplot of every curve: markers with error bars and optionally a line, in the colour of its index. """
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


def _pgf_log_ticks(ys: list[float]):
    """
    "ytick distance=10" if the y data spans an actual power of ten (so every decade gets a labelled tick, not
    only every second one), otherwise nothing. A small-scale range (e.g. failure rates all within one decade,
    as in a detail scan near the threshold) can then contain no power of ten at all, and forcing the distance
    would leave the axis with no y ticks whatsoever - pgfplots' own automatic ticks handle that case instead.
    """
    positive = [y for y in ys if not math.isnan(y) and y > 0]
    if len(positive) < 2 or math.floor(math.log10(min(positive))) == math.floor(math.log10(max(positive))):
        return []

    return [r"    ytick distance=10,"]


def _pgf_main_axis(cfg: dict, xlabel: str, ylabel: str, log: bool, xs: list[float], ys: list[float], name: str | None = None, legend_pos: str = "north west", legend_style: list[str] | None = None):
    """
    The opening lines of the axis of the figure, with the legend at the top left (or legend_pos), or the lines
    legend_style instead of the default ones if given.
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
    _pgf_main_axis's opening lines, for use as a subplot of a groupplot: "\\begin{axis}[" becomes
    "\\nextgroupplot[", and (unlike a standalone axis) no "\\end{axis}" follows - the next "\\nextgroupplot" (or
    the enclosing "\\end{groupplot}") closes it implicitly.
    """
    return [r"\nextgroupplot[", *axis_lines[1:]]


def _pgf_mark(x: float, error: float | None = None, y: float = 1):
    """
    A dashed vertical line over the full height of the axis at x, and a shaded band of half width error around
    it. y is only there to make the coordinate valid, it is replaced by the height. It has to lie within the
    axis' own plotted range: 1 is safe for a logarithmic axis (p_l <= 1), but a linear axis (e.g. the inset)
    can have a y range far from 1, and pgfplots would then extrapolate the transform of axis cs past TeX's
    dimension limit before the "|-" below discards it.
    """
    if error is not None and error < 0:
        raise ValueError(f"mark_error={error} is negative")

    def top(v):
        return rf"({{axis cs:{v:.12f},{y!r}}}|-{{rel axis cs:0,1}})"

    def bottom(v):
        return rf"({{axis cs:{v:.12f},{y!r}}}|-{{rel axis cs:0,0}})"

    lines = []
    if error:
        lines.append(rf"\fill[black, fill opacity=0.12] {bottom(x - error)} rectangle {top(x + error)};")
    lines.append(rf"\draw[dashed, black!70] {bottom(x)} -- {top(x)};")

    return lines


def _pgf_header(out_path: str):
    """
    The comment on the requirements, the definition of the colours, and out_path's own folder (by convention
    plots/<name>, matching every plot.py so far) on the pgfplots table search path, so that the \\addplot
    table{...} calls below (which reference their csv files by bare filename) find them regardless of whether
    the generated file ends up \\input from within its own folder (e.g. its own document.tex) or, two directories
    deep, from a subfile of the thesis/presentation (e.g. \\input{../plots/<name>/figure.tex}) - the two depths
    at which this project's LaTeX documents currently \\input a plot. Without this, a document that has never
    seen this particular plot's folder before fails with "Could not read table file ... in 'search path=.'".
    """
    folder = os.path.basename(os.path.dirname(os.path.abspath(out_path)))
    return [
        "% generated by write_pgf_plot, needs \\usepackage{pgfplots} and \\pgfplotsset{compat=1.17}",
        rf"\pgfplotsset{{table/search path={{plots/{folder},../plots/{folder}}}}}",
        *[rf"\definecolor{{scanColor{i}}}{{HTML}}{{{c}}}%" for i, c in enumerate(PGF_COLORS)],
    ]


def _pgf_group(picture: list[str], width: str, n: int = 1):
    """
    The picture (which takes as #1 the width shared by the n subplots side by side that use it, e.g. via
    width=#1 on each \\nextgroupplot of a groupplot with n columns) sized such that the n subplots together
    are exactly width wide. pgfplots' width only sizes the axis box(es), the labels come on top and roughly the
    same regardless of #1. The picture is therefore typeset once with #1 = width/n (a good first guess, since
    n subplots that size would come out about width wide if there were no labels) to measure the excess, and
    then again with #1 corrected by (width - measured) / n, such that the n subplots together are exactly
    width wide. n=1 (a single plot, or a groupplot stacked in one column) needs no division.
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
    """ The colours and the picture with the width of the size. """
    return [*_pgf_header(out_path), *_pgf_group(picture, cfg["width"]), ""]


def _pgf_size(size: str):
    if size not in PGF_SIZES:
        raise ValueError(f"unknown size {size!r}, choose one of {list(PGF_SIZES)}")

    return PGF_SIZES[size]


def write_pgf_plot(curves: dict[str, str] | list[str], out_path: str, size: str = "full", xlabel: str = r"$p$", ylabel: str = r"$p_l$", log: bool = True, line: bool = True):
    """
    Writes a pgfplots figure (error bars, one colour per curve, legend) of csv files written by
    write_scan_csv. The axes are logarithmic (scan plot) or linear (detail plot, zoomed in around the
    threshold). The tex file is meant to be \\input into a document, which needs
        \\usepackage{pgfplots}
        \\pgfplotsset{compat=1.17}
    in its preamble. The csv files are referenced by the paths given, i.e. they have to be valid relative
    to the document that includes the figure.

    PARAMETERS
        curves (dict[str, str] | list[str]): either {legend label: csv path} or a list of csv paths of the
            form ..._d{d}.csv (as written by write_scan_csv without methods), which are sorted by d and
            labelled "$d = {d}$"
        out_path (str): the tex file to write
        size (str): key of PGF_SIZES, "full" for the text width of an A4 page (\\textwidth), "column" for
            the width of a column of a two column paper (\\columnwidth), "presentation" for the text width of
            a slide (\\textwidth) with larger labels, ticks and legend
        xlabel (str): label of the x-axis
        ylabel (str): label of the y-axis
        log (bool): logarithmic axes if True, linear axes if False
        line (bool): connect the points of a curve by a line if True, only markers if False
    RETURNS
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


def _pgf_params_legend(cfg: dict, params: dict | None, mark: float | None, name: str):
    """
    The fit parameters {"pT": (value, error), "nu": (value, error)} (as returned by e.g. fit_curves, popt[-2] and
    popt[-1] with their errors) as the top of the legend of the axis name, the threshold with the dashed line of
    the mark if there is one. Either key may be absent. The parameters are wider than the entries of the
    distances, so instead of one wide legend (which would cover the data) they are a framed box of their own at
    the top left, with the legend of the distances as a second box right below it.

    RETURNS
        legend_style (list[str] | None): the legend lines of the axis options, None (the default legend) if
            params is None
        axis_lines (list[str]): the box of the parameters, inside the axis (before its legend is placed)
        after_lines (list[str]): the dashed line in front of the threshold, after the axis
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


def _pgf_inset_picture(cfg: dict, curves: dict[str, str], inset: dict[str, str], xlabel: str, ylabel: str, line: bool, mark: float | None, mark_error: float | None, name: str = "main", params: dict | None = None):
    """
    The axis of a scan plot (logarithmic, name=name, so a second such picture in the same tikzpicture does not
    clash) with the axis of its detail plot (linear) as a miniature in its bottom right corner, i.e. the body of
    write_pgf_inset_plot without the colours and the width fitting, so it can also be used as one of the two
    panels of write_pgf_double_inset_plot.
    """
    xs, ys = _pgf_read(curves)
    index = _pgf_index(curves)

    main_mark_lines = []
    if mark is not None:
        if not min(xs) <= mark <= max(xs):
            raise ValueError(f"mark={mark} is outside the range [{min(xs)}, {max(xs)}] of the plot")
        # the anchor y has to lie within each axis' own plotted range (see _pgf_mark), which differs between
        # the logarithmic main axis and the linear inset, so the two axes need their own mark lines
        main_mark_lines = _pgf_mark(mark, mark_error, y=max(ys))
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
        *_pgf_inset_axis(cfg, inset, index, line, mark, mark_error, f"{name}.south east"),
    ]


def _pgf_inset_axis(cfg: dict, inset: dict[str, str], index: dict[str, int], line: bool, mark: float | None, mark_error: float | None, at: str):
    """
    The axis of a detail plot (linear, no labels, no legend) as a miniature with its bottom right corner at the
    node anchor at (e.g. the south east of the scan plot it belongs to), the colours of the distances continuing
    index (those of the scan plot).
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
        inset_mark_lines = _pgf_mark(mark, mark_error, y=max(inset_ys))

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


def write_pgf_inset_plot(curves: dict[str, str] | list[str], inset: dict[str, str] | list[str], out_path: str, size: str = "full", xlabel: str = r"$p$", ylabel: str = r"$p_l$", line: bool = True, mark: float | None = None, mark_error: float | None = None, params: dict | None = None):
    """
    Writes a pgfplots figure of the scan plot (logarithmic axes, as write_pgf_plot) with the detail plot
    (linear axes, as write_pgf_plot with log=False) as a miniature in its bottom right corner. The miniature
    has no axis labels and no legend, the colour of a distance is the same in both plots. See write_pgf_plot for
    the requirements of the document and the csv files.

    PARAMETERS
        curves (dict[str, str] | list[str]): the csv files of the plot, {legend label: csv path} or a list of
            csv paths of the form ..._d{d}.csv
        inset (dict[str, str] | list[str]): the csv files of the miniature, same format. These can be the
            files of curves or, e.g., the data zoomed in around the threshold
        out_path (str): the tex file to write
        size (str): key of PGF_SIZES
        xlabel (str): label of the x-axis
        ylabel (str): label of the y-axis
        line (bool): connect the points of a curve by a line if True, only markers if False
        mark (float | None): probability to mark by a dashed vertical line in the plot and in the miniature,
            e.g. the threshold. Has to lie within the data of both. If None and mark_error is also None, the
            mark embedded in curves or (failing that) inset by write_scan_csv/write_collapse_csv is used
            instead, if there is one.
        mark_error (float | None): uncertainty of mark, drawn as a shaded vertical band from mark - mark_error
            to mark + mark_error around the line (e.g. the threshold with its fit error, see
            threshold_plot_detail)
        params (dict | None): fit parameters {"pT": (value, error), "nu": (value, error)} shown as the first
            top left of the plot, in a box above the legend of the distances (see _pgf_params_legend), the
            threshold with the dashed line of mark. None for no such entries
    RETURNS
        out_path (str): the written tex file
    """
    cfg = _pgf_size(size)
    if mark is None and mark_error is None:
        mark, mark_error = _pgf_mark_of(curves)
        if mark is None:
            mark, mark_error = _pgf_mark_of(inset)

    curves = _pgf_curves(curves)
    inset = _pgf_curves(inset)

    picture = _pgf_inset_picture(cfg, curves, inset, xlabel, ylabel, line, mark, mark_error, params=params)

    with open(out_path, "w") as file:
        file.write("\n".join(_pgf_wrap(picture, cfg, out_path)))

    return out_path


def write_pgf_double_inset_plot(panels: list[dict], out_path: str, size: str = "full", xlabel: str = r"$p$", ylabel: str = r"$p_l$", line: bool = True):
    """
    Writes a pgfplots figure with two panels, each an inset plot as write_pgf_inset_plot (a scan plot with its
    detail plot as a miniature in its bottom right corner).

    PARAMETERS
        panels (list[dict]): exactly two dicts, one per panel, each with the keys
            "curves" (dict[str, str] | list[str]): the csv files of the panel's plot, as write_pgf_inset_plot
            "inset" (dict[str, str] | list[str]): the csv files of the panel's miniature, as write_pgf_inset_plot
            "mark" (float | None): optional, as write_pgf_inset_plot. If absent, the mark embedded in "curves"
                or (failing that) "inset" by write_scan_csv/write_collapse_csv is used instead, if there is one.
            "mark_error" (float | None): optional, as write_pgf_inset_plot
            "params" (dict | None): optional, as write_pgf_inset_plot
        out_path (str): the tex file to write
        size (str): key of PGF_DOUBLE_PANELS: "full" puts the panels next to each other over the text width of
            an A4 page, "column" under each other in the width of a column of a two column paper, "presentation"
            next to each other on a slide
        xlabel (str): label of the x-axis of both panels
        ylabel (str): label of the y-axis of both panels
        line (bool): connect the points of a curve by a line if True, only markers if False
    RETURNS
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
        mark, mark_error = panel.get("mark"), panel.get("mark_error")
        if mark is None and mark_error is None:
            mark, mark_error = _pgf_mark_of(panel["curves"])
            if mark is None:
                mark, mark_error = _pgf_mark_of(panel["inset"])
        return mark, mark_error

    pictures = [
        _pgf_inset_picture(cfg, _pgf_curves(panel["curves"]), _pgf_curves(panel["inset"]), xlabel, ylabel, line,
                            *panel_mark(panel), params=panel.get("params"))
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


def write_collapse_csv(collapse: dict, path_prefix: str, mark: float | None = None, mark_error: float | None = None):
    """
    Writes the collapsed plot of threshold_plot_detail to csv files: one file per distance with the columns
    x, pf (the points) and one with the columns x, y (the fitted curve).

    PARAMETERS
        collapse (dict): data["collapse"] of threshold_plot_detail
        path_prefix (str): the files are named {path_prefix}_d{d}.csv and {path_prefix}_fit.csv, the mark file
            (if any) {path_prefix}_mark.csv
        mark (float | None): value to persist alongside the curves, e.g. a fitted threshold, see write_mark_csv
        mark_error (float | None): its uncertainty, only allowed together with mark
    RETURNS
        collapse (dict): {"curves": {legend label: csv path}, "fit": csv path, "params": {name: (value, error)},
            "mark": path of the mark file, or None if mark is None} as needed by write_pgf_collapse_plot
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


def _pgf_read_pairs(path: str, columns: list[str]):
    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != columns:
            raise ValueError(f"{path} is not a write_collapse_csv file, header is {reader.fieldnames}")
        return [(float(row[columns[0]]), float(row[columns[1]])) for row in reader]


def write_pgf_collapse_plot(curves: dict[str, str] | list[str], collapse: dict, out_path: str, size: str = "full", xlabel: str = r"$p$", ylabel: str = r"$p_l$", collapse_xlabel: str = r"$(p - p_t)\,d^{1/\nu}$", line: bool = True, log: bool = False, mark: float | None = None, mark_error: float | None = None, inset: dict[str, str] | list[str] | None = None, label_pos: str = "south east", xticks: list[float] | None = None):
    """
    Writes a pgfplots figure with two panels: the left/top one is curves (linear axes by default, as the
    "Landscape plot" of threshold_plot_detail; the data curves is built from is by nature the same zoomed-in,
    narrow-range data used for the threshold fit, not a full multi-decade scan, so linear axes suit it best) and
    the right/bottom one is the collapsed plot of threshold_plot_detail (the failure rate of all distances over
    (p - p_t) d^(1/nu), which lie on the fitted curve). The points of a distance have the same colour in both
    panels. The collapsed plot only shows the fit and its parameters, as a boxed label at the bottom right. See
    write_pgf_plot for the requirements of the document and the csv files.

    PARAMETERS
        curves (dict[str, str] | list[str]): the csv files of the left/top plot, {legend label: csv path} or a
            list of csv paths of the form ..._d{d}.csv
        collapse (dict): the csv files of the collapsed plot, as returned by write_collapse_csv
        out_path (str): the tex file to write
        size (str): key of PGF_PANELS: "full" puts the panels next to each other over the text width of an A4
            page, "column" under each other in the width of a column of a two column paper, "presentation"
            next to each other on a slide
        xlabel (str): label of the x-axis of the left/top plot
        ylabel (str): label of the y-axis of both plots
        collapse_xlabel (str): label of the x-axis of the collapsed plot
        line (bool): connect the points of a curve of the left/top plot by a line if True, only markers if False
        log (bool): logarithmic axes for the left/top plot if True, linear (the default) if False; use True for
            a genuine multi-decade scan instead of the usual near-threshold data
        mark (float | None): probability to mark by a dashed vertical line in the left/top panel, e.g. the
            threshold (the collapsed panel needs no mark, since collapsing already centers it at x=0). If None
            and mark_error is also None, the mark embedded in curves or (failing that) collapse by
            write_scan_csv/write_collapse_csv is used instead, if there is one.
        mark_error (float | None): uncertainty of mark, drawn as a shaded band, see write_pgf_inset_plot
        inset (dict[str, str] | list[str] | None): the csv files of a miniature (linear axes) in the bottom right
            corner of the left/top plot, as write_pgf_inset_plot, None for no miniature. See
            write_pgf_inset_collapse_plot
        label_pos (str): corner of the collapsed plot for the boxed label of the fit, a key of PGF_LABEL_POS
            ("south east", the default, "north west", ...), e.g. to move it out of the way of the data
        xticks (list[float] | None): positions of the x ticks of the left/top plot, None for pgfplots' automatic
            ones (which depend on the width of the document, and can get crowded in a wide one)
    RETURNS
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
    inset_lines = [] if inset is None else _pgf_inset_axis(cfg, _pgf_curves(inset), index, line, mark, mark_error, "group c1r1.south east")

    mark_lines = []
    if mark is not None:
        if not min(xs) <= mark <= max(xs):
            raise ValueError(f"mark={mark} is outside the range [{min(xs)}, {max(xs)}] of the plot")
        mark_lines = _pgf_mark(mark, mark_error, y=max(ys))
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


def write_pgf_inset_collapse_plot(curves: dict[str, str] | list[str], inset: dict[str, str] | list[str], collapse: dict, out_path: str, size: str = "full", xlabel: str = r"$p$", ylabel: str = r"$p_l$", collapse_xlabel: str = r"$(p - p_t)\,d^{1/\nu}$", line: bool = True, mark: float | None = None, mark_error: float | None = None):
    """
    Writes a pgfplots figure with two panels: the left/top one is the scan plot (logarithmic axes) with the
    detail plot (linear axes) as a miniature in its bottom right corner, as write_pgf_inset_plot, and the
    right/bottom one is the collapsed plot, as write_pgf_collapse_plot. The document needs
    \\usepgfplotslibrary{groupplots}, see write_pgf_collapse_plot.

    PARAMETERS
        curves (dict[str, str] | list[str]): the csv files of the scan plot, as write_pgf_inset_plot
        inset (dict[str, str] | list[str]): the csv files of the miniature, as write_pgf_inset_plot
        collapse (dict): the csv files of the collapsed plot, as returned by write_collapse_csv
        out_path (str): the tex file to write
        size (str): key of PGF_PANELS, see write_pgf_collapse_plot
        xlabel (str): label of the x-axis of the scan plot
        ylabel (str): label of the y-axis of both plots
        collapse_xlabel (str): label of the x-axis of the collapsed plot
        line (bool): connect the points of a curve by a line if True, only markers if False
        mark (float | None): probability to mark by a dashed vertical line in the scan plot and in the
            miniature, e.g. the threshold. Has to lie within the data of both. If None and mark_error is also
            None, the mark embedded in curves, inset or collapse is used instead, if there is one.
        mark_error (float | None): uncertainty of mark, drawn as a shaded band, see write_pgf_inset_plot
    RETURNS
        out_path (str): the written tex file
    """
    return write_pgf_collapse_plot(curves, collapse, out_path, size=size, xlabel=xlabel, ylabel=ylabel, collapse_xlabel=collapse_xlabel,
                                   line=line, log=True, mark=mark, mark_error=mark_error, inset=inset)
