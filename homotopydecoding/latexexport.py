"""
LaTeX rendering of the Objects, Morphisms and Grids of the package (render_latex) and the export_* functions writing and
compiling them as standalone diagrams.
"""
import contextlib
import inspect
import os
import subprocess
from functools import singledispatch
from pathlib import Path
from typing import Iterable
import sympy
from sympy.physics.quantum import TensorProduct
from sympy.physics.quantum.tensorproduct import tensor_product_simp
from .category.symbols import SymbolicObject, SymbolicMorphism, MatrixMorphism
from .category.laurentring import LaurentRing, LaurentRingMorphism
from .category.vectorspacef2 import VectorSpaceF2, VectorSpaceMorphismF2
from .category.chaincomplex import ChainComplex, ChainMorphism
from .homotopy.grid import Grid

# folders of the paper's notation.tex and of the exported diagrams, from environment variables set by the callers,
# falling back to the current working directory
PAPER_GENERAL = Path(os.environ["HOMOTOPYDECODING_PAPER_GENERAL"]) if "HOMOTOPYDECODING_PAPER_GENERAL" in os.environ \
    else Path.cwd() / "script" / "general"
DIAGRAMS_DIR = Path(os.environ["HOMOTOPYDECODING_DIAGRAMS_DIR"]) if "HOMOTOPYDECODING_DIAGRAMS_DIR" in os.environ \
    else Path.cwd() / "diagrams"

# standalone document and bare includable body of an exported diagram, and the build files deleted after compiling
_TEMPLATE = r"""\documentclass[tikz,border=2mm]{{standalone}}
\usepackage{{tikz}}
\usepackage{{tikz-cd}}
\usepackage{{amsmath}}
\usepackage{{amssymb}}
\usepackage{{mathtools}}
\usepackage{{xcolor}}
\usepackage{{braket}}
\usepackage{{esvect}}
{measure_macros}
\input{{{notation}}}
\begin{{document}}
{body}
\end{{document}}
"""

_INC_TEMPLATE = r"""\begingroup
{body}
\endgroup
"""

_JUNK_EXTENSIONS = (".aux", ".log", ".fls", ".fdb_latexmk", ".out")

# whether composed morphisms are joined by "\circ" or by juxtaposition; read via circ_sep() and switched per diagram
# by print_circ(), so it is not threaded through every render_latex call
PRINT_CIRC = True

# LaTeX macros growing length registers to fit lists of snippets, see grow_widths, grow_whd and grow_arrow_labels
MEASURE_MACROS_TEX = r"""\newcommand{\GrowAllWidths}[2]{%
  \foreach \gridmeasureitem in {#2} {%
    \settowidth{\gridtmp}{$\gridmeasureitem$}\ifdim\gridtmp>#1\global#1=\gridtmp\fi
  }%
}
\newcommand{\GrowAllWHD}[4]{%
  \foreach \gridmeasureitem in {#4} {%
    \settowidth{\gridtmp}{$\gridmeasureitem$}\ifdim\gridtmp>#1\global#1=\gridtmp\fi
    \settoheight{\gridtmp}{$\gridmeasureitem$}\ifdim\gridtmp>#2\global#2=\gridtmp\fi
    \settodepth{\gridtmp}{$\gridmeasureitem$}\ifdim\gridtmp>#3\global#3=\gridtmp\fi
  }%
}
\newcommand{\GrowAllArrowLabels}[3]{%
  \foreach \gridmeasureitem in {#3} {%
    \settowidth{\gridtmp}{$\gridmeasureitem$}\ifdim\gridtmp>#1\global#1=\gridtmp\fi
    \settoheight{\gridtmp}{$\gridmeasureitem$}\settodepth{\gridtmpB}{$\gridmeasureitem$}%
    \ifdim\dimexpr\gridtmp+\gridtmpB\relax>#2
      \global#2=\dimexpr\gridtmp+\gridtmpB\relax
    \fi
  }%
}"""


# separator between composed morphisms
def circ_sep() -> str:
    """
    The separator between composed morphisms, "\\circ" or a thin space, read from PRINT_CIRC at call time.

    RETURN
        sep (str): " \\circ " or "\\,"
    """
    return r" \circ " if PRINT_CIRC else r"\,"


@contextlib.contextmanager
def print_circ(enabled: bool):
    """
    Context manager overriding PRINT_CIRC inside a with block, so the export functions can switch it per diagram.

    PARAMETERS
        enabled (bool): join composed morphisms with \\circ if True, by juxtaposition if False
    """
    global PRINT_CIRC
    previous = PRINT_CIRC
    PRINT_CIRC = enabled
    try:
        yield
    finally:
        PRINT_CIRC = previous


# layout of the generated tikzcd source: rows and arrows
def join_row_cells(cells: list, sep: str = r"\&") -> str:
    """
    Joins the cells of a tikzcd/array row with one cell per line, every line after the first starting with the column
    separator. A blank first cell gets no line of its own, since an empty line would be a paragraph break inside math
    mode. Only the layout of the generated source changes, not the rendered diagram.

    PARAMETERS
        cells (list[str]): one entry per column, left to right, possibly multi-line
        sep (str): column separator, "\\&" for environments with [ampersand replacement=\\&], otherwise "&"
    RETURN
        row (str): the joined, multi-line row
    """
    lines = []
    for index, cell in enumerate(cells):
        if index == 0:
            if cell == "" and len(cells) > 1:
                continue
            lines.append(cell)
        else:
            lines.append(f"{sep} {cell}")
    return "\n".join(lines)


def indent_arrows(arrows: list) -> str:
    """
    Indents every line of every arrow command by one tab, for arrows standing on their own after the matrix rows, e.g.
    homotopy diagonals.

    PARAMETERS
        arrows (list[str]): \\arrow[...] commands, possibly multi-line (see format_arrow)
    RETURN
        text (str): the indented commands, one per line
    """
    return "\n".join(
        "\n".join(f"\t{line}" for line in arrow.split("\n"))
        for arrow in arrows
    )


def format_arrow(head: str, label: str, tail: str, indent: str = "") -> str:
    """
    Builds one tikzcd \\arrow[...] command, spreading a multi-line label (a multi-row pmatrix) over its own indented
    lines. A single-line label stays on one line.

    PARAMETERS
        head (str): everything up to the opening "{" of the label, e.g. '\\arrow[d, "{'
        label (str): the label, possibly multi-line
        tail (str): everything from the closing "}" of the label to the final "]", e.g. '}"{description}]'
        indent (str): indent of the command itself
    RETURN
        command (str): the assembled command
    """
    if "\n" not in label:
        return f"{indent}{head}{label}{tail}"
    assert tail.endswith("]")
    innerIndent = indent + "\t"
    reindentedLabel = "\n".join(f"{innerIndent}{line}" for line in label.split("\n"))
    return f"{indent}{head}\n{reindentedLabel}{tail[:-1]}\n{indent}]"


# measuring rendered sizes in LaTeX
def _texlist(items: Iterable[str]) -> str:
    # Each item is wrapped in its own {...} so pgffor's \foreach (which splits its list on
    # top-level commas) doesn't get confused by commas already inside the item, e.g. "X_{\cdot, 3}".
    """
    Comma separated list for pgffor's \\foreach, every item in braces so commas inside items, e.g. "X_{\\cdot, 3}",
    do not split it.

    PARAMETERS
        items (Iterable[str]): LaTeX snippets
    RETURN
        text (str): "{item1},{item2},..."
    """
    return ",".join("{" + item + "}" for item in items)


def grow_widths(register: str, items: Iterable[str]) -> list:
    """
    One \\GrowAllWidths call growing a width register to fit every item, see MEASURE_MACROS_TEX.

    PARAMETERS
        register (str): width register, e.g. r"\\namew"
        items (Iterable[str]): LaTeX snippets to fit
    RETURN
        lines (list[str]): the call, empty if there are no items
    """
    items = sorted(set(items))
    if not items:
        return []
    return [rf"\GrowAllWidths{{{register}}}{{{_texlist(items)}}}"]


def grow_whd(width_reg: str, height_reg: str, depth_reg: str, items: Iterable[str]) -> list:
    """
    One \\GrowAllWHD call growing width, height and depth registers to fit every item, see MEASURE_MACROS_TEX.

    PARAMETERS
        width_reg (str): width register
        height_reg (str): height register
        depth_reg (str): depth register
        items (Iterable[str]): LaTeX snippets to fit
    RETURN
        lines (list[str]): the call, empty if there are no items
    """
    items = sorted(set(items))
    if not items:
        return []
    return [rf"\GrowAllWHD{{{width_reg}}}{{{height_reg}}}{{{depth_reg}}}{{{_texlist(items)}}}"]


def grow_arrow_labels(width_reg: str, heightdepth_reg: str, items: Iterable[str]) -> list:
    """
    One \\GrowAllArrowLabels call growing a width and a height+depth register to fit every item, see
    MEASURE_MACROS_TEX.

    PARAMETERS
        width_reg (str): width register
        heightdepth_reg (str): combined height and depth register
        items (Iterable[str]): LaTeX snippets to fit
    RETURN
        lines (list[str]): the call, empty if there are no items
    """
    items = sorted(set(items))
    if not items:
        return []
    return [rf"\GrowAllArrowLabels{{{width_reg}}}{{{heightdepth_reg}}}{{{_texlist(items)}}}"]


# render_latex dispatch
@singledispatch
def render_latex(obj, **kwargs) -> str:
    """
    Renders an Object, Morphism or Grid as LaTeX, dispatching on its class via one @render_latex.register per class.
    A str is returned unchanged, for callers that built their body themselves.

    PARAMETERS
        obj: the structure to render
        kwargs: options of the class renderer, e.g. zeros for Grid
    RETURN
        latex (str): the rendering
    """
    raise TypeError(f"No LaTeX renderer registered for {type(obj).__name__}")


@render_latex.register(str)
def _(obj, **kwargs) -> str:
    """
    A string is already LaTeX.

    PARAMETERS
        obj (str): LaTeX
    RETURN
        latex (str): obj
    """
    return obj


# display simplification and rendering of symbolic morphisms
def _display_unique_nonzero(parts: tuple, attr: str):
    """
    The index of the only part of an oplus node whose source/target is nonzero, the signature of an injection or
    projection built by Morphism._injections/_projections.

    PARAMETERS
        parts (tuple[SymbolicMorphism]): the parts of the oplus node
        attr (str): "source" or "target"
    RETURN
        index (int | None): the index, None if there is not exactly one such part
    """
    indices = [k for k, part in enumerate(parts) if not getattr(part, attr).is_zero()]
    return indices[0] if len(indices) == 1 else None


def _display_fold_oplus(parts: list) -> SymbolicMorphism:
    """
    The direct sum of the parts.

    PARAMETERS
        parts (list[SymbolicMorphism]): the parts, at least one
    RETURN
        sum (SymbolicMorphism): parts[0] (+) parts[1] (+) ...
    """
    total = parts[0]
    for part in parts[1:]:
        total = total.oplus(part)
    return total


def _display_collapse_pair(f: SymbolicMorphism, g: SymbolicMorphism):
    """
    Cancels an injection or projection in f . g for display, folding the other factor into its single active slot. Done
    only for rendering, since doing it in SymbolicMorphism.times would hide the exact cancellations that make
    Perturbation._compute_sigma terminate.

    PARAMETERS
        f (SymbolicMorphism): the outer factor
        g (SymbolicMorphism): the inner factor, applied first
    RETURN
        collapsed (SymbolicMorphism | None): the simplified product, None if neither factor is an injection/projection
    """
    if f._op == "identity":
        return g
    if g._op == "identity":
        return f
    if f.is_zero() or g.is_zero():
        return SymbolicMorphism.zero(g.source, f.target)
    if f._op == "oplus" and g.target.compare(f.source):
        index = _display_unique_nonzero(f._parts, "source")
        if index is not None:
            newParts = list(f._parts)
            inner = SymbolicMorphism("compose", g.source, newParts[index].target, parts=(newParts[index], g))
            newParts[index] = _display_collapse(inner)
            return _display_fold_oplus(newParts)
    if g._op == "oplus" and f.source.compare(g.target):
        index = _display_unique_nonzero(g._parts, "target")
        if index is not None:
            newParts = list(g._parts)
            inner = SymbolicMorphism("compose", newParts[index].source, f.target, parts=(f, newParts[index]))
            newParts[index] = _display_collapse(inner)
            return _display_fold_oplus(newParts)
    return None


def _display_collapse(m: SymbolicMorphism) -> SymbolicMorphism:
    """
    Recursively folds injection/projection chains of m for display, see _display_collapse_pair. The result is never
    used for further computations.

    PARAMETERS
        m (SymbolicMorphism): the morphism
    RETURN
        collapsed (SymbolicMorphism): the display version of m
    """
    if m._op in ("atom", "identity", "zero"):
        return m
    if m._op in ("oplus", "otimes"):
        parts = [_display_collapse(p) for p in m._parts]
        total = parts[0]
        for part in parts[1:]:
            total = getattr(total, m._op)(part)
        return total
    if m._op == "sum":
        result = SymbolicMorphism.zero(m.source, m.target)
        for sign, term in m._parts:
            collapsed = _display_collapse(term)
            result = result.plus(collapsed) if sign == 1 else result.minus(collapsed)
        return result
    if m._op == "compose":
        factors = [_display_collapse(f) for f in m._parts]
        merged = True
        while merged and len(factors) > 1:
            merged = False
            for k in range(len(factors) - 1):
                candidate = _display_collapse_pair(factors[k], factors[k + 1])
                if candidate is not None:
                    factors[k:k + 2] = [candidate]
                    merged = True
                    break
        if len(factors) == 1:
            return factors[0]
        return SymbolicMorphism("compose", m.source, m.target, parts=tuple(factors))
    return m


def _symbolic_morphism_expr_latex(m: SymbolicMorphism) -> str:
    """
    Renders a display-collapsed SymbolicMorphism tree as LaTeX, recursively.

    PARAMETERS
        m (SymbolicMorphism): the morphism, see _display_collapse
    RETURN
        latex (str): the rendering
    """
    if m._op == "atom":
        return m._name
    if m._op == "identity":
        return r"\mathrm{id}"
    if m._op == "zero":
        return "0"
    if m._op == "compose":
        return circ_sep().join(_symbolic_morphism_expr_latex(f) for f in m._parts)
    if m._op == "oplus":
        return r"\, \oplus \,".join(_symbolic_morphism_expr_latex(p) for p in m._parts)
    if m._op == "otimes":
        return r" \otimes ".join(_symbolic_morphism_expr_latex(p) for p in m._parts)
    # sum
    pieces = []
    for sign, term in m._parts:
        rendered = _symbolic_morphism_expr_latex(term)
        if not pieces:
            pieces.append(rendered if sign == 1 else f"-{rendered}")
        else:
            pieces.append(f"+ {rendered}" if sign == 1 else f"- {rendered}")
    return " ".join(pieces)


# rendering the sympy entries of MatrixMorphism
def _factor_list(expr) -> list:
    """
    The composition factors of a Mul, Pow or single factor, with powers expanded into repeated factors so they can be
    matched in _add_latex.

    PARAMETERS
        expr (sympy.Expr): the product
    RETURN
        factors (list[sympy.Expr]): the factors in composition order
    """
    if isinstance(expr, sympy.Mul):
        factors = []
        for f in expr.args:
            factors.extend(_factor_list(f))
        return factors
    if isinstance(expr, sympy.Pow):
        base, exponent = expr.args
        return [base] * int(exponent)
    return [expr]


def _term_latex(coeff, factors: list) -> str:
    """
    Renders coeff times the composition of the factors.

    PARAMETERS
        coeff (sympy.Number): the coefficient
        factors (list[sympy.Expr]): the factors in composition order, the identity if empty
    RETURN
        latex (str): the rendering
    """
    term = circ_sep().join(_entry_latex(f) for f in factors) if factors else r"\mathrm{id}"
    if coeff == 1:
        return term
    if coeff == -1:
        return f"-{term}"
    return rf"{sympy.latex(coeff)} \cdot {term}"


def _common_run_len(termFactors: list, fromRight: bool) -> int:
    """
    The length of the longest run of factors shared by all terms at the front, or the back if fromRight. 0 for a single
    term, since factoring one term out is no simplification.

    PARAMETERS
        termFactors (list[list[sympy.Expr]]): the factors of every term
        fromRight (bool): compare from the back
    RETURN
        length (int): length of the shared run
    """
    if len(termFactors) < 2:
        return 0
    minLen = min(len(factors) for factors in termFactors)
    length = 0
    while length < minLen:
        index = -(length + 1) if fromRight else length
        candidates = {factors[index] for factors in termFactors}
        if len(candidates) != 1:
            break
        length += 1
    return length


def _rebuild(coeff, factors: list):
    """
    The product coeff * factors[0] * factors[1] * ...

    PARAMETERS
        coeff (sympy.Number): the coefficient
        factors (list[sympy.Expr]): the factors in composition order
    RETURN
        product (sympy.Expr): the term
    """
    product = sympy.Integer(1)
    for f in factors:
        product = product * f
    return coeff * product


def _add_latex(terms: tuple) -> str:
    """
    Renders a sum, factoring out the composition factors shared by all terms at the front and the back, e.g.
    p.a.h + p.b.c.h -> p.(a + b.c).h, recursively. Perturbation series typically have this shape, so the output gets
    much shorter.

    PARAMETERS
        terms (tuple[sympy.Expr]): the terms of the sum
    RETURN
        latex (str): the rendering
    """
    termFactors = []
    for term in terms:
        coeff, rest = term.as_coeff_Mul()
        termFactors.append((coeff, _factor_list(rest)))

    factorLists = [factors for _, factors in termFactors]
    prefixLen = _common_run_len(factorLists, fromRight=False)
    # cap the suffix search so it can never eat into the prefix already claimed above
    cappedLists = [factors[prefixLen:] for factors in factorLists]
    suffixLen = _common_run_len(cappedLists, fromRight=True)

    if prefixLen == 0 and suffixLen == 0:
        return _sum_latex(termFactors)

    prefixFactors = factorLists[0][:prefixLen]
    suffixFactors = factorLists[0][len(factorLists[0]) - suffixLen:] if suffixLen else []
    middleExpr = sum(
        (_rebuild(coeff, factors[prefixLen: len(factors) - suffixLen]) for coeff, factors in termFactors),
        sympy.Integer(0),
    )
    middleText = _entry_latex(middleExpr)
    if isinstance(middleExpr, sympy.Add):
        middleText = f"({middleText})"

    pieces = []
    if prefixFactors:
        pieces.append(circ_sep().join(_entry_latex(f) for f in prefixFactors))
    pieces.append(middleText)
    if suffixFactors:
        pieces.append(circ_sep().join(_entry_latex(f) for f in suffixFactors))
    return circ_sep().join(pieces)


def _sum_latex(termFactors: list) -> str:
    """
    Renders a sum term by term, without factoring.

    PARAMETERS
        termFactors (list[tuple]): (coeff, factors) per term
    RETURN
        latex (str): the rendering
    """
    pieces = []
    for coeff, factors in termFactors:
        text = _term_latex(coeff, factors)
        if not pieces:
            pieces.append(text)
        elif text.startswith("-"):
            pieces.append(f"- {text[1:]}")
        else:
            pieces.append(f"+ {text}")
    return " ".join(pieces)


def _entry_latex(expr) -> str:
    """
    Renders a sympy matrix entry of a MatrixMorphism, printing atom names verbatim instead of using sympy's latex
    printer, and factoring sums via _add_latex.

    PARAMETERS
        expr (sympy.Expr): the entry
    RETURN
        latex (str): the rendering
    """
    if expr == 0:
        return "0"
    if expr == 1:
        return r"\mathrm{id}"
    if isinstance(expr, sympy.Symbol):
        return str(expr)
    if isinstance(expr, TensorProduct):
        return r" \otimes ".join(_entry_latex(leg) for leg in expr.args)
    if isinstance(expr, (sympy.Mul, sympy.Pow)):
        # _to_sympy keeps factors in the codebase's circle-notation order (f0 \circ f1 \circ ...
        # \circ fn, fn applied first, matching the "compose" case above), so .args (via
        # _factor_list) is printed directly with no reordering.
        coeff, rest = expr.as_coeff_Mul()
        return _term_latex(coeff, _factor_list(rest))
    if isinstance(expr, sympy.Add):
        return _add_latex(expr.args)
    return sympy.latex(expr)


# renderers of the objects, morphisms and grids
@render_latex.register(VectorSpaceF2)
def _(obj, **kwargs) -> str:
    """
    PARAMETERS
        obj (VectorSpaceF2): the vector space
    RETURN
        latex (str): F_2^dimension
    """
    return rf"\mathbb{{F}}_2^{{{obj.dimension}}}"


@render_latex.register(VectorSpaceMorphismF2)
def _(obj, **kwargs) -> str:
    """
    PARAMETERS
        obj (VectorSpaceMorphismF2): the map
    RETURN
        latex (str): its matrix as pmatrix
    """
    rows = [" & ".join(str(int(v)) for v in row) for row in obj.morphism.toarray()]
    return r"\begin{pmatrix}" + r" \\ ".join(rows) + r"\end{pmatrix}"


@render_latex.register(LaurentRing)
def _(obj, **kwargs) -> str:
    """
    PARAMETERS
        obj (LaurentRing): the module
    RETURN
        latex (str): F_2[x^{+-1}, ...] / (x^l - 1, ...), to the power dimension
    """
    if obj.dimension == 0:
        return "0"
    if not obj.var:
        base = r"\mathbb{F}_2"
    else:
        variables = ", ".join(rf"{sympy.latex(v)}^{{\pm1}}" for v in obj.var)
        relations = ", ".join(rf"{sympy.latex(v)}^{{{l}}}-1" for v, l in zip(obj.var, obj.sizes))
        base = rf"\frac{{\mathbb{{F}}_2[{variables}]}}{{({relations})}}"
    return base if obj.dimension == 1 else rf"{base}^{{\oplus {obj.dimension}}}"


@render_latex.register(LaurentRingMorphism)
def _(obj, **kwargs) -> str:
    """
    PARAMETERS
        obj (LaurentRingMorphism): the map
    RETURN
        latex (str): its matrix of Laurent polynomials
    """
    return sympy.latex(obj.morphism, mat_str="pmatrix", mat_delim="")


@render_latex.register(SymbolicObject)
def _(obj, **kwargs) -> str:
    """
    PARAMETERS
        obj (SymbolicObject): the object
    RETURN
        latex (str): its expression with \\oplus and \\otimes
    """
    if obj._op == "atom":
        return obj._name
    if obj._op == "zero":
        return "0"
    if obj._op == "identity":
        return r"\mathbb{1}"
    joiner = r"\, \oplus \," if obj._op == "oplus" else r"\! \otimes \!"
    return joiner.join(render_latex(p) for p in obj._parts)


@render_latex.register(SymbolicMorphism)
def _(obj, **kwargs) -> str:
    """
    PARAMETERS
        obj (SymbolicMorphism): the morphism
    RETURN
        latex (str): its display-collapsed expression, see _display_collapse
    """
    return _symbolic_morphism_expr_latex(_display_collapse(obj))


@render_latex.register(MatrixMorphism)
def _(obj, **kwargs) -> str:
    """
    Renders the block matrix without the rows and columns of zero objects, which Grid pads in for unpopulated rows. A
    matrix with several rows gets one row per line.

    PARAMETERS
        obj (MatrixMorphism): the morphism
    RETURN
        latex (str): a single entry or a pmatrix
    """
    rowIndices = [i for i, part in enumerate(obj.targetParts) if not part.is_zero()]
    colIndices = [j for j, part in enumerate(obj.sourceParts) if not part.is_zero()]
    if not rowIndices or not colIndices:
        return "0"
    if len(rowIndices) == 1 and len(colIndices) == 1:
        return _entry_latex(obj.matrix[rowIndices[0], colIndices[0]])
    rows = [
        " & ".join(_entry_latex(obj.matrix[i, j]) for j in colIndices)
        for i in rowIndices
    ]
    if len(rows) == 1:
        return rf"\begin{{pmatrix}} {rows[0]} \end{{pmatrix}}"
    body = "\n".join("\t" + rf"{row} \\" for row in rows[:-1]) + "\n" + "\t" + rows[-1]
    return r"\begin{pmatrix}" + "\n" + body + "\n" + r"\end{pmatrix}"


@render_latex.register(ChainComplex)
def _(obj, **kwargs) -> str:
    """
    Renders the complex as a horizontal tikzcd row, highest degree on the left, every arrow labelled with its
    differential. The column sep is measured in LaTeX to fit the widest label.

    PARAMETERS
        obj (ChainComplex): the complex
    RETURN
        latex (str): the measuring commands and the tikzcd
    """
    if not obj.chains:
        return r"\begin{tikzcd}[ampersand replacement=\&] 0 \end{tikzcd}"
    degrees = list(reversed(range(len(obj.chains))))
    labels = [render_latex(obj.differential(degree)) for degree in degrees[1:]]

    cells = []
    for index, degree in enumerate(degrees):
        lines = [render_latex(obj.chains[degree])]
        if index < len(degrees) - 1:
            lines.append(format_arrow('\\arrow[r, "{', labels[index], '}"]', indent="\t"))
        cells.append("\n".join(lines))
    row = join_row_cells(cells)

    measure = [
        r"\ifdefined\arrowlabelw\else\newlength{\arrowlabelw}\fi\setlength{\arrowlabelw}{2em}",
        r"\ifdefined\gridtmp\else\newlength{\gridtmp}\fi",
    ]
    for label in sorted(set(labels)):
        measure.append(
            rf"\settowidth{{\gridtmp}}{{${label}$}}\ifdim\gridtmp>\arrowlabelw\setlength{{\arrowlabelw}}{{\gridtmp}}\fi"
        )

    measure.append(r"\addtolength{\arrowlabelw}{1em}")

    return (
        "\n".join(measure) + "\n"
        + r"\begin{tikzcd}[ampersand replacement=\&, column sep=\the\arrowlabelw]" + "\n"
        + row + "\n" + r"\end{tikzcd}"
    )


@render_latex.register(ChainMorphism)
def _(obj, **kwargs) -> str:
    """
    Renders the source complex above the target complex, with vertical arrows f_i and horizontal arrows d_i, labelled
    by symbols only.

    PARAMETERS
        obj (ChainMorphism): the chain map
    RETURN
        latex (str): the tikzcd
    """
    length = max(len(obj.source.chains), len(obj.target.chains))
    degrees = list(reversed(range(length)))

    def row(complex, withVerticals=False):
        """
        One row of the diagram, optionally with the vertical arrows f_i.
        """
        cells = []
        for idx, degree in enumerate(degrees):
            lines = [render_latex(complex.chain(degree))]
            if withVerticals:
                lines.append("\t" + rf'\arrow[d, "f_{{{degree}}}"]')
            if idx < len(degrees) - 1:
                lines.append("\t" + rf'\arrow[r, "d_{{{degree}}}"]')
            cells.append("\n".join(lines))
        # bare "&", not "\&" - this tikzcd (unlike ChainComplex's own rendering) doesn't declare
        # "[ampersand replacement=\&]"
        return join_row_cells(cells, sep="&")

    top = row(obj.source, withVerticals=True)
    bottom = row(obj.target)
    return r"\begin{tikzcd}[row sep=4em]" + "\n" + top + r" \\" + "\n" + bottom + "\n" + r"\end{tikzcd}"


@render_latex.register(Grid)
def _(obj, zeros: int = 1, **kwargs) -> str:
    """
    Renders the grid as tikzcd with x increasing to the left and y downward, so d0 and d1 point right and down. zeros
    sets how much zero padding is drawn in light gray, and all cells and arrow seps are measured in LaTeX to fit the
    largest node and label.

    PARAMETERS
        obj (Grid): the grid
        zeros (int): 0 only the entries of the grid, 1 padded to the smallest height-n cone containing them (dropping
            total degrees without entries), 2 padded to the full height-3 cone
    RETURN
        latex (str): the measuring commands and the tikzcd
    """
    if not obj.grid:
        return r"\begin{tikzcd}[ampersand replacement=\&]" + "\n" + r"\end{tikzcd}"

    if zeros == 0:
        minY, maxY = min(y for (_, y) in obj.grid), max(y for (_, y) in obj.grid)
        globalMinX, globalMaxX = min(x for (x, _) in obj.grid), max(x for (x, _) in obj.grid)

        def shown(x, y):
            """
            Whether position (x, y) is drawn, i.e. an entry of the grid.
            """
            return (x, y) in obj.grid
    else:
        s0 = min(x + y for (x, y) in obj.grid)
        minimalN = max(max(y for (x, y) in obj.grid), max(x + y for (x, y) in obj.grid) - s0 - 1)
        n = 3 if zeros == 2 else minimalN
        minY, maxY = 0, n
        globalMinX, globalMaxX = s0 - n, s0 + n + 1
        realDegrees = {x + y for (x, y) in obj.grid}

        def x_band(y):
            """
            The x range of the cone in row y.
            """
            lo = s0 - y
            return lo, lo + n + 1

        def shown(x, y):
            """
            Whether position (x, y) is drawn, i.e. inside the cone and, for zeros=1, of a total degree with entries.
            """
            if not minY <= y <= maxY:
                return False
            if zeros != 2 and (x + y) not in realDegrees:
                return False
            lo, hi = x_band(y)
            return lo <= x <= hi

    def row_of(y):
        """
        The tikzcd row of y.
        """
        return maxY - y + 1

    def content(x, y):
        """
        The rendered object at (x, y), light gray if padded, None if not drawn.
        """
        if not shown(x, y):
            return None
        text = render_latex(obj._object_at((x, y)))
        return text if (x, y) in obj.grid else rf"\textcolor{{lightgray}}{{{text}}}"

    # Cache every cell up front: the (n+2)-wide band per row is sized to fit the tallest row
    # (max(y)), so a grid whose real total-degree span is narrower than that - e.g. a height-1
    # cone, whose two objects per row sit only 1 apart - leaves whole x-columns with no content
    # in *any* row. Rendering those as ordinary blank tikzcd columns still costs a column-sep
    # gap for nothing, so such columns are dropped below rather than rendered.
    allXs = range(globalMaxX, globalMinX - 1, -1)
    allYs = range(maxY, minY - 1, -1)
    contentAt = {(x, y): content(x, y) for x in allXs for y in allYs}
    activeXs = [x for x in allXs if any(contentAt[(x, y)] is not None for y in allYs)]
    colIndex = {x: i + 1 for i, x in enumerate(activeXs)}

    def col_of(x):
        """
        The tikzcd column of x.
        """
        return colIndex[x]

    def sized(text):
        """
        text in a box of the size of the largest cell.
        """
        return (
            rf"\mathmakebox[\gridcellw][c]{{"
            rf"\rule[-\gridcelld]{{0pt}}{{\dimexpr\gridcellh+\gridcelld\relax}}{text}}}"
        )

    arrowLabels = set()

    def cell(x, y):
        """
        The sized content of a cell followed by its outgoing d0, d1, d2, d3 arrows. Padded and zero arrows are gray lines
        without label, the others are coloured and labelled.
        """
        text = contentAt[(x, y)]
        if text is None:
            return ""
        lines = [sized(text)]
        key = (x, y)
        keyPadded = key not in obj.grid
        r, c = row_of(y), col_of(x)
        for index, target in enumerate(obj.d_indices(key)):
            tx, ty = target
            if not shown(tx, ty):
                continue
            targetPadded = target not in obj.grid
            tr, tc = row_of(ty), col_of(tx)
            if keyPadded or targetPadded:
                if (abs(r - tr) == 1 and abs(c - tc) == 0) or (abs(r - tr) == 0 and abs(c - tc) == 1):
                    lines.append("\t" + rf'\arrow[-, draw=lightgray, from={r}-{c}, to={tr}-{tc}]')
            else:
                morphism = obj._morphism_at(key, index)
                if morphism.is_zero():
                    if abs(r - tr) == 1 and abs(c - tc) == 0:
                        lines.append("\t" + rf'\arrow[-, draw=lightgray, from={r}-{c}, to={tr}-{tc}]')
                    elif abs(r - tr) == 0 and abs(c - tc) == 1:
                        lines.append("\t" + rf'\arrow[-, draw=lightgray, from={r}-{c}, to={tr}-{tc}]')
                    else:
                        continue
                else:
                    label = render_latex(morphism)
                    arrowLabels.add(label)
                    head = '\\arrow["{'
                    if abs(r - tr) == 1 and abs(c - tc) == 0:
                        lines.append(format_arrow(head, label, f'}}", from={r}-{c}, to={tr}-{tc}, color=orange]', indent="\t"))
                    elif abs(r - tr) == 0 and abs(c - tc) == 1:
                        lines.append(format_arrow(head, label, f'}}", from={r}-{c}, to={tr}-{tc}, color=blue]', indent="\t"))
                    elif abs(r - tr) == 2 and abs(c - tc) == 1:
                        lines.append(format_arrow(head, label, f'}}"{{description, pos=1/4}}, from={r}-{c}, to={tr}-{tc}, color=pink]', indent="\t"))
                    elif abs(r - tr) == 3 and abs(c - tc) == 2:
                        lines.append(format_arrow(head, label, f'}}"{{description, pos=3/4}}, from={r}-{c}, to={tr}-{tc}, color=green!60!black]', indent="\t"))
        return "\n".join(lines)

    body = " \\\\\n".join(
        join_row_cells([cell(x, y) for x in activeXs])
        for y in allYs
    )
    # Node boxes (\gridcellw/h/d) keep every cell the same size so the grid stays evenly
    # spaced; \arrowlabelw/ht additionally grow column/row sep to fit the single biggest
    # arrow label, so a wide/tall morphism entry doesn't overlap the nodes on either side of
    # its arrow - both measured in LaTeX itself via \settowidth/\settoheight/\settodepth,
    # since Python has no way to know rendered sizes.
    cellTexts = sorted({text for text in contentAt.values() if text is not None})

    # \newlength allocates a *global* register and errors ("already defined") if the name
    # already exists, so guard each allocation - these blocks repeat once per diagram, but
    # only the first occurrence should actually allocate; later ones just reuse the register
    # (each diagram is wrapped in \begingroup/\endgroup, so the \setlength resets below are
    # still local to that diagram).
    measure = [
        r"\ifdefined\gridcellw\else\newlength{\gridcellw}\fi\setlength{\gridcellw}{0pt}",
        r"\ifdefined\gridcellh\else\newlength{\gridcellh}\fi\setlength{\gridcellh}{0pt}",
        r"\ifdefined\gridcelld\else\newlength{\gridcelld}\fi\setlength{\gridcelld}{0pt}",
        r"\ifdefined\arrowlabelw\else\newlength{\arrowlabelw}\fi\setlength{\arrowlabelw}{2em}",
        r"\ifdefined\arrowlabelht\else\newlength{\arrowlabelht}\fi\setlength{\arrowlabelht}{2em}",
        r"\ifdefined\gridtmp\else\newlength{\gridtmp}\fi",
        r"\ifdefined\gridtmpB\else\newlength{\gridtmpB}\fi",
    ]
    measure.extend(grow_whd(r"\gridcellw", r"\gridcellh", r"\gridcelld", cellTexts))
    measure.extend(grow_arrow_labels(r"\arrowlabelw", r"\arrowlabelht", arrowLabels))

    measure.append(r"\addtolength{\arrowlabelw}{1em}\addtolength{\arrowlabelht}{1em}")

    return (
        "\n".join(measure) + "\n"
        + r"\begin{tikzcd}[ampersand replacement=\&, "
        + r"column sep=\the\arrowlabelw, row sep=\the\dimexpr2\arrowlabelht\relax]" + "\n"
        + body + "\n" + r"\end{tikzcd}"
    )


# writing and compiling diagrams
def export_diagram(diagram, name: str, compile: bool = True, printCirc: bool = True, zeros: int = 1,
                    diagrams_dir: Path = None, paper_general: Path = None) -> Path:
    """
    Writes the rendering of a diagram as a standalone document {name}.tex (with the notation.tex macros of the paper)
    and its bare body as {name}.inc.tex for insert_diagrams.py, and compiles the former with latexmk. packages.tex is
    not reused, since geometry/hyperref break the cropping of standalone.

    PARAMETERS
        diagram: anything with a render_latex registration, or a str body
        name (str): file name stem
        compile (bool): compile to PDF and delete the build files if True
        printCirc (bool): join composed morphisms with \\circ if True, by juxtaposition if False
        zeros (int): forwarded to render_latex, only read by Grid
        diagrams_dir (Path | None): output folder, DIAGRAMS_DIR if None
        paper_general (Path | None): folder of notation.tex, PAPER_GENERAL if None
    RETURN
        path (Path): the compiled .pdf if compile, otherwise the .tex
    """
    with print_circ(printCirc):
        body = render_latex(diagram, zeros=zeros)

    dd = diagrams_dir or DIAGRAMS_DIR
    pg = paper_general or PAPER_GENERAL

    dd.mkdir(exist_ok=True)
    tex_path = dd / f"{name}.tex"
    tex_path.write_text(_TEMPLATE.format(
        notation=pg / "notation.tex",
        measure_macros=MEASURE_MACROS_TEX,
        body=body,
    ))

    inc_path = dd / f"{name}.inc.tex"
    inc_path.write_text(_INC_TEMPLATE.format(body=body))

    if not compile:
        return tex_path

    result = subprocess.run(
        ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-cd", tex_path.name],
        cwd=dd,
        capture_output=True,
        text=True,
    )

    log_path = tex_path.with_suffix(".log")
    if result.returncode != 0:
        log_tail = ""
        if log_path.exists():
            log_tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
        raise RuntimeError(f"latexmk failed on {tex_path.name}:\n{log_tail}")

    for ext in _JUNK_EXTENSIONS:
        junk = tex_path.with_suffix(ext)
        if junk.exists():
            junk.unlink()

    return tex_path.with_suffix(".pdf")


def export_chaincomplex(chainComplex, name: str, compile: bool = True, printCirc: bool = True) -> Path:
    """
    export_diagram for a chain complex, a single row of chains connected by their differentials.

    PARAMETERS
        chainComplex (ChainComplex): the chain complex
        name (str): file name stem
        compile (bool): compile to PDF if True
        printCirc (bool): see export_diagram
    RETURN
        path (Path): the compiled .pdf if compile, otherwise the .tex
    """
    return export_diagram(chainComplex, name, compile=compile, printCirc=printCirc)


def export_chaincomplexmorphism(chainMorphism, name: str, compile: bool = True, printCirc: bool = True) -> Path:
    """
    export_diagram for a chain map, the source chains above the target chains with the f_i in between.

    PARAMETERS
        chainMorphism (ChainMorphism): the chain map
        name (str): file name stem
        compile (bool): compile to PDF if True
        printCirc (bool): see export_diagram
    RETURN
        path (Path): the compiled .pdf if compile, otherwise the .tex
    """
    return export_diagram(chainMorphism, name, compile=compile, printCirc=printCirc)


def export_grid(grid, name: str, zeros: int = 1, compile: bool = True, printCirc: bool = True) -> Path:
    """
    export_diagram for a grid, kept for symmetry with the other export functions.

    PARAMETERS
        grid (Grid): the grid
        name (str): file name stem
        zeros (int): zero padding, 0 none, 1 smallest cone, 2 full height-3 cone, see the Grid renderer
        compile (bool): compile to PDF if True
        printCirc (bool): see export_diagram
    RETURN
        path (Path): the compiled .pdf if compile, otherwise the .tex
    """
    return export_diagram(grid, name, compile=compile, printCirc=printCirc, zeros=zeros)


# diagrams of homotopy sections and homotopy equivalences
def _degree_columns(length: int) -> tuple[list, dict]:
    """
    The column layout of the stacked homotopy diagrams, highest degree on the left.

    PARAMETERS
        length (int): number of degrees
    RETURN
        degrees (list[int]): degrees, highest first
        colOf (dict[int, int]): degree -> 1-indexed tikzcd column
    """
    degrees = list(reversed(range(length)))
    return degrees, {degree: index + 1 for index, degree in enumerate(degrees)}


def _chain_row(complex, degrees: list, vMorphism=None) -> str:
    """
    One tikzcd row of a complex, every cell followed by its differential arrow labelled with the matrix, and with
    vertical arrows of vMorphism if given. Cells are joined with "\\&", since the pmatrix labels contain bare "&".

    PARAMETERS
        complex (ChainComplex): the complex
        degrees (list[int]): degrees, highest first
        vMorphism (ChainMorphism | None): chain map out of complex drawn downward, None for none
    RETURN
        row (str): the row
    """
    cells = []
    for index, degree in enumerate(degrees):
        lines = [render_latex(complex.chain(degree))]
        if vMorphism is not None:
            vLabel = render_latex(vMorphism.morphism(degree))
            lines.append(format_arrow('\\arrow[d, "{', vLabel, '}"{description}]', indent="\t"))
        if index < len(degrees) - 1:
            label = render_latex(complex.differential(degrees[index + 1]))
            lines.append(format_arrow('\\arrow[r, "{', label, '}"]', indent="\t"))
        cells.append("\n".join(lines))
    return join_row_cells(cells)


def _homotopy_diagonals(homotopy: list, colOf: dict, rowFrom: int, rowTo: int) -> list:
    """
    Dashed arrows h_i: X_i -> X_{i+1} from row rowFrom to row rowTo, one column to the left, labelled with the matrix
    a quarter of the way along.

    PARAMETERS
        homotopy (list[Morphism]): the homotopy maps
        colOf (dict[int, int]): degree -> column, see _degree_columns
        rowFrom (int): tikzcd row of the source copy of X
        rowTo (int): tikzcd row of the target copy of X
    RETURN
        arrows (list[str]): one \\arrow[...] per homotopy map
    """
    arrows = []
    for i in range(len(homotopy)):
        colFrom, colTo = colOf.get(i), colOf.get(i + 1)
        if colFrom is None or colTo is None:
            continue
        label = render_latex(homotopy[i])
        arrows.append(
            format_arrow(
                '\\arrow["{',
                label,
                f'}}"{{description, pos=0.25}}, dashed, from={rowFrom}-{colFrom}, to={rowTo}-{colTo}]',
            )
        )
    return arrows


def _measure_arrow_labels(labels: list) -> list:
    """
    The LaTeX commands growing column sep and row sep (at least 2em) to fit the widest and tallest label, since every
    arrow of the homotopy diagrams carries a matrix.

    PARAMETERS
        labels (list[str]): the arrow labels
    RETURN
        measure (list[str]): the commands
    """
    measure = [
        r"\ifdefined\arrowlabelw\else\newlength{\arrowlabelw}\fi\setlength{\arrowlabelw}{2em}",
        r"\ifdefined\arrowlabelht\else\newlength{\arrowlabelht}\fi\setlength{\arrowlabelht}{2em}",
        r"\ifdefined\gridtmp\else\newlength{\gridtmp}\fi",
        r"\ifdefined\gridtmpB\else\newlength{\gridtmpB}\fi",
    ]
    measure.extend(grow_arrow_labels(r"\arrowlabelw", r"\arrowlabelht", labels))
    measure.append(r"\addtolength{\arrowlabelw}{1em}\addtolength{\arrowlabelht}{1em}")
    return measure


def export_homotopysection(hsr, name: str, compile: bool = True, printCirc: bool = True) -> Path:
    """
    export_diagram for homotopy section data A -f-> B -g-> A, drawn as the rows A, B, A with the homotopy as dashed
    diagonals from the first to the second copy of A. Every arrow is labelled with its matrix.

    PARAMETERS
        hsr (HomotopySectionRetraction): the homotopy section data
        name (str): file name stem
        compile (bool): compile to PDF if True
        printCirc (bool): see export_diagram
    RETURN
        path (Path): the compiled .pdf if compile, otherwise the .tex
    """
    A, B = hsr.section.source, hsr.section.target
    length = max(len(A.chains), len(B.chains))
    degrees, colOf = _degree_columns(length)

    with print_circ(printCirc):
        rows = [
            _chain_row(A, degrees, vMorphism=hsr.section),
            _chain_row(B, degrees, vMorphism=hsr.retraction),
            _chain_row(A, degrees),
        ]
        diagonals = _homotopy_diagonals(hsr.homotopy, colOf, rowFrom=1, rowTo=3)
        labels = (
            [render_latex(A.differential(d)) for d in degrees[1:]]
            + [render_latex(B.differential(d)) for d in degrees[1:]]
            + [render_latex(hsr.section.morphism(d)) for d in degrees]
            + [render_latex(hsr.retraction.morphism(d)) for d in degrees]
            + [render_latex(h) for h in hsr.homotopy]
        )

    measure = _measure_arrow_labels(labels)
    body = (
        "\n".join(measure) + "\n"
        + r"\begin{tikzcd}[ampersand replacement=\&, column sep=\the\arrowlabelw, row sep=\the\dimexpr2\arrowlabelht\relax]" + "\n"
        + " \\\\\n".join(rows) + "\n"
        + indent_arrows(diagonals) + "\n"
        + r"\end{tikzcd}"
    )
    return export_diagram(body, name, compile=compile, printCirc=printCirc)


def export_homotopyequivalence(equiv, name: str, compile: bool = True, printCirc: bool = True) -> Path:
    """
    export_diagram for a homotopy equivalence, drawn as the rows A, B, A, B with homotopyA from row 1 to 3 and
    homotopyB from row 2 to 4. Every arrow is labelled with its matrix.

    PARAMETERS
        equiv (HomotopyEquivalence): the homotopy equivalence
        name (str): file name stem
        compile (bool): compile to PDF if True
        printCirc (bool): see export_diagram
    RETURN
        path (Path): the compiled .pdf if compile, otherwise the .tex
    """
    A, B = equiv.morphismAB.source, equiv.morphismAB.target
    length = max(len(A.chains), len(B.chains))
    degrees, colOf = _degree_columns(length)

    with print_circ(printCirc):
        rows = [
            _chain_row(A, degrees, vMorphism=equiv.morphismAB),
            _chain_row(B, degrees, vMorphism=equiv.morphismBA),
            _chain_row(A, degrees, vMorphism=equiv.morphismAB),
            _chain_row(B, degrees),
        ]
        diagonals = (
            _homotopy_diagonals(equiv.homotopyA, colOf, rowFrom=1, rowTo=3)
            + _homotopy_diagonals(equiv.homotopyB, colOf, rowFrom=2, rowTo=4)
        )
        labels = (
            [render_latex(A.differential(d)) for d in degrees[1:]]
            + [render_latex(B.differential(d)) for d in degrees[1:]]
            + [render_latex(equiv.morphismAB.morphism(d)) for d in degrees]
            + [render_latex(equiv.morphismBA.morphism(d)) for d in degrees]
            + [render_latex(h) for h in equiv.homotopyA]
            + [render_latex(h) for h in equiv.homotopyB]
        )

    measure = _measure_arrow_labels(labels)
    body = (
        "\n".join(measure) + "\n"
        + r"\begin{tikzcd}[ampersand replacement=\&, column sep=\the\arrowlabelw, row sep=\the\dimexpr2\arrowlabelht\relax]" + "\n"
        + " \\\\\n".join(rows) + "\n"
        + indent_arrows(diagonals) + "\n"
        + r"\end{tikzcd}"
    )
    return export_diagram(body, name, compile=compile, printCirc=printCirc)


# diagrams of lists of morphisms
def export_listmorphism(
    morphisms: list, name: str, names: list = None, compile: bool = True, printCirc: bool = True
) -> Path:
    """
    export_diagram for a list of morphisms, one row "source -> target" per morphism with the arrow labelled by its
    matrix, the list reversed in place. Names and sources are boxed to common widths so all arrows start on one line.

    PARAMETERS
        morphisms (list[Morphism]): the morphisms, reversed in place
        name (str): file name stem
        names (list[str] | None): display name per morphism, prefixed as "name \\colon", None for no names
        compile (bool): compile to PDF if True
        printCirc (bool): see export_diagram
    RETURN
        path (Path): the compiled .pdf if compile, otherwise the .tex
    """
    morphisms.reverse()
    if names is not None:
        names = list(reversed(names))
    if not morphisms:
        return export_diagram(
            r"\begin{tikzcd}[ampersand replacement=\&] 0 \end{tikzcd}", name, compile=compile, printCirc=printCirc
        )

    with print_circ(printCirc):
        labels = [render_latex(m) for m in morphisms]
        sources = [render_latex(m.source) for m in morphisms]
        rowNames = names if names is not None else [None] * len(morphisms)

        def _row(m, label, sourceText, rowName):
            """
            One row: name and source boxes, the labelled arrow and the target.
            """
            if names is None:
                head = sourceText
            else:
                nameText = rf"{rowName} \colon" if rowName else ""
                nameBox = rf"\mathmakebox[\namew][l]{{{nameText}}}"
                sourceBox = rf"\mathmakebox[\sourcew][l]{{{sourceText}}}"
                head = f"{nameBox}{sourceBox}"
            firstCell = head + "\n" + format_arrow('\\arrow[r, "{', label, '}"]', indent="\t")
            return join_row_cells([firstCell, render_latex(m.target)])

        rows = " \\\\\n".join(
            _row(m, label, sourceText, rowName) for m, label, sourceText, rowName in zip(morphisms, labels, sources, rowNames)
        )

    measure = [
        r"\ifdefined\arrowlabelw\else\newlength{\arrowlabelw}\fi\setlength{\arrowlabelw}{2em}",
        r"\ifdefined\arrowlabelht\else\newlength{\arrowlabelht}\fi\setlength{\arrowlabelht}{2em}",
        r"\ifdefined\gridtmp\else\newlength{\gridtmp}\fi",
        r"\ifdefined\gridtmpB\else\newlength{\gridtmpB}\fi",
    ]
    if names is not None:
        measure.append(r"\ifdefined\namew\else\newlength{\namew}\fi\setlength{\namew}{0pt}")
        measure.append(r"\ifdefined\sourcew\else\newlength{\sourcew}\fi\setlength{\sourcew}{0pt}")
        measure.extend(grow_widths(r"\namew", (rf"{n} \colon" for n in rowNames if n)))
        measure.extend(grow_widths(r"\sourcew", sources))
    measure.extend(grow_arrow_labels(r"\arrowlabelw", r"\arrowlabelht", labels))
    measure.append(r"\addtolength{\arrowlabelw}{1em}\addtolength{\arrowlabelht}{1em}")

    body = (
        "\n".join(measure) + "\n"
        + r"\begin{tikzcd}[ampersand replacement=\&, column sep=\the\arrowlabelw, row sep=\the\dimexpr2\arrowlabelht\relax]" + "\n"
        + rows + "\n" + r"\end{tikzcd}"
    )
    return export_diagram(body, name, compile=compile, printCirc=printCirc)


def export_listmorphismwide(
    morphisms: list, name: str, names: list = None, compile: bool = True, printCirc: bool = True
) -> Path:
    """
    export_diagram for morphisms too wide for arrow labels, as a two-column array with "name \\colon A -> B" and the
    matrix below, the list reversed in place.

    PARAMETERS
        morphisms (list[Morphism]): the morphisms, reversed in place
        name (str): file name stem
        names (list[str] | None): display name per morphism, None for no names
        compile (bool): compile to PDF if True
        printCirc (bool): see export_diagram
    RETURN
        path (Path): the compiled .pdf if compile, otherwise the .tex
    """
    morphisms.reverse()
    if names is not None:
        names = list(reversed(names))
    if not morphisms:
        return export_diagram(r"$0$", name, compile=compile, printCirc=printCirc)

    rowNames = names if names is not None else [None] * len(morphisms)

    def _block(m, rowName):
        """
        The two array lines of one morphism: name and A -> B, then its matrix.
        """
        lhs = rf"{rowName} \colon" if rowName else ""
        return rf"{lhs} & {render_latex(m.source)} \longrightarrow {render_latex(m.target)} \\" + "\n" + rf"& {render_latex(m)}"

    with print_circ(printCirc):
        blocks = " \\\\\n\\\\\n".join(_block(m, rowName) for m, rowName in zip(morphisms, rowNames))
    body = r"\[\begin{array}{ll}" + "\n" + blocks + "\n" + r"\end{array}\]"
    return export_diagram(body, name, compile=compile, printCirc=printCirc)
