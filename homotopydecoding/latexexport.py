"""
All LaTeX rendering for numerics/backend/: the text-formatting helpers (PRINT_CIRC/circ_sep/
print_circ, join_row_cells, indent_arrows, format_arrow), the LaTeX-side measurement helpers
(MEASURE_MACROS_TEX, grow_widths, grow_whd, grow_arrow_labels), the render_latex() dispatch that
renders every backend Object/Morphism/Grid as LaTeX (replacing what used to be a .latex() method
on each class), and the export_*() functions that write/compile a structure's rendering to a
.tex/.pdf file - previously split across texformat.py, texmeasure.py, latexexport.py, and a
.latex() method on every renderable class; consolidated here so every LaTeX-export concern lives
in one place.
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

# homotopydecoding is an installed package, not fixed relative to any particular
# checkout layout - callers are expected to set these env vars. The Path.cwd()
# fallback only applies if a caller forgets to.
PAPER_GENERAL = Path(os.environ["HOMOTOPYDECODING_PAPER_GENERAL"]) if "HOMOTOPYDECODING_PAPER_GENERAL" in os.environ \
    else Path.cwd() / "script" / "general"
DIAGRAMS_DIR = Path(os.environ["HOMOTOPYDECODING_DIAGRAMS_DIR"]) if "HOMOTOPYDECODING_DIAGRAMS_DIR" in os.environ \
    else Path.cwd() / "diagrams"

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


PRINT_CIRC = True
"""
Whether composed morphisms render their factors joined by "\\circ" (f \\circ g \\circ h) or by
bare juxtaposition (f\\,g\\,h). Read through circ_sep() rather than directly, so the check always
sees the live value - a `from .latexexport import PRINT_CIRC` elsewhere would instead snapshot
whatever PRINT_CIRC was bound to at import time, and never see print_circ()'s later overrides.
Toggled per diagram by the printCirc parameter on backend.latexexport's export_*
functions, via print_circ(), rather than threaded as an explicit argument through every
intervening render_latex() call (Grid/ChainComplex/.../MatrixMorphism/SymbolicMorphism).
"""


def circ_sep() -> str:
    """The separator used between composed morphism factors - see PRINT_CIRC."""
    return r" \circ " if PRINT_CIRC else r"\,"


@contextlib.contextmanager
def print_circ(enabled: bool):
    """Temporarily overrides PRINT_CIRC for the duration of a `with` block."""
    global PRINT_CIRC
    previous = PRINT_CIRC
    PRINT_CIRC = enabled
    try:
        yield
    finally:
        PRINT_CIRC = previous


def join_row_cells(cells: list, sep: str = r"\&") -> str:
    """
    Joins a tikzcd/array row's cells for readability of the generated .tex source (a formatting
    change only - the rendered diagram is unaffected): each cell starts on its own line, and every
    cell after the first is prefixed with the column separator at the *start* of its line, rather
    than appended to the end of the previous cell's line - e.g. for cells
    ["A", "B\\n\\t\\arrow[r, \"f\"]", "C"] this returns
        A
        \\& B
        \\t\\arrow[r, "f"]
        \\& C
    instead of "A \\& B \\arrow[r, \"f\"] \\& C" all on one line. A cell that itself spans
    multiple lines (object text followed by its own tab-indented \\arrow[...] lines, say) is only
    prefixed on its first line - plain string concatenation already does this, since sep only ever
    precedes the very start of the cell's own string.

    A blank leading cell (cells[0] == "", with more cells after it) is never given a line of its
    own: a wholly empty line here isn't just an empty matrix cell (fine - tikzcd/array rows are
    routinely sparse) but a genuine blank *line*, which TeX reads as a paragraph break - fatal
    inside math mode ("Missing $ inserted"). Its blankness is instead left implicit in the very
    next line's leading separator (e.g. cells ["", "B"] renders as just "\\& B", which is already
    how an empty first array/tikzcd cell is written), so no separator is ever gained or lost.

    PARAMETERS
        cells (list[str]): one entry per column, left to right; any entry may itself be a
            multi-line string
        sep (str, optional): the column separator - "\\&" (default) for tikzcd/array environments
            declared with "[ampersand replacement=\\&]", or the bare "&" for ones that aren't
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
    One \\arrow[...] (or similar tikzcd) command per entry, each indented one tab deeper than it
    already is - every line of it, not just the first, so a command already exploded across
    several lines by format_arrow() (built with indent="") keeps its own internal indentation
    relative to this outer one - for readability of the generated .tex source. Used for arrows
    that stand on their own (e.g. Grid's own padded connecting lines, or homotopy diagonals),
    as opposed to the \\arrow[...]s join_row_cells() tab-indents inline as part of a cell's own
    multi-line block.
    """
    return "\n".join(
        "\n".join(f"\t{line}" for line in arrow.split("\n"))
        for arrow in arrows
    )


def format_arrow(head: str, label: str, tail: str, indent: str = "") -> str:
    """
    Builds one tikzcd \\arrow[...] command from its pieces, exploding a multi-line label (from
    MatrixMorphism's own multi-row pmatrix) onto its own indented lines instead of
    cramming everything onto one unreadably long line:
        {indent}{head}
        {indent}\\t<label's own lines, each one tab deeper>{tail minus its trailing "]"}
        {indent}]
    A single-line label (a scalar entry, or anything short enough not to embed a "\\n") is left
    exactly as before: "{indent}{head}{label}{tail}", all on one line - nothing to gain by
    exploding it.

    PARAMETERS
        head (str): everything up to and including the label's opening "{", e.g. '\\arrow[d, "{'
        label (str): the label itself - possibly multi-line
        tail (str): everything from the label's closing "}" through the final "]", e.g.
            '}"{description}]', '}"]', or '}", from=1-2, to=2-2, color=orange]' - must end in "]"
        indent (str, optional): the command's own leading indent (default: none - e.g. when the
            caller applies indentation uniformly afterward via indent_arrows())
    RETURN
        command (str): the assembled command, exploded across multiple lines if label is
    """
    if "\n" not in label:
        return f"{indent}{head}{label}{tail}"
    assert tail.endswith("]")
    innerIndent = indent + "\t"
    reindentedLabel = "\n".join(f"{innerIndent}{line}" for line in label.split("\n"))
    return f"{indent}{head}\n{reindentedLabel}{tail[:-1]}\n{indent}]"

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


def _texlist(items: Iterable[str]) -> str:
    # Each item is wrapped in its own {...} so pgffor's \foreach (which splits its list on
    # top-level commas) doesn't get confused by commas already inside the item, e.g. "X_{\cdot, 3}".
    return ",".join("{" + item + "}" for item in items)


def grow_widths(register: str, items: Iterable[str]) -> list:
    """One \\GrowAllWidths call growing `register` (e.g. r"\\namew") to fit every string in `items`."""
    items = sorted(set(items))
    if not items:
        return []
    return [rf"\GrowAllWidths{{{register}}}{{{_texlist(items)}}}"]


def grow_whd(width_reg: str, height_reg: str, depth_reg: str, items: Iterable[str]) -> list:
    """One \\GrowAllWHD call growing width/height/depth registers to fit every string in `items`."""
    items = sorted(set(items))
    if not items:
        return []
    return [rf"\GrowAllWHD{{{width_reg}}}{{{height_reg}}}{{{depth_reg}}}{{{_texlist(items)}}}"]


def grow_arrow_labels(width_reg: str, heightdepth_reg: str, items: Iterable[str]) -> list:
    """One \\GrowAllArrowLabels call growing width/combined-height+depth registers to fit `items`."""
    items = sorted(set(items))
    if not items:
        return []
    return [rf"\GrowAllArrowLabels{{{width_reg}}}{{{heightdepth_reg}}}{{{_texlist(items)}}}"]


@singledispatch
def render_latex(obj, **kwargs) -> str:
    """
    Renders a backend structure (Object, Morphism, Grid, ...) as LaTeX. One @render_latex.register
    per concrete class, replacing what used to be that class's own .latex() method - the same
    per-subclass-override pattern, just inverted from methods into free functions collected here.
    A bare str is also accepted (returned unchanged) for callers that already built their own body
    string (e.g. export_homotopysection() below) rather than rendering a single structure.
    """
    raise TypeError(f"No LaTeX renderer registered for {type(obj).__name__}")


@render_latex.register(str)
def _(obj, **kwargs) -> str:
    return obj


def _display_unique_nonzero(parts: tuple, attr: str):
    """
    Index of the single part in an oplus node's parts whose `attr` ('source' or 'target') object
    is not SymbolicObject.zero(), or None if there isn't exactly one such part - the structural
    signature of an _injections()/_projections() (chaincomplex.py) node: every part except the
    injected/projected slot is a zero morphism out of/into the zero object.
    """
    indices = [k for k, part in enumerate(parts) if not getattr(part, attr).is_zero()]
    return indices[0] if len(indices) == 1 else None


def _display_fold_oplus(parts: list) -> SymbolicMorphism:
    total = parts[0]
    for part in parts[1:]:
        total = total.oplus(part)
    return total


def _display_collapse_pair(f: SymbolicMorphism, g: SymbolicMorphism):
    """
    Display-only injection/projection cancellation for a single f . g pair: if f (or g) is an
    _injections()/_projections()-shaped oplus node (see _display_unique_nonzero), folds g (or f)
    into its one active slot and recurses via _display_collapse, leaving every zero-padding part
    untouched. Returns None if neither side has that shape, in which case the caller keeps f, g as
    separate compose factors.

    This mirrors the injection/projection rule once tried directly inside
    SymbolicMorphism._simplify_pair(), but is deliberately NOT wired into times()/_simplify_pair:
    doing it live breaks Perturbation._compute_sigma's convergence (perturbation.py), which
    terminates by hitting an exact structural cancellation between un-folded
    injection/atom/projection compose chains built by Morphism._block_morphism (category.py) -
    folding them early hides that cancellation and the iteration never reaches is_zero(). Applying the same
    fold only once, after the real computation is finished, purely to build a readable render, gets
    the clean rendering without touching that convergence.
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
    Recursively rewrites m into a display-friendlier equivalent by folding
    injection/atom/projection compose chains (see _display_collapse_pair), purely for rendering -
    the result is never fed back into further composition.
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
    Renders an already-display-collapsed SymbolicMorphism tree (see _display_collapse) as LaTeX -
    self-recursive since every part of a SymbolicMorphism tree is itself a SymbolicMorphism, never
    a different concrete type, so this doesn't need to go through render_latex().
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


def _factor_list(expr) -> list:
    """
    Flat list of circle-composition factors for a Mul/Pow/bare factor, expanding any Pow into
    that many repeated copies of its base - so a repeated identical factor (e.g. from composing
    an atom with itself) can still line up against other terms' factors during the common-prefix/
    -suffix search in _add_latex, the same as any other factor would.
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
    """LaTeX for coeff * (factors composed via \\circ, in circle-notation order)."""
    term = circ_sep().join(_entry_latex(f) for f in factors) if factors else r"\mathrm{id}"
    if coeff == 1:
        return term
    if coeff == -1:
        return f"-{term}"
    return rf"{sympy.latex(coeff)} \cdot {term}"


def _common_run_len(termFactors: list, fromRight: bool) -> int:
    """
    Length of the longest run of factors shared, position-by-position, by every term in
    termFactors (from the front, or from the back if fromRight) - 0 if there's only one term (a
    sole "common" factor isn't a factoring, just a rename) or if the first factors already differ.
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
    product = sympy.Integer(1)
    for f in factors:
        product = product * f
    return coeff * product


def _add_latex(terms: tuple) -> str:
    """
    Renders a sum of composed terms, factoring out any run of \\circ-factors shared by every term
    at the front and/or back (e.g. "p . a . h + p . b . c . h" -> "p . (a + b . c) . h") rather
    than writing every term out in full - the terms produced by expanding a perturbation series
    are typically exactly this shape (same outer p/h, different middle correction), so this is
    usually a large size reduction, not just cosmetic. Recurses into the extracted middle sum, so
    multiple nested layers of shared structure all get factored, not just the outermost one.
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
    Renders a single sympy matrix entry (built by _to_sympy, or accumulated from those via
    matrix +/-/* ) as LaTeX, walking the expression ourselves - rather than sympy's own latex()
    printer - so atom names (already valid LaTeX, e.g. "d^{X, 1}_{4, 3}") are emitted verbatim
    instead of being reinterpreted by sympy's symbol-name heuristics. Sums additionally get their
    common leading/trailing composition factors pulled out via _add_latex, instead of being
    spelled out term by term.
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


@render_latex.register(VectorSpaceF2)
def _(obj, **kwargs) -> str:
    return rf"\mathbb{{F}}_2^{{{obj.dimension}}}"


@render_latex.register(VectorSpaceMorphismF2)
def _(obj, **kwargs) -> str:
    rows = [" & ".join(str(int(v)) for v in row) for row in obj.morphism.toarray()]
    return r"\begin{pmatrix}" + r" \\ ".join(rows) + r"\end{pmatrix}"


@render_latex.register(LaurentRing)
def _(obj, **kwargs) -> str:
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
    return sympy.latex(obj.morphism, mat_str="pmatrix", mat_delim="")


@render_latex.register(SymbolicObject)
def _(obj, **kwargs) -> str:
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
    return _symbolic_morphism_expr_latex(_display_collapse(obj))


@render_latex.register(MatrixMorphism)
def _(obj, **kwargs) -> str:
    """
    Renders only the rows/columns whose targetParts/sourceParts block is an actual object,
    dropping any that are SymbolicObject.zero() - e.g. a phantom row Grid pads in for one of
    its always-4 _ROWS_DESC rows that this particular grid never populated. obj.matrix itself
    keeps those padded rows/columns (so its shape always matches len(sourceParts)/
    len(targetParts), which .times()/.plus() rely on to line block positions up correctly
    across different MatrixMorphisms), but they're never real blocks of obj.source/obj.target
    (which already drop them via SymbolicObject's own oplus-with-zero absorption - see
    _fold_parts) and so must never appear in the printed matrix either: a map A (+) B -> C (+)
    D (+) E should print as an actual 2x3 matrix, not whatever padded internal shape happens to
    carry it.

    A genuine (2+ row) matrix is rendered with one row per line, each indented one tab past
    "\\begin{pmatrix}"/"\\end{pmatrix}" (themselves unindented, so however this whole string
    ends up embedded - e.g. inside an \\arrow[...] label via format_arrow() - picks up its own
    indentation uniformly) - a single, long inline pmatrix is exactly what makes an
    \\arrow[...] line unreadable once entries get non-trivial. A single row (or a 1x1 matrix,
    which skips \\begin{pmatrix} entirely) is left on one line - nothing to gain by exploding
    it.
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
    Renders the complex as a single horizontal tikzcd row (highest degree first/leftmost, so
    d_i - which map degree i to degree i-1 - draw left-to-right, the same convention as Grid's own
    rendering), with each \\arrow[r, ...] labelled by that differential's own rendering rather than
    a bare "d_i" symbol. column sep is grown (never shrunk below a 2em floor) to fit the single
    widest differential label - measured in LaTeX itself via \\settowidth, since Python has no way
    to know rendered sizes - so a wide boundary map doesn't overlap the chains on either side of
    its arrow. Via join_row_cells(), each cell starts on its own line (with "\\&" leading every
    cell after the first) and its own \\arrow[r, ...] to the next cell sits on its own
    tab-indented line below it - readability of the generated .tex, not a rendering change.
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
    length = max(len(obj.source.chains), len(obj.target.chains))
    degrees = list(reversed(range(length)))

    def row(complex, withVerticals=False):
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
    Renders the grid as a tikzcd diagram.

    PARAMETERS
        zeros (int, optional): controls how much of the surrounding zero-padding is drawn
            around the real (obj.grid) entries:
            0 - only the real entries are drawn: no padded cells, no padded connecting lines,
                and no antidiagonal/column padding logic at all. The tikzcd matrix spans
                exactly the bounding box of obj.grid's own keys, and an edge is only drawn
                between two real entries (headless gray if that d is the zero morphism,
                colored+labelled otherwise, same rule as below).
            1 (default) - the previous/only behavior: padded out to the smallest height-n cone
                that contains every real entry, as described below.
            2 - padded out to the full height-3 cone (n=3, the largest cone this Grid class
                supports - see _ROWS_DESC), regardless of how small the real entries actually
                are, and - unlike zeros=1 - without dropping any antidiagonal, so the entire
                height-3 band is always drawn in full, whether or not obj.grid has a real
                entry anywhere on a given antidiagonal.
            For zeros in {1, 2}: a height-n cone has y in [0, n], and for each row y its
            x-support is the (n + 2)-wide band [s0 - y, s0 - y + n + 1], where s0 = the grid's
            own minimum total degree min(x + y) over its entries - e.g. for a grid whose
            minimum total degree is 3, the height-1 cone is y=0: x in {3,4,5}, y=1: x in
            {2,3,4}; the band's lower edge x=s0-y is automatically satisfied by every entry (s0
            is by construction their minimum total degree), so the smallest n covering every
            real entry is n = max(max(y), max(x + y) - s0 - 1) over obj.grid - that's the n
            used for zeros=1; zeros=2 uses n=3 instead, unconditionally. Every position inside
            that band not already in obj.grid is treated as the zero object/morphisms (via
            _object_at()/_morphism_at(), which already zero-pad missing keys), and every
            d0/d1/d2/d3 edge touching at least one such padded position is drawn too, so the
            diagram traces the full cone shape rather than just the supplied entries - except
            that for zeros=1, a whole antidiagonal (constant x+y) of the band is dropped
            entirely (left blank, not even gray) if obj.grid has no real entry at that total
            degree, since every d touches only strictly-lower total degrees anyway; zeros=2
            keeps every antidiagonal regardless.

        Padded nodes (zeros in {1, 2}) are rendered in light gray with no distinguishing label
        text ("0"); padded arrows are drawn as plain headless gray lines (no arrowhead, no
        label), so only the real d0/d1/d2/d3 arrows carry labels. Positions outside the shown
        region (but inside the rectangular tikzcd matrix it's embedded in) are left as blank
        cells - except that an x-column left entirely blank across every row (e.g. a height-1
        cone, whose (n+2)-wide band is sized for the tallest row even though each row's own real
        content only spans 2 columns) is dropped from the matrix altogether rather than
        rendered as a wasted column of column-sep space; row order is kept as-is since a real
        grid always populates every row in [0, n] by construction. Every node - real or padded
        - is boxed to the width/height/depth of the largest one (measured in LaTeX itself via
        \\settowidth/\\settoheight/\\settodepth, since Python has no way to know rendered
        sizes), so the grid's rows/columns come out evenly spaced and same-offset diagonal
        arrows are all parallel. column sep/row sep are likewise grown (never shrunk below a
        2em floor) to fit the single widest/tallest arrow label, so a big morphism entry
        doesn't overlap the nodes on either side of its arrow.

    The (x,y) grid coordinates become the tikzcd matrix's (row,col) position - y increasing
    downward and x increasing leftward, so that d0/d1 (which decrease x/y by one) draw
    left-to-right/top-to-bottom. Real objects/morphisms are placed via their own
    render_latex() rendering.

    Every d0/d1/d2/d3 \\arrow[...] is written into the generated .tex right at the cell it
    starts from (each on its own tab-indented line below that cell's own content, via
    format_arrow()) rather than collected into a block after the whole matrix - from=/to=
    don't care where in the tikzcd source an \\arrow[...] physically sits, so this is always
    possible, and reads far closer to the grid it's drawing.
    """
    if not obj.grid:
        return r"\begin{tikzcd}[ampersand replacement=\&]" + "\n" + r"\end{tikzcd}"

    if zeros == 0:
        minY, maxY = min(y for (_, y) in obj.grid), max(y for (_, y) in obj.grid)
        globalMinX, globalMaxX = min(x for (x, _) in obj.grid), max(x for (x, _) in obj.grid)

        def shown(x, y):
            return (x, y) in obj.grid
    else:
        s0 = min(x + y for (x, y) in obj.grid)
        minimalN = max(max(y for (x, y) in obj.grid), max(x + y for (x, y) in obj.grid) - s0 - 1)
        n = 3 if zeros == 2 else minimalN
        minY, maxY = 0, n
        globalMinX, globalMaxX = s0 - n, s0 + n + 1
        realDegrees = {x + y for (x, y) in obj.grid}

        def x_band(y):
            lo = s0 - y
            return lo, lo + n + 1

        def shown(x, y):
            if not minY <= y <= maxY:
                return False
            if zeros != 2 and (x + y) not in realDegrees:
                return False
            lo, hi = x_band(y)
            return lo <= x <= hi

    def row_of(y):
        return maxY - y + 1

    def content(x, y):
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
        return colIndex[x]

    def sized(text):
        return (
            rf"\mathmakebox[\gridcellw][c]{{"
            rf"\rule[-\gridcelld]{{0pt}}{{\dimexpr\gridcellh+\gridcelld\relax}}{text}}}"
        )

    arrowLabels = set()

    def cell(x, y):
        """
        A cell's own sized content, followed by its own outgoing d0/d1/d2/d3 arrows (each on
        its own tab-indented line, via format_arrow()) - from=/to= pin an \\arrow[...] to its
        nodes regardless of where in the tikzcd source it's written, so attaching every arrow
        right at the cell it starts from (rather than collecting them all into one block after
        the whole matrix) is always possible, and reads far closer to the grid it's drawing.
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


def export_diagram(diagram, name: str, compile: bool = True, printCirc: bool = True, zeros: int = 1,
                    diagrams_dir: Path = None, paper_general: Path = None) -> Path:
    """
    Writes a diagram's LaTeX rendering to numerics/diagrams/{name}.tex, wrapped as a standalone
    document with its own minimal preamble (tikz-cd, amsmath, xcolor, ...) plus the paper's own
    notation.tex macros for visual consistency. packages.tex itself is deliberately not reused:
    it loads geometry/hyperref (meant for the book-class paper), which fight standalone's
    automatic bounding-box cropping and silently clip the rendered diagram.

    Also writes numerics/diagrams/{name}.inc.tex: the same body only, with no
    \documentclass/preamble/\begin{document}, wrapped in \begingroup...\endgroup so its
    \newlength names (\gridtmp, \arrowlabelw, ...) don't clash if multiple diagrams end up
    spliced into the same paper file. Meant to be copied verbatim (not \input) into script/*.tex
    by insert_diagrams.py, so the paper stays self-contained (no absolute local paths, nothing
    external needed to compile) - see that script for the marker syntax.

    PARAMETERS
        diagram (object with a render_latex() registration, or str): the diagram body, e.g. a Grid
        name (str): output filename stem, written to numerics/diagrams/{name}.tex
        compile (bool, optional): if True (default), compile to PDF via latexmk and clean up
            build junk; if False, only the .tex is written
        printCirc (bool, optional): if True (default), composed morphisms render as
            "f \\circ g \\circ h"; if False, as bare juxtaposition "f\\,g\\,h" - see
            print_circ(). Only affects diagram's own rendering below; irrelevant if diagram is
            already a plain str.
        zeros (int, optional): forwarded to render_latex(diagram, zeros=zeros) - only the Grid
            registration reads it (see there for what each value means); every other registration
            ignores it via **kwargs. Default 1.
        diagrams_dir (Path, optional): overrides the module-level DIAGRAMS_DIR for this call.
        paper_general (Path, optional): overrides the module-level PAPER_GENERAL for this call.
    RETURN
        path (Path): path to the compiled .pdf (if compile=True) or the written .tex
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
    export_diagram(), named for the ChainComplex case: writes chainComplex's own rendering (a
    single horizontal row of chains connected by differentials) to
    numerics/diagrams/{name}.tex/.pdf.

    PARAMETERS
        chainComplex (ChainComplex): the chain complex to render
        name (str): output filename stem, written to numerics/diagrams/{name}.tex
        compile (bool, optional): if True (default), compile to PDF via latexmk and clean up
            build junk; if False, only the .tex is written
        printCirc (bool, optional): see export_diagram()
    RETURN
        path (Path): path to the compiled .pdf (if compile=True) or the written .tex
    """
    return export_diagram(chainComplex, name, compile=compile, printCirc=printCirc)


def export_chaincomplexmorphism(chainMorphism, name: str, compile: bool = True, printCirc: bool = True) -> Path:
    """
    export_diagram(), named for the ChainMorphism case: writes chainMorphism's own rendering
    (source chains on top, target chains on the bottom, vertical f_i between them) to
    numerics/diagrams/{name}.tex/.pdf. ChainMorphism's rendering already lays degrees out highest-
    first/leftmost, so its d_i arrows (\\arrow[r, ...], degree -> degree - 1) draw left-to-right
    and its f_i arrows (\\arrow[d, ...], source -> target) draw top-to-bottom - the same
    right-to-left degree convention, and the same left-to-right/top-to-bottom arrow direction, as
    Grid's own rendering.

    PARAMETERS
        chainMorphism (ChainMorphism): the chain morphism to render
        name (str): output filename stem, written to numerics/diagrams/{name}.tex
        compile (bool, optional): if True (default), compile to PDF via latexmk and clean up
            build junk; if False, only the .tex is written
        printCirc (bool, optional): see export_diagram()
    RETURN
        path (Path): path to the compiled .pdf (if compile=True) or the written .tex
    """
    return export_diagram(chainMorphism, name, compile=compile, printCirc=printCirc)


def export_grid(grid, name: str, zeros: int = 1, compile: bool = True, printCirc: bool = True) -> Path:
    """
    export_diagram(), named for the Grid case - identical to calling
    export_diagram(grid, name, compile=compile, printCirc=printCirc, zeros=zeros) directly (Grid
    is currently the only diagram type whose rendering accepts zeros, and export_diagram already
    forwards it); kept only for parity with the other named export_* wrappers below.

    PARAMETERS
        grid (Grid): the grid to render
        name (str): output filename stem, written to numerics/diagrams/{name}.tex
        zeros (int, optional): passed straight through to render_latex(grid, zeros=zeros) - see
            the Grid registration above for the exact behavior of each value:
                0 - only the real (non-zero-padded) grid entries are drawn
                1 (default) - padded out to the smallest mapping cone containing every real entry
                    (Grid's previous, only behavior)
                2 - padded out to the full height-3 mapping cone regardless of the real entries'
                    own extent
        compile (bool, optional): if True (default), compile to PDF via latexmk and clean up
            build junk; if False, only the .tex is written
        printCirc (bool, optional): if True (default), composed morphisms render as
            "f \\circ g \\circ h"; if False, as bare juxtaposition "f\\,g\\,h" - see
            print_circ().
    RETURN
        path (Path): path to the compiled .pdf (if compile=True) or the written .tex
    """
    return export_diagram(grid, name, compile=compile, printCirc=printCirc, zeros=zeros)


def _degree_columns(length: int) -> tuple[list, dict]:
    """
    Shared column layout for the stacked-row homotopy diagrams below: degrees highest-first/
    leftmost (the same convention as ChainComplex's/ChainMorphism's own rendering), plus a
    degree -> 1-indexed column lookup so a homotopy map h_i: X_i -> X_{i+1} (a degree +1 map,
    hence one column to the left of its source) can be drawn as a tikzcd "from=row-col,
    to=row-col" arrow between two rows that aren't adjacent in the matrix.

    RETURN
        degrees (list[int]): degrees, highest first
        colOf (dict[int, int]): degree -> 1-indexed tikzcd column
    """
    degrees = list(reversed(range(length)))
    return degrees, {degree: index + 1 for index, degree in enumerate(degrees)}


def _chain_row(complex, degrees: list, vMorphism=None) -> str:
    """
    One tikzcd matrix row for `complex`, cells in `degrees` order, each followed by its own
    \\arrow[r, ...] to the next cell, labelled with that differential's own rendering (the
    explicit matrix, the same convention as ChainComplex's own rendering) - complex.differential(j)
    is d_{j+1}: C_{j+1} -> C_j, so the arrow out of degrees[index] must look it up by
    degrees[index + 1] (the *target*, one degree lower), not degrees[index] itself. If vMorphism
    is given (a ChainMorphism whose .source is `complex`), every cell also gets a
    \\arrow[d, ...] labelled with vMorphism.morphism(degree)'s own rendering, pointing at whatever
    row is placed directly below it.

    Cells are joined with "\\&", not a bare "&" - the exported diagrams below all use
    "[ampersand replacement=\\&]" (the same convention as ChainComplex's own rendering, for the
    same reason: every label here is an explicit pmatrix, which contains its own bare "&"es that
    would otherwise be swallowed as extra tikzcd column separators instead of amsmath matrix
    columns). Via join_row_cells(), each cell starts on its own line (with "\\&" leading every
    cell after the first) and each cell's own \\arrow[...] commands sit on their own tab-indented
    line below it, rather than everything being crammed onto one long line - readability of the
    generated .tex, not a rendering change. format_arrow() additionally explodes any \\arrow[...]
    whose own label is itself multi-line (a MatrixMorphism's multi-row pmatrix) across further
    indented lines of its own, rather than that one pmatrix alone making the whole line
    unreadable.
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
    One tikzcd "from=rowFrom-col, to=rowTo-col" command per h_i in `homotopy` (i.e. skipping any
    row/column adjacency the matrix itself would imply), labelled with h_i's own explicit
    rendering and dashed to visually set the homotopy apart from the section/retraction/
    differential arrows it crosses over. h_i: X_i -> X_{i+1} is drawn from row `rowFrom` (the
    higher-level copy of X) at X_i's column to row `rowTo` (the lower-level copy) at X_{i+1}'s
    column - one column to the left, per _degree_columns. The label sits at pos=0.25, a quarter
    of the way along the arrow from `rowFrom`, so it doesn't collide with whatever's directly
    between the two rows.

    RETURN
        arrows (list[str]): one "\\arrow[...]" command per entry of homotopy - see format_arrow()
            for why/when this spans more than one line (multi-row pmatrix labels)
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
    Shared LaTeX-side measurement for the stacked-row homotopy diagrams below: grows both column
    sep (\\arrowlabelw) and row sep (\\arrowlabelht) to fit the single widest/tallest label -
    every arrow here is labelled with an explicit matrix (unlike ChainMorphism's own bare
    "f_i"/"d_i" symbols), so both dimensions need headroom, not just width, or a tall pmatrix
    label would overlap the row above/below it. Neither is ever shrunk below a 2em floor -
    measured in LaTeX itself via \\settowidth/\\settoheight/\\settodepth, since Python has no way
    to know rendered sizes. Same convention as ChainComplex's own rendering/export_listmorphism().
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
    export_diagram(), for a HomotopySectionRetraction (or SpecialDeformationRetract, which shares
    the same .section/.retraction/.homotopy interface): renders the source complex A twice, the
    target complex B once in between (A -f-> B -g-> A), with the homotopy h_i: A_i -> A_{i+1}
    drawn as dashed diagonal arrows running from the top A row (the higher level) down to the
    bottom A row (the lower level) - the two on-paper copies of A are the same complex, split
    across two rows purely so the homotopy (a degree +1 endomorphism of A) has somewhere to point
    without every h_i looping back into its own row. Every arrow - d_i, f_i, g_i, h_i alike - is
    labelled with that map's own explicit rendering as a matrix, not a bare symbol.

    PARAMETERS
        hsr (HomotopySectionRetraction): the homotopy section/retraction to render, with
            hsr.section: f: A -> B, hsr.retraction: g: B -> A, hsr.homotopy: h_i: A_i -> A_{i+1}
        name (str): output filename stem, written to numerics/diagrams/{name}.tex
        compile (bool, optional): if True (default), compile to PDF via latexmk and clean up
            build junk; if False, only the .tex is written
        printCirc (bool, optional): see export_diagram()
    RETURN
        path (Path): path to the compiled .pdf (if compile=True) or the written .tex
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
    export_diagram(), for a HomotopyEquivalence: renders the round trip A -f-> B -g-> A -f-> B
    (four rows: A, B, A, B), i.e. equiv.section's A -f-> B -g-> A stacked directly on top of
    equiv.retraction's own B -g-> A -f-> B - the two share their middle "A" row, so it's drawn
    once. homotopyA (h_i: A_i -> A_{i+1}) is drawn as dashed diagonals running from the top A row
    down to the bottom A row (1 -> 3), homotopyB (h_i: B_i -> B_{i+1}) from the top B row down to
    the bottom B row (2 -> 4) - same one-endomorphism-split-across-two-rows idea as
    export_homotopysection(). Every arrow is labelled with that map's own explicit rendering as a
    matrix, not a bare symbol.

    PARAMETERS
        equiv (HomotopyEquivalence): the homotopy equivalence to render, with
            equiv.morphismAB: f: A -> B, equiv.morphismBA: g: B -> A,
            equiv.homotopyA: h_i: A_i -> A_{i+1}, equiv.homotopyB: h_i: B_i -> B_{i+1}
        name (str): output filename stem, written to numerics/diagrams/{name}.tex
        compile (bool, optional): if True (default), compile to PDF via latexmk and clean up
            build junk; if False, only the .tex is written
        printCirc (bool, optional): see export_diagram()
    RETURN
        path (Path): path to the compiled .pdf (if compile=True) or the written .tex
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


def export_listmorphism(
    morphisms: list, name: str, names: list = None, compile: bool = True, printCirc: bool = True
) -> Path:
    """
    export_diagram(), for a bare list of otherwise-unrelated morphisms: one row per morphism,
    source on the left and target on the right joined by a single \\arrow[r, ...] labelled with
    that morphism's own explicit rendering - e.g. for spelling out the (p_i, i_i, h_i) triples of a
    homotopy section, or any other batch of maps that doesn't share the row/column structure
    ChainComplex/ChainMorphism/Grid rely on. Both column sep (to fit the single widest label) and
    row sep (to fit the single tallest label - e.g. a MatrixMorphism label, which prints as a
    multi-row pmatrix and would otherwise overlap the row above/below it under tikzcd's default
    row sep) are grown, never shrunk below a 2em floor, to fit - measured in LaTeX itself via
    \\settowidth/\\settoheight/\\settodepth, since Python has no way to know rendered sizes - the
    same convention as ChainComplex's/Grid's own rendering.

    PARAMETERS
        morphisms (list[Morphism]): the morphisms to render, one per row, top to bottom
        name (str): output filename stem, written to numerics/diagrams/{name}.tex
        names (list[str], optional): one display name per morphism (already reversed the same way
            as morphisms will be, i.e. names[i] labels morphisms[i] before the internal reverse()
            below) - if given, row i is prefixed "names[i] \\colon ", e.g. "f \\colon A \\to B",
            left-aligned to a fixed width (\\namew, the widest name across every row) so every name
            starts flush on the same vertical line regardless of how wide any other row's name is -
            the same \\mathmakebox convention Grid's own rendering uses for \\gridcellw/h/d, just
            left- rather than center-anchored. The source object right after it is boxed the same
            way, to a separate fixed width \\sourcew (the widest source across every row): both
            boxes are glued directly together (no tikzcd column, no column-sep gap) into tikzcd's
            own first column, so the arrow itself starts flush at namew+sourcew on every row too,
            and the only column sep tikzcd actually renders - governed below - is the one before
            the label, where it belongs. Rows whose own name is None still reserve the \\namew
            space (rendered blank) provided at least one other row has a name; morphisms lacking an
            inherent name (MatrixMorphism, unlike SymbolicMorphism, has none) otherwise render with
            no prefix, the previous behavior. None (default) omits the name box entirely, leaving
            just "A \\to B" per row exactly as before.
        compile (bool, optional): if True (default), compile to PDF via latexmk and clean up
            build junk; if False, only the .tex is written
        printCirc (bool, optional): see export_diagram()
    RETURN
        path (Path): path to the compiled .pdf (if compile=True) or the written .tex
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
    export_diagram(), for a list of morphisms whose own rendering is too wide to work as an inline
    tikzcd arrow label (e.g. a MatrixMorphism's pmatrix, once its matrix has enough columns) - the
    tikzcd/column-sep layout export_listmorphism() relies on has no good answer for that: shrinking
    column sep can't make a fundamentally wide matrix narrower without scaling it down, which
    garbles it. So instead of one tikzcd row per morphism, this writes one two-column array block
    per morphism, stacked top to bottom:
        f \\colon & A \\to B
                  & (matrix of f, free to be as wide as it needs)
    with no tikzcd, no arrow, no column sep to fit at all - just a left-aligned two-column array
    ("{ll}") spanning every block, so every name starts flush on the same vertical line (left
    column) and "A \\to B"/the matrix beneath it both start at the same x position on every row
    (right column) - wherever the single widest name (across every block) ends, regardless of how
    short any individual row's own name is. array (not amsmath's align*, whose left column is
    right- rather than left-aligned) is what gives the name column its flush-left edge.

    PARAMETERS
        morphisms (list[Morphism]): the morphisms to render, one block per morphism, top to bottom
        name (str): output filename stem, written to numerics/diagrams/{name}.tex
        names (list[str], optional): one display name per morphism (already in the same order as
            morphisms, i.e. names[i] labels morphisms[i], before the internal reverse() below) -
            if given, block i is headed "names[i] \\colon A \\to B"; None (default, or any
            individual entry left None) omits that block's heading, leaving just "A \\to B" (still
            aligned to the shared column if any other block does have a name).
        compile (bool, optional): if True (default), compile to PDF via latexmk and clean up
            build junk; if False, only the .tex is written
        printCirc (bool, optional): see export_diagram()
    RETURN
        path (Path): path to the compiled PDF (if compile=True) or the written .tex
    """
    morphisms.reverse()
    if names is not None:
        names = list(reversed(names))
    if not morphisms:
        return export_diagram(r"$0$", name, compile=compile, printCirc=printCirc)

    rowNames = names if names is not None else [None] * len(morphisms)

    def _block(m, rowName):
        lhs = rf"{rowName} \colon" if rowName else ""
        return rf"{lhs} & {render_latex(m.source)} \longrightarrow {render_latex(m.target)} \\" + "\n" + rf"& {render_latex(m)}"

    with print_circ(printCirc):
        blocks = " \\\\\n\\\\\n".join(_block(m, rowName) for m, rowName in zip(morphisms, rowNames))
    body = r"\[\begin{array}{ll}" + "\n" + blocks + "\n" + r"\end{array}\]"
    return export_diagram(body, name, compile=compile, printCirc=printCirc)
