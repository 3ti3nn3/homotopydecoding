from __future__ import annotations
import sympy
from sympy.physics.quantum import TensorProduct
from sympy.physics.quantum.tensorproduct import tensor_product_simp
from .category import *


class SymbolicObject(Object):
    """
    Class to define objects of a purely formal/symbolic category: atomic named objects, plus their
    direct sums and tensor products, with no internal structure (no dimension, no matrix). Used to
    manipulate a chain complex/grid algebraically (build up composite expressions, print them as
    LaTeX) without ever needing a concrete linear-algebra realization of the objects/morphisms.

    An object is one of:
        atom (name): a named generator, e.g. SymbolicObject.atom('A')
        oplus/otimes of a flat tuple of sub-objects (built via .oplus()/.otimes(), never directly)
        zero: the zero object
        identity: the tensor unit
    """
    def __init__(self, op: str, parts: tuple = (), name: str = None):
        self._op = op
        self._parts = parts
        self._name = name

    @classmethod
    def atom(cls, name: str) -> SymbolicObject:
        return cls("atom", name=name)

    @classmethod
    def identity(cls) -> SymbolicObject:
        return cls("identity")

    @classmethod
    def zero(cls) -> SymbolicObject:
        return cls("zero")

    @property
    def object(self) -> SymbolicObject:
        return self

    def is_zero(self) -> bool:
        return self._op == "zero"

    def _combine(self, op: str, other: SymbolicObject) -> SymbolicObject:
        if not isinstance(other, SymbolicObject):
            raise ValueError("other unexpected class object.")
        absorbing = "zero" if op == "oplus" else "identity"
        if self._op == absorbing:
            return other
        if other._op == absorbing:
            return self
        selfParts = self._parts if self._op == op else (self,)
        otherParts = other._parts if other._op == op else (other,)
        return SymbolicObject(op, parts=selfParts + otherParts)

    def oplus(self, other: SymbolicObject) -> SymbolicObject:
        return self._combine("oplus", other)

    def otimes(self, other: SymbolicObject) -> SymbolicObject:
        return self._combine("otimes", other)

    def compare(self, other: Object) -> bool:
        if not isinstance(other, SymbolicObject) or self._op != other._op:
            return False
        if self._op == "atom":
            return self._name == other._name
        if self._op in ("oplus", "otimes"):
            return len(self._parts) == len(other._parts) and all(
                p.compare(q) for p, q in zip(self._parts, other._parts)
            )
        return True

    def dual(self) -> SymbolicObject:
        if self._op in ("oplus", "otimes"):
            return SymbolicObject(self._op, parts=tuple(p.dual() for p in self._parts))
        if self._op == "atom":
            return SymbolicObject("atom", name=self._name + "^*")
        return self

    def replace(self, old: SymbolicObject, new: SymbolicObject) -> SymbolicObject:
        """
        Structural substitution: returns a copy of self with every subexpression that compares
        equal to old replaced by new - the single mechanism for relabeling an object for nicer
        LaTeX output later on.
        """
        if self.compare(old):
            return new
        if self._op in ("oplus", "otimes"):
            return SymbolicObject(self._op, parts=tuple(p.replace(old, new) for p in self._parts))
        return self


class SymbolicMorphism(Morphism):
    """
    Class to define morphisms of the purely formal/symbolic category (see SymbolicObject): atomic
    named maps, plus their composites, direct sums, tensor products and sums, kept in a simplified
    normal form under a small, fixed set of rewrite rules (identity/zero elimination, zero-sum
    cancellation, and functoriality of oplus/otimes over composition) rather than by ever proving
    an identity algebraically - see Morphism.verifiable, which this backend sets to False so the
    various _check_structure() methods across the codebase skip checks they can't decide.

    A morphism is one of:
        atom (name): a named generator, e.g. SymbolicMorphism.atom('f', A, B): A -> B
        compose of a flat tuple of factors (f0, f1, ...) meaning f0 . f1 . ...
        oplus/otimes of a flat tuple of parts
        sum of a tuple of (sign, morphism) terms, sign in {+1, -1}
        zero, identity
    """
    verifiable = False

    def __init__(self, op: str, source: SymbolicObject, target: SymbolicObject, parts: tuple = (), name: str = None):
        self.source = source
        self.target = target
        self._op = op
        self._parts = parts
        self._name = name

    @classmethod
    def atom(cls, name: str, source: SymbolicObject, target: SymbolicObject) -> SymbolicMorphism:
        return cls("atom", source, target, name=name)

    @classmethod
    def identity(cls, sourcetarget: SymbolicObject) -> SymbolicMorphism:
        return cls("identity", sourcetarget, sourcetarget)

    @classmethod
    def zero(cls, source: SymbolicObject = None, target: SymbolicObject = None) -> SymbolicMorphism:
        if source is None:
            source = SymbolicObject.zero()
        if target is None:
            target = SymbolicObject.zero()
        return cls("zero", source, target)

    @property
    def morphism(self):
        return self

    def _check_structure(self):
        return True

    def kind(self):
        return type(self).__name__

    def is_zero(self) -> bool:
        """
        True for a literal zero node, but also recursively for an oplus/otimes node whose parts
        are all zero, or a sum with no surviving terms - so that e.g. a block-diagonal morphism
        folded together from zero pieces (see _injections/_projections in chaincomplex.py) is
        correctly recognized as zero even when folding didn't collapse it to a single zero node.
        """
        if self._op == "zero":
            return True
        if self._op in ("oplus", "otimes"):
            return all(p.is_zero() for p in self._parts)
        if self._op == "sum":
            return not self._parts
        if self._op == "compose":
            return any(f.is_zero() for f in self._parts)
        return False

    def is_empty(self) -> bool:
        return self.source.is_zero() or self.target.is_zero()

    def plus(self, other: SymbolicMorphism) -> SymbolicMorphism:
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for addition.")
        return self._sum(self._signed_terms(1), other._signed_terms(1))

    def minus(self, other: SymbolicMorphism) -> SymbolicMorphism:
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for subtraction.")
        return self._sum(self._signed_terms(1), other._signed_terms(-1))

    def _signed_terms(self, sign: int) -> tuple:
        if self.is_zero():
            return ()
        if self._op == "sum":
            return tuple((s * sign, m) for s, m in self._parts)
        return ((sign, self),)

    def _sum(self, leftTerms: tuple, rightTerms: tuple) -> SymbolicMorphism:
        terms = list(leftTerms)
        for sign, m in rightTerms:
            cancelled = False
            for idx, (s, existing) in enumerate(terms):
                if s == -sign and existing.compare(m):
                    del terms[idx]
                    cancelled = True
                    break
            if not cancelled:
                terms.append((sign, m))
        if not terms:
            return SymbolicMorphism.zero(self.source, self.target)
        if len(terms) == 1 and terms[0][0] == 1:
            return terms[0][1]
        return SymbolicMorphism("sum", self.source, self.target, parts=tuple(terms))

    def times(self, other: SymbolicMorphism) -> SymbolicMorphism:
        """
        Composition self . other : other.source -> self.target. Rewrites (f (x) g) . (h (x) i) to
        (f.h) (x) (g.i), and likewise for (+), whenever both sides are literal (x)/(+) nodes of the
        same arity - the functoriality identities from the task - and eliminates identity/zero
        factors, including at the seam where two flattened compose-chains meet (e.g. a projection
        meeting an injection, see _injections/_projections in chaincomplex.py); anything left over
        that doesn't reduce this way is kept as an explicit chain of factors.
        """
        if not self.source.compare(other.target):
            raise ValueError("Source of self must match target of other for composition.")
        direct = self._simplify_pair(other)
        if direct is not None:
            return direct

        selfFactors = list(self._parts) if self._op == "compose" else [self]
        otherFactors = list(other._parts) if other._op == "compose" else [other]
        while selfFactors and otherFactors:
            fused = selfFactors[-1]._simplify_pair(otherFactors[0])
            if fused is None:
                break
            if fused.is_zero():
                return SymbolicMorphism.zero(other.source, self.target)
            selfFactors[-1] = fused
            otherFactors.pop(0)

        factors = selfFactors + otherFactors
        if len(factors) == 1:
            return factors[0]
        return SymbolicMorphism("compose", other.source, self.target, parts=tuple(factors))

    def _simplify_pair(self, other: SymbolicMorphism):
        """
        Tries to reduce self . other (both assumed non-compose, or treated as opaque units) to
        something simpler than a fresh 2-factor compose node; returns None if nothing applies, in
        which case the caller falls back to (or extends) an explicit compose chain.
        """
        if self._op == "identity":
            return other
        if other._op == "identity":
            return self
        if self.is_zero() or other.is_zero():
            return SymbolicMorphism.zero(other.source, self.target)
        if self._op == "sum" or other._op == "sum":
            # distribute composition over addition: (sum a_i) . (sum b_j) = sum a_i . b_j - needed
            # so block-matrix sums (built from injections/projections) actually expand into
            # per-block products instead of staying opaque.
            result = SymbolicMorphism.zero(other.source, self.target)
            for sSign, sTerm in self._signed_terms(1):
                for oSign, oTerm in other._signed_terms(1):
                    product = sTerm.times(oTerm)
                    result = result.plus(product) if sSign * oSign == 1 else result.minus(product)
            return result
        if self._op in ("otimes", "oplus") and other._op == self._op and len(self._parts) == len(other._parts):
            pieces = [f.times(g) for f, g in zip(self._parts, other._parts)]
            total = pieces[0]
            for piece in pieces[1:]:
                total = getattr(total, self._op)(piece)
            return total
        return None

    def _combine(self, op: str, other: SymbolicMorphism) -> SymbolicMorphism:
        if not isinstance(other, SymbolicMorphism):
            raise ValueError("other unexpected class object.")
        # the trivial 0->0 zero morphism is the identity element for oplus/otimes-folding (as
        # opposed to a "real" zero morphism between nonzero objects, which must be kept - it
        # occupies a genuine block); this is what lets injections/projections built by folding
        # mostly-zero pieces (see _injections/_projections in chaincomplex.py) collapse cleanly.
        # Parts are never eagerly merged just because both operands happen to be zero (that would
        # depend on fold order and could make two oplus-foldings of the same blocks structurally
        # diverge) - is_zero() already recognizes an all-zero-parts node as zero regardless.
        if self.is_zero() and self.source.is_zero() and self.target.is_zero():
            return other
        if other.is_zero() and other.source.is_zero() and other.target.is_zero():
            return self
        newSource = getattr(self.source, op)(other.source)
        newTarget = getattr(self.target, op)(other.target)
        selfParts = self._parts if self._op == op else (self,)
        otherParts = other._parts if other._op == op else (other,)
        return SymbolicMorphism(op, newSource, newTarget, parts=selfParts + otherParts)

    def oplus(self, other: SymbolicMorphism) -> SymbolicMorphism:
        return self._combine("oplus", other)

    def otimes(self, other: SymbolicMorphism) -> SymbolicMorphism:
        return self._combine("otimes", other)

    @classmethod
    def _block_morphism(cls, sourceBlocks: list[SymbolicObject], targetBlocks: list[SymbolicObject], entries: dict) -> MatrixMorphism:
        """
        Redirects to MatrixMorphism._block_morphism instead of the generic Morphism
        implementation this would otherwise inherit: the generic injections/projections
        construction is exactly correct but leaves every entry an unsimplified
        "iota_i . f . pi_j" compose chain for this purely formal category (nothing collapses that
        back to just f), where MatrixMorphism's real matrix-of-entries representation (backed by
        sympy) renders and composes far better - see MatrixMorphism's class docstring.
        """
        return MatrixMorphism._block_morphism(sourceBlocks, targetBlocks, entries)

    def compare(self, other: Morphism) -> bool:
        if not isinstance(other, SymbolicMorphism) or self._op != other._op:
            return False
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            return False
        if self._op == "atom":
            return self._name == other._name
        if self._op in ("compose", "oplus", "otimes"):
            return len(self._parts) == len(other._parts) and all(
                p.compare(q) for p, q in zip(self._parts, other._parts)
            )
        if self._op == "sum":
            remaining = list(other._parts)
            for sign, m in self._parts:
                match = next((idx for idx, (s, o) in enumerate(remaining) if s == sign and m.compare(o)), None)
                if match is None:
                    return False
                del remaining[match]
            return not remaining
        return True

    def dual(self) -> SymbolicMorphism:
        if self._op == "compose":
            factors = tuple(f.dual() for f in reversed(self._parts))
            return SymbolicMorphism("compose", self.target.dual(), self.source.dual(), parts=factors)
        if self._op in ("oplus", "otimes"):
            parts = tuple(p.dual() for p in self._parts)
            return SymbolicMorphism(self._op, self.source.dual(), self.target.dual(), parts=parts)
        if self._op == "sum":
            parts = tuple((sign, m.dual()) for sign, m in self._parts)
            return SymbolicMorphism("sum", self.source.dual(), self.target.dual(), parts=parts)
        if self._op == "atom":
            return SymbolicMorphism("atom", self.target.dual(), self.source.dual(), name=self._name + "^*")
        return SymbolicMorphism(self._op, self.target.dual(), self.source.dual())

    def replace(self, old: SymbolicMorphism, new: SymbolicMorphism) -> SymbolicMorphism:
        """
        Structural substitution: returns a copy of self with every subexpression that compares
        equal to old replaced by new. The single mechanism for both relabeling a map for nicer
        LaTeX output, and for declaring a composite known to vanish/simplify (replace it with
        SymbolicMorphism.zero(...) or with a cleaner equivalent) after computing a result.
        """
        if self.compare(old):
            return new
        if self._op in ("compose", "oplus", "otimes"):
            parts = tuple(p.replace(old, new) for p in self._parts)
            return SymbolicMorphism(self._op, self.source, self.target, parts=parts, name=self._name)
        if self._op == "sum":
            parts = tuple((sign, m.replace(old, new)) for sign, m in self._parts)
            return SymbolicMorphism("sum", self.source, self.target, parts=parts)
        return self


def _object_parts(obj: SymbolicObject) -> list:
    """
    The block decomposition of a SymbolicObject for matrix purposes: the parts of an oplus node,
    or a single-element list for anything else (atom, identity, zero) - so a 1x1 MatrixMorphism
    can represent a plain (non-oplus) map without special-casing it everywhere.
    """
    if obj._op == "oplus":
        return list(obj._parts)
    return [obj]


def _fold_parts(parts: list[SymbolicObject]) -> SymbolicObject:
    total = parts[0]
    for part in parts[1:]:
        total = total.oplus(part)
    return total


def _describe_object(obj: SymbolicObject) -> str:
    """
    Lightweight, non-LaTeX description of a SymbolicObject for error messages (e.g.
    MatrixMorphism._shape_error) - full LaTeX rendering lives in latexexport.py, which is
    downstream of this module, so it can't be called from here without a circular import; these
    messages are developer-facing debug output, not diagram text, so a short structural summary is
    enough.
    """
    if obj._op == "atom":
        return obj._name
    if obj._op in ("oplus", "otimes"):
        return f"{obj._op}({len(obj._parts)} parts)"
    return obj._op


def _to_sympy(m: SymbolicMorphism):
    """
    Converts a SymbolicMorphism expression tree into a sympy expression built from
    noncommutative Symbols (one per atom name, so distinct atoms never accidentally collide or
    commute), with sympy multiplication kept in the same circle-notation order as
    SymbolicMorphism's own "compose parts are applied right-to-left" convention (m._parts =
    [f0, f1, ..., fn] means f0 . f1 . ... . fn, fn applied first) - _to_sympy(f0) * _to_sympy(f1)
    * ... in that same left-to-right order. That's what lets MatrixMorphism.times() implement
    composition as literal sympy Matrix multiplication self.matrix * other.matrix (see times()'s
    docstring), and what lets _entry_latex() print a Mul's .args directly without reordering them.

    Only ever called on a single block entry pulled out of a Grid (an atom, "zero", "identity", a
    compose chain of those, a sign-sum of those, or - e.g. for a tensor-product bicomplex's d0/d1,
    built as f (x) id / id (x) g - an otimes of those) - never on an oplus node, since
    MatrixMorphism represents block structure itself via the matrix, not via nested oplus nodes.

    An otimes node becomes a genuine sympy.physics.quantum.TensorProduct of its (recursively
    converted) legs, not one opaque symbol per whole expression: that's what lets
    tensor_product_simp (applied to every entry after +/-/* , see _simplify()) collapse
    (f (x) g) . (f' (x) g') into (f . f') (x) (g . g') the way an actual tensor-product-of-
    complexes composition should, instead of leaving two composed otimes block entries as an
    opaque, un-combinable product of two unrelated-looking symbols.
    """
    if m._op == "atom":
        return sympy.Symbol(m._name, commutative=False)
    if m._op == "identity":
        return sympy.Integer(1)
    if m._op == "zero":
        return sympy.Integer(0)
    if m._op == "compose":
        result = sympy.Integer(1)
        for factor in m._parts:
            result = result * _to_sympy(factor)
        return result
    if m._op == "sum":
        return sum((_to_sympy(term) if sign == 1 else -_to_sympy(term)) for sign, term in m._parts)
    if m._op == "otimes":
        return TensorProduct(*(_to_sympy(part) for part in m._parts))
    raise ValueError(f"Cannot convert a {m._op!r} SymbolicMorphism node to a matrix entry directly.")


def _simplify_entry(expr):
    """
    Canonical form for a single matrix entry after +/-/* : sympy.expand() (distributes sums over
    products, the same as before TensorProduct entries existed) followed by tensor_product_simp on
    each additive term that actually contains a TensorProduct - collapsing composed tensor-product
    factors, e.g. (f (x) g) * (f' (x) g') -> (f . f') (x) (g . g') (see _to_sympy's otimes case).
    tensor_product_simp only accepts a bare Mul of TensorProducts, so a term is left untouched if
    it doesn't have that shape (e.g. a plain scalar/atom term with no TensorProduct in it at all).
    """
    expanded = sympy.expand(expr)
    terms = expanded.args if isinstance(expanded, sympy.Add) else (expanded,)
    simplified = []
    for term in terms:
        if term.has(TensorProduct) and isinstance(term, sympy.Mul):
            try:
                term = tensor_product_simp(term)
            except TypeError:
                pass
        simplified.append(term)
    return sympy.Add(*simplified)


def _simplify_matrix(matrix: sympy.Matrix) -> sympy.Matrix:
    return matrix.applyfunc(_simplify_entry)


class MatrixMorphism(Morphism):
    """
    A morphism between two direct sums, oplus(sourceParts) -> oplus(targetParts), represented as
    a sympy.Matrix of entries (one sympy expression per (target part, source part) pair) instead
    of SymbolicMorphism's own oplus-of-injection/atom/projection-compose-chains representation -
    see Morphism._block_morphism (category.py), whose generic injection/projection construction is
    exactly correct but leaves those chains entirely unsimplified for a purely symbolic category
    (nothing there ever collapses "iota_i . f . pi_j" back down to just f in its (i, j) slot).
    Building the matrix directly from the sparse block entries, and letting sympy's own
    polynomial/noncommutative arithmetic do +/- and composition, sidesteps that: it composes via
    real matrix multiplication and gets sympy's mature zero-cancellation for free.

    Convention: matrix[i][j] is the block sourceParts[j] -> targetParts[i] (rows = target parts,
    columns = source parts) - the usual "rows = target" convention for the matrix of a linear map
    (so that e.g. row i reads as "targetParts[i] = sum_j matrix[i][j] . sourceParts[j]").

    An alternate representation for SymbolicMorphism itself, not a separate category: only used
    for the SymbolicMorphism category, reached via SymbolicMorphism._block_morphism (which
    redirects here instead of inheriting the generic Morphism implementation) and grid.py's
    block_sum; every other category keeps using the generic injection/projection construction
    unchanged. It's deliberately not a full drop-in replacement for SymbolicMorphism -
    otimes()/dual() below are unimplemented because nothing in the pipeline ever needs them on an
    already block-assembled morphism: tensor products and duals are always built from plain
    SymbolicMorphism atoms/trees first (via SymbolicMorphism.otimes()/.dual(), exercised
    throughout chaincomplex.py's ChainComplex.otimes()/dual() and homotopy.py), and only the
    fully-assembled result is ever converted into a MatrixMorphism (via _block_morphism/
    block_sum) - past that point, a MatrixMorphism is only ever combined with other MatrixMorphisms
    via plus/minus/times/oplus.
    """
    verifiable = False

    def __init__(self, sourceParts: list[SymbolicObject], targetParts: list[SymbolicObject], matrix: sympy.Matrix):
        self.sourceParts = list(sourceParts)
        self.targetParts = list(targetParts)
        self.matrix = matrix

    @property
    def source(self) -> SymbolicObject:
        return _fold_parts(self.sourceParts)

    @property
    def target(self) -> SymbolicObject:
        return _fold_parts(self.targetParts)

    @classmethod
    def _block_morphism(cls, sourceBlocks: list[SymbolicObject], targetBlocks: list[SymbolicObject], entries: dict) -> MatrixMorphism:
        """
        Builds oplus(sourceBlocks) -> oplus(targetBlocks) from a sparse {(i, j): SymbolicMorphism}
        dict of block entries, block (i, j): sourceBlocks[j] -> targetBlocks[i] - the same
        signature/convention as every other category's Morphism._block_morphism, overridden here
        (rather than inherited) since the generic injections/projections construction would leave
        every entry an unsimplified "iota_i . f . pi_j" compose chain for a purely formal category
        (nothing collapses that back to just f), and since MatrixMorphism.zero()'s unspecified
        side isn't a true dimension-0 identity for oplus (see oplusblock()'s docstring) so the
        generic zero-padding trick would corrupt block shapes here too. Building the matrix
        directly from the sparse entries sidesteps both problems at once.
        """
        matrix = sympy.zeros(len(targetBlocks), len(sourceBlocks))
        for (targetIndex, sourceIndex), component in entries.items():
            matrix[targetIndex, sourceIndex] = _to_sympy(component)
        return cls(sourceBlocks, targetBlocks, matrix)

    @classmethod
    def diagonal(cls, pieces: list[SymbolicMorphism]) -> MatrixMorphism:
        """
        Block-diagonal MatrixMorphism oplus(p.source for p in pieces) -> oplus(p.target for p in
        pieces), matrix[i][i] = pieces[i], every off-diagonal entry zero - for block_sum() in
        grid.py, whose per-row (projection, inclusion, homotopy) components only ever map a row to
        that same row, never across rows.
        """
        sourceParts = [p.source for p in pieces]
        targetParts = [p.target for p in pieces]
        matrix = sympy.zeros(len(pieces), len(pieces))
        for i, piece in enumerate(pieces):
            matrix[i, i] = _to_sympy(piece)
        return cls(sourceParts, targetParts, matrix)

    @classmethod
    def identity(cls, sourcetarget: SymbolicObject) -> MatrixMorphism:
        parts = _object_parts(sourcetarget)
        return cls(parts, parts, sympy.eye(len(parts)))

    @classmethod
    def zero(cls, source: SymbolicObject = None, target: SymbolicObject = None) -> MatrixMorphism:
        sourceParts = _object_parts(source) if source is not None else [SymbolicObject.zero()]
        targetParts = _object_parts(target) if target is not None else [SymbolicObject.zero()]
        return cls(sourceParts, targetParts, sympy.zeros(len(targetParts), len(sourceParts)))

    @classmethod
    def zero_blocks(cls, sourceParts: list[SymbolicObject], targetParts: list[SymbolicObject]) -> MatrixMorphism:
        """
        Zero morphism oplus(sourceParts) -> oplus(targetParts) with the block shape given
        explicitly, rather than reconstructed via _object_parts() from an already-folded object -
        for callers (e.g. Grid.homotopy_section_from_grid's Ydifferentials) that need the result to
        keep exactly the same per-row block shape as the _block_morphism-built MatrixMorphisms it
        will later be combined with, which zero(source, target) can't guarantee once folding an
        oplus with a genuinely zero summand has already collapsed that summand out of the object.
        """
        return cls(sourceParts, targetParts, sympy.zeros(len(targetParts), len(sourceParts)))

    @property
    def morphism(self):
        return self

    def _check_structure(self):
        return True

    def kind(self):
        return type(self).__name__

    def _shape_error(self, other: MatrixMorphism, op: str):
        raise ValueError(
            f"Cannot {op}: source/target block shapes do not match "
            f"({_describe_object(self.source)} -> {_describe_object(self.target)} vs "
            f"{_describe_object(other.source)} -> {_describe_object(other.target)})."
        )

    def plus(self, other: Morphism) -> MatrixMorphism:
        if not isinstance(other, MatrixMorphism):
            # the only cross-type case this pipeline produces: a literal SymbolicMorphism.zero()
            # placeholder (e.g. Grid.homotopy_section_from_grid's Ydifferentials) added to a real
            # MatrixMorphism - adding zero is always a no-op, regardless of its own block shape.
            if isinstance(other, SymbolicMorphism) and other.is_zero():
                return self
            raise TypeError(f"Cannot add a MatrixMorphism and a {type(other).__name__} directly.")
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            self._shape_error(other, "add")
        return MatrixMorphism(self.sourceParts, self.targetParts, _simplify_matrix(self.matrix + other.matrix))

    def minus(self, other: Morphism) -> MatrixMorphism:
        if not isinstance(other, MatrixMorphism):
            if isinstance(other, SymbolicMorphism) and other.is_zero():
                return self
            raise TypeError(f"Cannot subtract a {type(other).__name__} from a MatrixMorphism directly.")
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            self._shape_error(other, "subtract")
        return MatrixMorphism(self.sourceParts, self.targetParts, _simplify_matrix(self.matrix - other.matrix))

    def times(self, other: Morphism) -> MatrixMorphism:
        """
        Composition self . other : other.source -> self.target, computed as literal sympy Matrix
        multiplication self.matrix * other.matrix.

        With the rows=target/cols=source convention, self.matrix is (|self.targetParts| x
        |self.sourceParts|) and other.matrix is (|other.targetParts| x |other.sourceParts|);
        composability requires other.target == self.source, i.e. other.targetParts and
        self.sourceParts are the shared contracted dimension - which sits on self.matrix's column
        axis and other.matrix's row axis, exactly the axes sympy's A*B contracts when A's column
        count matches B's row count. Entry-wise this relies on _to_sympy encoding "compose" in the
        same circle-notation order SymbolicMorphism itself uses: for entries f = self.matrix[i,k]
        (shared[k] -> self.targetParts[i]) and g = other.matrix[k,j] (other.sourceParts[j] ->
        shared[k]), the composite other.sourceParts[j] -> self.targetParts[i] is f . g (f after g)
        - exactly f*g under that circle-notation encoding, which is what sympy's own
        (self.matrix * other.matrix)[i, j] = sum_k self.matrix[i,k] * other.matrix[k,j] computes.
        """
        if not isinstance(other, MatrixMorphism):
            raise TypeError(
                f"Cannot compose a MatrixMorphism with a {type(other).__name__} directly "
                "(no plain-SymbolicMorphism operand is expected to reach times() in this pipeline)."
            )
        if not self.source.compare(other.target):
            raise ValueError("Source of self must match target of other for composition.")
        product = self.matrix * other.matrix
        return MatrixMorphism(other.sourceParts, self.targetParts, _simplify_matrix(product))

    def oplus(self, other: Morphism) -> MatrixMorphism:
        if not isinstance(other, MatrixMorphism):
            raise TypeError(f"Cannot oplus a MatrixMorphism and a {type(other).__name__} directly.")
        top = self.matrix.row_join(sympy.zeros(self.matrix.rows, other.matrix.cols))
        bottom = sympy.zeros(other.matrix.rows, self.matrix.cols).row_join(other.matrix)
        return MatrixMorphism(
            self.sourceParts + other.sourceParts, self.targetParts + other.targetParts, top.col_join(bottom)
        )

    def otimes(self, other: Morphism) -> MatrixMorphism:
        raise NotImplementedError("MatrixMorphism.otimes() is not implemented - not needed by the current pipeline.")

    @classmethod
    def oplusblock(cls, morphisms: list[list[MatrixMorphism]]) -> MatrixMorphism:
        """
        Assembles oplus_i source_i -> oplus_j target_j from a dense matrix of morphisms, block
        (j, i): source_i -> target_j (morphisms[j][i]). Every entry in column i must share the
        same source, every entry in row j the same target. Built directly via sympy.Matrix
        hstack/vstack on each entry's .matrix, rather than the generic Morphism.oplusblock/
        _injections/_projections construction: that generic route pads with cls.zero(source=obj)/
        cls.zero(target=obj) and folds via oplus assuming zero behaves as a true dimension-0
        identity for oplus (true for VectorSpaceF2/LaurentRing) - but MatrixMorphism.zero()'s
        unspecified side is a 1-part [SymbolicObject.zero()] placeholder, and .oplus() just
        concatenates sourceParts/targetParts lists rather than absorbing it, so every padding zero
        block would contribute a spurious extra row/column (the same wrinkle zero_blocks() already
        works around elsewhere in this file). Assembling the matrix directly sidesteps that
        entirely, and is exactly the reason MatrixMorphism exists in the first place (see class
        docstring): every entry stays a genuine sympy expression, never an unsimplified
        injection/projection compose chain.
        """
        numTargets = len(morphisms)
        numSources = len(morphisms[0])

        sources = [morphisms[0][i].source for i in range(numSources)]
        targets = [morphisms[j][0].target for j in range(numTargets)]

        for j in range(numTargets):
            for i in range(numSources):
                entry = morphisms[j][i]
                if not entry.source.compare(sources[i]):
                    raise ValueError(f"morphisms[{j}][{i}].source must match the shared source of column {i}.")
                if not entry.target.compare(targets[j]):
                    raise ValueError(f"morphisms[{j}][{i}].target must match the shared target of row {j}.")

        newSourceParts = [part for i in range(numSources) for part in morphisms[0][i].sourceParts]
        newTargetParts = [part for j in range(numTargets) for part in morphisms[j][0].targetParts]
        rows = [sympy.Matrix.hstack(*[entry.matrix for entry in row]) for row in morphisms]
        matrix = sympy.Matrix.vstack(*rows)
        return cls(newSourceParts, newTargetParts, matrix)

    def compare(self, other: Morphism) -> bool:
        if not isinstance(other, MatrixMorphism):
            return False
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            return False
        return _simplify_matrix(self.matrix - other.matrix).is_zero_matrix

    def is_zero(self) -> bool:
        return all(entry == 0 for entry in self.matrix)

    def is_empty(self) -> bool:
        return self.source.is_zero() or self.target.is_zero()

    def dual(self) -> MatrixMorphism:
        raise NotImplementedError("MatrixMorphism.dual() is not implemented - not needed by the current pipeline.")

    def replace(self, old: SymbolicMorphism, new: SymbolicMorphism) -> MatrixMorphism:
        """
        Structural substitution mirroring SymbolicMorphism.replace: returns a copy of self with
        every occurrence of `old` in each matrix entry replaced by `new`. Since a MatrixMorphism's
        entries are already the sympy expressions _to_sympy() would build from a SymbolicMorphism
        tree (not SymbolicMorphism trees themselves), the tree-walk substitution SymbolicMorphism.
        replace() does by hand is instead delegated to sympy's own .subs(), matching old/new
        converted through that same _to_sympy() so they line up with whatever subexpression shape
        old already has inside an entry (a bare atom Symbol, a Mul from a compose chain, a
        TensorProduct from an otimes, etc.) - then re-simplified the same way +/-/* results are.
        """
        oldExpr = _to_sympy(old)
        newExpr = _to_sympy(new)
        replaced = self.matrix.applyfunc(lambda entry: entry.subs(oldExpr, newExpr))
        return MatrixMorphism(self.sourceParts, self.targetParts, _simplify_matrix(replaced))
