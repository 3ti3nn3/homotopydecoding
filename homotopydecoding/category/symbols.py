from __future__ import annotations
import sympy
from sympy.physics.quantum import TensorProduct
from .category import Morphism, Object
from .. import toolbox


class SymbolicObject(Object):
    """
    Object of a purely formal category, used to manipulate chain complexes and grids algebraically and print them as
    LaTeX without a concrete realization. An object is a named atom, the zero object, the tensor unit (identity), or an
    oplus/otimes of a flat tuple of objects.
    """
    def __init__(self, op: str, parts: tuple = (), name: str = None):
        """
        Stores the node of the expression tree, use atom, zero, identity, oplus and otimes instead.

        PARAMETERS
            op (str): "atom", "zero", "identity", "oplus" or "otimes"
            parts (tuple[SymbolicObject]): the parts of an oplus/otimes node
            name (str | None): the name of an atom
        """
        self._op = op
        self._parts = parts
        self._name = name

    @classmethod
    def atom(cls, name: str) -> SymbolicObject:
        """
        PARAMETERS
            name (str): name of the object, e.g. 'A'
        RETURN
            atom (SymbolicObject): the named object
        """
        return cls("atom", name=name)

    @classmethod
    def identity(cls) -> SymbolicObject:
        """
        RETURN
            unit (SymbolicObject): the tensor unit
        """
        return cls("identity")

    @classmethod
    def zero(cls) -> SymbolicObject:
        """
        RETURN
            zero (SymbolicObject): the zero object
        """
        return cls("zero")

    @property
    def object(self) -> SymbolicObject:
        """
        RETURN
            object (SymbolicObject): self
        """
        return self

    # direct sums and tensor products
    def oplus(self, other: SymbolicObject) -> SymbolicObject:
        """
        PARAMETERS
            other (SymbolicObject): the second summand
        RETURN
            sum (SymbolicObject): self (+) other, flattened
        """
        return self._combine("oplus", other)

    def otimes(self, other: SymbolicObject) -> SymbolicObject:
        """
        PARAMETERS
            other (SymbolicObject): the second factor
        RETURN
            product (SymbolicObject): self (x) other, flattened
        """
        return self._combine("otimes", other)

    def _combine(self, op: str, other: SymbolicObject) -> SymbolicObject:
        """
        The flat oplus/otimes node of self and other, dropping the neutral element (zero for oplus, identity for otimes).

        PARAMETERS
            op (str): "oplus" or "otimes"
            other (SymbolicObject): the second operand
        RETURN
            combined (SymbolicObject): the flattened node
        """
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

    # comparison, duality and substitution
    def is_zero(self) -> bool:
        """
        RETURN
            zero (bool): True for the zero object
        """
        return self._op == "zero"

    def compare(self, other: Object) -> bool:
        """
        Whether other is the same expression tree.

        PARAMETERS
            other (Object): the object to compare with
        RETURN
            equal (bool): True if they agree
        """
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
        """
        The dual, with every atom A replaced by A^*.

        RETURN
            dual (SymbolicObject): the dual object
        """
        if self._op in ("oplus", "otimes"):
            return SymbolicObject(self._op, parts=tuple(p.dual() for p in self._parts))
        if self._op == "atom":
            return SymbolicObject("atom", name=self._name + "^*")
        return self

    def replace(self, old: SymbolicObject, new: SymbolicObject) -> SymbolicObject:
        """
        A copy with every subexpression equal to old replaced by new, e.g. to relabel objects for the LaTeX output.

        PARAMETERS
            old (SymbolicObject): the subexpression to replace
            new (SymbolicObject): its replacement
        RETURN
            replaced (SymbolicObject): the substituted object
        """
        if self.compare(old):
            return new
        if self._op in ("oplus", "otimes"):
            return SymbolicObject(self._op, parts=tuple(p.replace(old, new) for p in self._parts))
        return self


class SymbolicMorphism(Morphism):
    """
    Morphism of the formal category of SymbolicObject: a named atom, zero, identity, a composition (f0, f1, ...) meaning
    f0 . f1 . ..., an oplus/otimes of parts, or a sum of (sign, morphism) terms. Expressions are kept in a normal form
    by a few rewrite rules, but equalities cannot be proven, so verifiable is False.
    """
    verifiable = False

    def __init__(self, op: str, source: SymbolicObject, target: SymbolicObject, parts: tuple = (), name: str = None):
        """
        Stores the node of the expression tree, use atom, zero, identity and the operations instead.

        PARAMETERS
            op (str): "atom", "zero", "identity", "compose", "oplus", "otimes" or "sum"
            source (SymbolicObject): the source
            target (SymbolicObject): the target
            parts (tuple): the factors/parts, or the (sign, morphism) terms of a sum
            name (str | None): the name of an atom
        """
        self.source = source
        self.target = target
        self._op = op
        self._parts = parts
        self._name = name

    @classmethod
    def atom(cls, name: str, source: SymbolicObject, target: SymbolicObject) -> SymbolicMorphism:
        """
        PARAMETERS
            name (str): name of the map, e.g. 'f'
            source (SymbolicObject): the source
            target (SymbolicObject): the target
        RETURN
            atom (SymbolicMorphism): the named map source -> target
        """
        return cls("atom", source, target, name=name)

    @classmethod
    def identity(cls, sourcetarget: SymbolicObject) -> SymbolicMorphism:
        """
        PARAMETERS
            sourcetarget (SymbolicObject): source and target
        RETURN
            identity (SymbolicMorphism): id
        """
        return cls("identity", sourcetarget, sourcetarget)

    @classmethod
    def zero(cls, source: SymbolicObject = None, target: SymbolicObject = None) -> SymbolicMorphism:
        """
        PARAMETERS
            source (SymbolicObject | None): the source, the zero object if None
            target (SymbolicObject | None): the target, the zero object if None
        RETURN
            zero (SymbolicMorphism): 0
        """
        if source is None:
            source = SymbolicObject.zero()
        if target is None:
            target = SymbolicObject.zero()
        return cls("zero", source, target)

    @property
    def morphism(self):
        """
        RETURN
            morphism (SymbolicMorphism): self
        """
        return self

    def _check_structure(self):
        """
        Nothing to check for a formal morphism.

        RETURN
            ok (bool): True
        """
        return True

    def kind(self):
        """
        RETURN
            kind (str): name of the class
        """
        return type(self).__name__

    # arithmetic
    def plus(self, other: SymbolicMorphism) -> SymbolicMorphism:
        """
        PARAMETERS
            other (SymbolicMorphism): map with the same source and target
        RETURN
            sum (SymbolicMorphism): self + other, with cancelling terms removed
        """
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for addition.")
        return self._sum(self._signed_terms(1), other._signed_terms(1))

    def minus(self, other: SymbolicMorphism) -> SymbolicMorphism:
        """
        PARAMETERS
            other (SymbolicMorphism): map with the same source and target
        RETURN
            difference (SymbolicMorphism): self - other, with cancelling terms removed
        """
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for subtraction.")
        return self._sum(self._signed_terms(1), other._signed_terms(-1))

    def _signed_terms(self, sign: int) -> tuple:
        """
        The terms of self as a sum, each multiplied by sign.

        PARAMETERS
            sign (int): +1 or -1
        RETURN
            terms (tuple[tuple[int, SymbolicMorphism]]): (sign, morphism) pairs, empty for zero
        """
        if self.is_zero():
            return ()
        if self._op == "sum":
            return tuple((s * sign, m) for s, m in self._parts)
        return ((sign, self),)

    def _sum(self, leftTerms: tuple, rightTerms: tuple) -> SymbolicMorphism:
        """
        The sum of two lists of signed terms, cancelling equal terms of opposite sign.

        PARAMETERS
            leftTerms (tuple): (sign, morphism) pairs
            rightTerms (tuple): (sign, morphism) pairs
        RETURN
            sum (SymbolicMorphism): zero, a single term, or a sum node
        """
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
        Composition self . other, eliminating identities and zeros, distributing over sums and rewriting
        (f (x) g) . (h (x) i) = (f.h) (x) (g.i) (likewise for (+)), also where two composition chains meet. What does
        not reduce stays an explicit chain of factors.

        PARAMETERS
            other (SymbolicMorphism): map whose target is the source of self
        RETURN
            composition (SymbolicMorphism): self . other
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
        Reduces self . other by the rewrite rules of times, treating both as single factors.

        PARAMETERS
            other (SymbolicMorphism): the map applied first
        RETURN
            simplified (SymbolicMorphism | None): the reduced composition, None if no rule applies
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

    # direct sums, tensor products and block morphisms
    def oplus(self, other: SymbolicMorphism) -> SymbolicMorphism:
        """
        PARAMETERS
            other (SymbolicMorphism): the second summand
        RETURN
            sum (SymbolicMorphism): self (+) other, flattened
        """
        return self._combine("oplus", other)

    def otimes(self, other: SymbolicMorphism) -> SymbolicMorphism:
        """
        PARAMETERS
            other (SymbolicMorphism): the second factor
        RETURN
            product (SymbolicMorphism): self (x) other, flattened
        """
        return self._combine("otimes", other)

    def _combine(self, op: str, other: SymbolicMorphism) -> SymbolicMorphism:
        """
        The flat oplus/otimes node of self and other, dropping the trivial zero map 0 -> 0. Zero maps between nonzero
        objects are kept, since they occupy a block.

        PARAMETERS
            op (str): "oplus" or "otimes"
            other (SymbolicMorphism): the second operand
        RETURN
            combined (SymbolicMorphism): the flattened node
        """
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

    @classmethod
    def _block_morphism(cls, sourceBlocks: list[SymbolicObject], targetBlocks: list[SymbolicObject], entries: dict) -> MatrixMorphism:
        """
        Builds block morphisms as MatrixMorphism, since the generic construction leaves every entry an unsimplified
        chain iota_i . f . pi_j in this formal category.

        PARAMETERS
            sourceBlocks (list[SymbolicObject]): the summands of the source
            targetBlocks (list[SymbolicObject]): the summands of the target
            entries (dict): {(i, j): sourceBlocks[j] -> targetBlocks[i]}, missing entries are zero
        RETURN
            block (MatrixMorphism): the block morphism
        """
        return MatrixMorphism._block_morphism(sourceBlocks, targetBlocks, entries)

    # comparison
    def is_zero(self) -> bool:
        """
        Whether self is zero: a zero node, an oplus/otimes of zeros, an empty sum, or a composition with a zero factor.

        RETURN
            zero (bool): True if self is zero by these rules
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
        """
        RETURN
            empty (bool): True if source or target is the zero object
        """
        return self.source.is_zero() or self.target.is_zero()

    def compare(self, other: Morphism) -> bool:
        """
        Whether other is the same expression tree, with the terms of a sum in any order.

        PARAMETERS
            other (Morphism): the map to compare with
        RETURN
            equal (bool): True if they agree
        """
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

    # duality and substitution
    def dual(self) -> SymbolicMorphism:
        """
        The dual map, reversing compositions and replacing every atom f by f^*.

        RETURN
            dual (SymbolicMorphism): target^* -> source^*
        """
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
        A copy with every subexpression equal to old replaced by new. Used to relabel maps for the LaTeX output and to
        declare composites known to vanish or simplify.

        PARAMETERS
            old (SymbolicMorphism): the subexpression to replace
            new (SymbolicMorphism): its replacement
        RETURN
            replaced (SymbolicMorphism): the substituted map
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


class MatrixMorphism(Morphism):
    """
    Block form oplus(sourceParts) -> oplus(targetParts) of a SymbolicMorphism, as a sympy matrix with matrix[i, j] the
    block sourceParts[j] -> targetParts[i]. Sympy's noncommutative arithmetic then simplifies sums and compositions,
    which the generic iota_i . f . pi_j construction cannot. Only used for block assembled symbolic morphisms, which
    are combined by plus, minus, times and oplus, so otimes and dual are not implemented.
    """
    verifiable = False

    def __init__(self, sourceParts: list[SymbolicObject], targetParts: list[SymbolicObject], matrix: sympy.Matrix):
        """
        PARAMETERS
            sourceParts (list[SymbolicObject]): the summands of the source
            targetParts (list[SymbolicObject]): the summands of the target
            matrix (sympy.Matrix): the blocks, shape (len(targetParts), len(sourceParts))
        """
        self.sourceParts = list(sourceParts)
        self.targetParts = list(targetParts)
        self.matrix = matrix

    @classmethod
    def _block_morphism(cls, sourceBlocks: list[SymbolicObject], targetBlocks: list[SymbolicObject], entries: dict) -> MatrixMorphism:
        """
        The block morphism with the given entries, built directly as a matrix. This avoids the unsimplified chains of the
        generic construction and the zero padding, which would add spurious blocks here (see oplusblock).

        PARAMETERS
            sourceBlocks (list[SymbolicObject]): the summands of the source
            targetBlocks (list[SymbolicObject]): the summands of the target
            entries (dict): {(i, j): SymbolicMorphism sourceBlocks[j] -> targetBlocks[i]}, missing entries are zero
        RETURN
            block (MatrixMorphism): the block morphism
        """
        matrix = sympy.zeros(len(targetBlocks), len(sourceBlocks))
        for (targetIndex, sourceIndex), component in entries.items():
            matrix[targetIndex, sourceIndex] = cls._to_sympy(component)
        return cls(sourceBlocks, targetBlocks, matrix)

    @classmethod
    def diagonal(cls, pieces: list[SymbolicMorphism]) -> MatrixMorphism:
        """
        The block diagonal morphism with matrix[i, i] = pieces[i], used by Grid.block_sum whose components map every
        row to itself.

        PARAMETERS
            pieces (list[SymbolicMorphism]): the diagonal blocks
        RETURN
            diagonal (MatrixMorphism): oplus(p.source) -> oplus(p.target)
        """
        sourceParts = [p.source for p in pieces]
        targetParts = [p.target for p in pieces]
        matrix = sympy.zeros(len(pieces), len(pieces))
        for i, piece in enumerate(pieces):
            matrix[i, i] = cls._to_sympy(piece)
        return cls(sourceParts, targetParts, matrix)

    @classmethod
    def identity(cls, sourcetarget: SymbolicObject) -> MatrixMorphism:
        """
        PARAMETERS
            sourcetarget (SymbolicObject): source and target, split into its oplus parts
        RETURN
            identity (MatrixMorphism): the identity matrix
        """
        parts = cls._object_parts(sourcetarget)
        return cls(parts, parts, sympy.eye(len(parts)))

    @classmethod
    def zero(cls, source: SymbolicObject = None, target: SymbolicObject = None) -> MatrixMorphism:
        """
        PARAMETERS
            source (SymbolicObject | None): the source, split into its oplus parts, the zero object if None
            target (SymbolicObject | None): the target, split into its oplus parts, the zero object if None
        RETURN
            zero (MatrixMorphism): the zero matrix
        """
        sourceParts = cls._object_parts(source) if source is not None else [SymbolicObject.zero()]
        targetParts = cls._object_parts(target) if target is not None else [SymbolicObject.zero()]
        return cls(sourceParts, targetParts, sympy.zeros(len(targetParts), len(sourceParts)))

    @classmethod
    def zero_blocks(cls, sourceParts: list[SymbolicObject], targetParts: list[SymbolicObject]) -> MatrixMorphism:
        """
        The zero morphism with explicitly given blocks, unlike zero, which loses blocks of zero summands that folding
        already collapsed. Used e.g. by Grid.homotopy_section_from_grid to match _block_morphism results.

        PARAMETERS
            sourceParts (list[SymbolicObject]): the summands of the source
            targetParts (list[SymbolicObject]): the summands of the target
        RETURN
            zero (MatrixMorphism): the zero matrix
        """
        return cls(sourceParts, targetParts, sympy.zeros(len(targetParts), len(sourceParts)))

    @property
    def source(self) -> SymbolicObject:
        """
        RETURN
            source (SymbolicObject): oplus of the source parts
        """
        return self._fold_parts(self.sourceParts)

    @property
    def target(self) -> SymbolicObject:
        """
        RETURN
            target (SymbolicObject): oplus of the target parts
        """
        return self._fold_parts(self.targetParts)

    @property
    def morphism(self):
        """
        RETURN
            morphism (MatrixMorphism): self
        """
        return self

    def _check_structure(self):
        """
        Nothing to check for a formal morphism.

        RETURN
            ok (bool): True
        """
        return True

    def kind(self):
        """
        RETURN
            kind (str): name of the class
        """
        return type(self).__name__

    # conversion between symbolic objects/morphisms and blocks/matrix entries
    @staticmethod
    def _object_parts(obj: SymbolicObject) -> list:
        """
        The blocks of an object: the parts of an oplus node, otherwise the object itself.

        PARAMETERS
            obj (SymbolicObject): the object
        RETURN
            parts (list[SymbolicObject]): the blocks
        """
        if obj._op == "oplus":
            return list(obj._parts)
        return [obj]

    @staticmethod
    def _fold_parts(parts: list[SymbolicObject]) -> SymbolicObject:
        """
        The direct sum of the blocks.

        PARAMETERS
            parts (list[SymbolicObject]): the blocks, at least one
        RETURN
            sum (SymbolicObject): parts[0] (+) parts[1] (+) ...
        """
        total = parts[0]
        for part in parts[1:]:
            total = total.oplus(part)
        return total

    @staticmethod
    def _to_sympy(m: SymbolicMorphism):
        """
        A matrix entry as sympy expression: atoms are noncommutative symbols, compositions products in the same order
        (so matrix multiplication composes), sums sums, and otimes nodes TensorProducts (so tensor_product_simp can
        combine them). oplus nodes are not allowed, since blocks are represented by the matrix.

        PARAMETERS
            m (SymbolicMorphism): a single block entry
        RETURN
            expr (sympy.Expr): the entry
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
                result = result * MatrixMorphism._to_sympy(factor)
            return result
        if m._op == "sum":
            return sum((MatrixMorphism._to_sympy(term) if sign == 1 else -MatrixMorphism._to_sympy(term)) for sign, term in m._parts)
        if m._op == "otimes":
            return TensorProduct(*(MatrixMorphism._to_sympy(part) for part in m._parts))
        raise ValueError(f"Cannot convert a {m._op!r} SymbolicMorphism node to a matrix entry directly.")

    # arithmetic
    def plus(self, other: Morphism) -> MatrixMorphism:
        """
        Sum of the matrices, where adding a SymbolicMorphism zero placeholder returns self.

        PARAMETERS
            other (Morphism): MatrixMorphism with the same blocks, or a zero SymbolicMorphism
        RETURN
            sum (MatrixMorphism): self + other
        """
        if not isinstance(other, MatrixMorphism):
            # the only cross-type case this pipeline produces: a literal SymbolicMorphism.zero()
            # placeholder (e.g. Grid.homotopy_section_from_grid's Ydifferentials) added to a real
            # MatrixMorphism - adding zero is always a no-op, regardless of its own block shape.
            if isinstance(other, SymbolicMorphism) and other.is_zero():
                return self
            raise TypeError(f"Cannot add a MatrixMorphism and a {type(other).__name__} directly.")
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            self._shape_error(other, "add")
        return MatrixMorphism(self.sourceParts, self.targetParts, toolbox.simplify_tensor_matrix(self.matrix + other.matrix))

    def minus(self, other: Morphism) -> MatrixMorphism:
        """
        Difference of the matrices, where subtracting a SymbolicMorphism zero placeholder returns self.

        PARAMETERS
            other (Morphism): MatrixMorphism with the same blocks, or a zero SymbolicMorphism
        RETURN
            difference (MatrixMorphism): self - other
        """
        if not isinstance(other, MatrixMorphism):
            if isinstance(other, SymbolicMorphism) and other.is_zero():
                return self
            raise TypeError(f"Cannot subtract a {type(other).__name__} from a MatrixMorphism directly.")
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            self._shape_error(other, "subtract")
        return MatrixMorphism(self.sourceParts, self.targetParts, toolbox.simplify_tensor_matrix(self.matrix - other.matrix))

    def times(self, other: Morphism) -> MatrixMorphism:
        """
        Composition self . other as the matrix product self.matrix * other.matrix. This works since _to_sympy writes
        compositions in the same order, so entry (i, j) is sum_k self[i, k] . other[k, j].

        PARAMETERS
            other (Morphism): MatrixMorphism whose target is the source of self
        RETURN
            composition (MatrixMorphism): self . other
        """
        if not isinstance(other, MatrixMorphism):
            raise TypeError(
                f"Cannot compose a MatrixMorphism with a {type(other).__name__} directly "
                "(no plain-SymbolicMorphism operand is expected to reach times() in this pipeline)."
            )
        if not self.source.compare(other.target):
            raise ValueError("Source of self must match target of other for composition.")
        product = self.matrix * other.matrix
        return MatrixMorphism(other.sourceParts, self.targetParts, toolbox.simplify_tensor_matrix(product))

    def _shape_error(self, other: MatrixMorphism, op: str):
        """
        Raises a ValueError describing the mismatching blocks of self and other.

        PARAMETERS
            other (MatrixMorphism): the other operand
            op (str): the failed operation, e.g. "add"
        """
        raise ValueError(
            f"Cannot {op}: source/target block shapes do not match "
            f"({self._describe_object(self.source)} -> {self._describe_object(self.target)} vs "
            f"{self._describe_object(other.source)} -> {self._describe_object(other.target)})."
        )

    @staticmethod
    def _describe_object(obj: SymbolicObject) -> str:
        """
        Short plain text description of an object for error messages, since latexexport cannot be imported here.

        PARAMETERS
            obj (SymbolicObject): the object
        RETURN
            description (str): the name of an atom, or the operation and number of parts
        """
        if obj._op == "atom":
            return obj._name
        if obj._op in ("oplus", "otimes"):
            return f"{obj._op}({len(obj._parts)} parts)"
        return obj._op

    # direct sums and tensor products
    def oplus(self, other: Morphism) -> MatrixMorphism:
        """
        PARAMETERS
            other (Morphism): the second summand, a MatrixMorphism
        RETURN
            sum (MatrixMorphism): the block diagonal map self (+) other
        """
        if not isinstance(other, MatrixMorphism):
            raise TypeError(f"Cannot oplus a MatrixMorphism and a {type(other).__name__} directly.")
        top = self.matrix.row_join(sympy.zeros(self.matrix.rows, other.matrix.cols))
        bottom = sympy.zeros(other.matrix.rows, self.matrix.cols).row_join(other.matrix)
        return MatrixMorphism(
            self.sourceParts + other.sourceParts, self.targetParts + other.targetParts, top.col_join(bottom)
        )

    @classmethod
    def oplusblock(cls, morphisms: list[list[MatrixMorphism]]) -> MatrixMorphism:
        """
        The block morphism of a dense matrix of morphisms, morphisms[j][i]: source_i -> target_j, stacked directly. The
        generic construction would pad with zero maps whose placeholder block adds a spurious row or column here.

        PARAMETERS
            morphisms (list[list[MatrixMorphism]]): the blocks, with the same source per column and target per row
        RETURN
            block (MatrixMorphism): (+)_i source_i -> (+)_j target_j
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

    def otimes(self, other: Morphism) -> MatrixMorphism:
        """
        Not implemented, tensor products are built from SymbolicMorphism before assembling blocks.
        """
        raise NotImplementedError("MatrixMorphism.otimes() is not implemented - not needed by the current pipeline.")

    # comparison
    def compare(self, other: Morphism) -> bool:
        """
        Whether other has the same blocks and the difference of the matrices simplifies to zero.

        PARAMETERS
            other (Morphism): the map to compare with
        RETURN
            equal (bool): True if they agree
        """
        if not isinstance(other, MatrixMorphism):
            return False
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            return False
        return toolbox.simplify_tensor_matrix(self.matrix - other.matrix).is_zero_matrix

    def is_zero(self) -> bool:
        """
        RETURN
            zero (bool): True if every entry is 0
        """
        return all(entry == 0 for entry in self.matrix)

    def is_empty(self) -> bool:
        """
        RETURN
            empty (bool): True if source or target is the zero object
        """
        return self.source.is_zero() or self.target.is_zero()

    # duality and substitution
    def dual(self) -> MatrixMorphism:
        """
        Not implemented, duals are built from SymbolicMorphism before assembling blocks.
        """
        raise NotImplementedError("MatrixMorphism.dual() is not implemented - not needed by the current pipeline.")

    def replace(self, old: SymbolicMorphism, new: SymbolicMorphism) -> MatrixMorphism:
        """
        A copy with old replaced by new in every entry, as SymbolicMorphism.replace. Both are converted with _to_sympy
        and substituted with sympy's subs, then the entries are simplified again.

        PARAMETERS
            old (SymbolicMorphism): the subexpression to replace
            new (SymbolicMorphism): its replacement
        RETURN
            replaced (MatrixMorphism): the substituted map
        """
        oldExpr = self._to_sympy(old)
        newExpr = self._to_sympy(new)
        replaced = self.matrix.applyfunc(lambda entry: entry.subs(oldExpr, newExpr))
        return MatrixMorphism(self.sourceParts, self.targetParts, toolbox.simplify_tensor_matrix(replaced))
