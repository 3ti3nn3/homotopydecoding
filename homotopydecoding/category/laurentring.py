from __future__ import annotations
from .category import *
import sympy
from .vectorspacef2 import VectorSpaceF2, VectorSpaceMorphismF2
from .. import toolbox


class LaurentRing(Object):
    """
    Class to define Laurant rings over F2.

    PARAMETERS
        var (list[sympy.sympols]): number of variables, following ordering of naming: x, y, z, w
        sizes (list[int]): sizes[i] = l_i, x_i^{l_i} = 1, shape (len(var))
        dimension (int): dimension of Laurant ring over F2, R = F_2[x_i^{+-}]: dimension(R) = 1, dimension(R(+)R) = 2
    """
    def __init__(self, nVar: int, sizes: list[int], dimension: int):
        var = [sympy.symbols('x'), sympy.symbols('y'), sympy.symbols('z'), sympy.symbols('w')]
        self.var = [var[i] for i in range(int(nVar))]
        self.sizes = [int(l) for l in sizes]
        self.dimension = int(dimension)

    @classmethod
    def identity(cls):
        return cls(0, [], 1)

    @classmethod
    def zero(cls):
        return cls(0, [], 0)

    @property
    def object(self) -> LaurentRing:
        return self

    def is_zero(self) -> bool:
        return self.dimension == 0

    def oplus(self, other: LaurentRing) -> LaurentRing:
        # the zero object is the additive identity for oplus, so it must combine with any ring
        # regardless of variable count/lattice - only two genuinely nonzero sides need to agree.
        if self.is_zero():
            return LaurentRing(len(other.var), other.sizes, other.dimension)
        if other.is_zero():
            return LaurentRing(len(self.var), self.sizes, self.dimension)
        if len(self.var) != len(other.var):
            raise ValueError("Same number of variables expected.")
        elif any(l1 != l2 for l1, l2 in zip(self.sizes, other.sizes)):
            raise ValueError("Same boundary condition expected.")
        return LaurentRing(len(self.var), self.sizes, self.dimension + other.dimension)

    def otimes(self, other: LaurentRing) -> LaurentRing:
        if self.dimension != 1 and other.dimension != 1:
            raise ValueError("Implementation does not cover the tensor product of object where none of the factors has dimension 1.")
        nVar = len(self.var) + len(other.var)
        sizes = self.sizes + other.sizes
        dimension = self.dimension + other.dimension -1
        return LaurentRing(nVar, sizes, dimension)

    def compare(self, other: Object) -> bool:
        if not isinstance(other, LaurentRing):
            return False
        return self.dimension == other.dimension and all([l1 == l2 for l1, l2 in zip(self.sizes, other.sizes)])

    def dual(self) -> LaurentRing:
        return self

    def vectorspacesf2(self) -> VectorSpaceF2:
        """
        Converts a Laurent ring over F2 to a vector space over F2, by evaluating the Laurent polynomial
        entries as matrices over F2.
        """
        latticeSize = 1
        for l in self.sizes:
            latticeSize *= l
        return VectorSpaceF2(self.dimension * latticeSize)


class LaurentRingMorphism(Morphism):
    """
    Class to define Laurent ring morphism.

    PARAMETERS
        source (LaurentRing): source
        target (LaurentRing): target
        morphism (sympy.Matrix): morphism, shape (target.dimension, source.dimension)
    """
    def __init__(self, source: LaurentRing, target: LaurentRing, morphism):
        if not isinstance(source, LaurentRing) or not isinstance(target, LaurentRing):
            raise ValueError("source and target must be LaurentRing.")
        self.source = source
        self.target = target
        self._morphism = toolbox.mod2_sympy_matrix(sympy.Matrix(morphism))
        self._check_shape()

    def _check_shape(self):
        expected = (self.target.dimension, self.source.dimension)
        got = (self._morphism.rows, self._morphism.cols)
        if got != expected:
            raise ValueError(f"morphism must have shape {expected}, got {got}.")

    @classmethod
    def identity(cls, sourcetarget: LaurentRing) -> LaurentRingMorphism:
        return cls(sourcetarget, sourcetarget, sympy.eye(sourcetarget.dimension))

    @classmethod
    def zero(cls, source: LaurentRing = None, target: LaurentRing = None) -> LaurentRingMorphism:
        if source is None:
            source = LaurentRing.zero()
        if target is None:
            target = LaurentRing.zero()
        return cls(source, target, sympy.zeros(target.dimension, source.dimension))

    @property
    def morphism(self):
        return self._morphism

    def _check_structure(self):
        return True

    def kind(self):
        return type(self).__name__

    def plus(self, other: LaurentRingMorphism) -> LaurentRingMorphism:
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for addition.")
        return LaurentRingMorphism(self.source, self.target, self.morphism + other.morphism)

    def minus(self, other: LaurentRingMorphism) -> LaurentRingMorphism:
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for subtraction.")
        return LaurentRingMorphism(self.source, self.target, self.morphism - other.morphism)

    def times(self, other: LaurentRingMorphism) -> LaurentRingMorphism:
        """
        Composition self . other : other.source -> self.target.
        """
        if not self.source.compare(other.target):
            raise ValueError("Source of self must match target of other for composition.")
        return LaurentRingMorphism(other.source, self.target, self.morphism * other.morphism)

    def oplus(self, other: LaurentRingMorphism) -> LaurentRingMorphism:
        newSource = self.source.oplus(other.source)
        newTarget = self.target.oplus(other.target)
        return LaurentRingMorphism(newSource, newTarget, sympy.diag(self.morphism, other.morphism))

    def otimes(self, other: LaurentRingMorphism) -> LaurentRingMorphism:
        newSource = self.source.otimes(other.source)
        newTarget = self.target.otimes(other.target)
        return LaurentRingMorphism(newSource, newTarget, toolbox.kron_sympy_matrix(self.morphism, other.morphism))

    def compare(self, other: Morphism) -> bool:
        if not isinstance(other, LaurentRingMorphism):
            return False
        return (
            self.source.compare(other.source)
            and self.target.compare(other.target)
            and self.morphism.equals(other.morphism)
        )

    def is_zero(self) -> bool:
        return bool(self.morphism.is_zero_matrix)

    def is_empty(self) -> bool:
        return self.source.dimension == 0 or self.target.dimension == 0

    def dual(self) -> LaurentRingMorphism:
        """
        Dual map f^*: target^* -> source^*. In the quotient ring x_i^{l_i} = 1, dualizing a
        monomial inverts every variable, x_i^k -> x_i^{l_i-k} = x_i^{-k}, so substituting
        x_i -> x_i^{-1} in every entry gives exactly this map, regardless of l_i; the matrix
        itself is transposed since duality reverses arrows.
        """
        substitutions = {v: v**-1 for v in sympy.symbols('x y z w')}
        dualMorphism = self.morphism.transpose().applyfunc(
            lambda entry: sympy.expand(entry.subs(substitutions))
        )
        return LaurentRingMorphism(self.target.dual(), self.source.dual(), dualMorphism)

    def vectorspacesf2(self) -> VectorSpaceMorphismF2:
        """
        Converts a morphism of Laurent rings over F2 to a morphism of vector spaces over F2, by evaluating
        the Laurent polynomial entries as matrices over F2. source and target must share the same
        lattice (same var/sizes) - entries are Laurent polynomials in one common set of variables,
        so there's no single lattice to substitute against otherwise. Exempt whenever source or
        target is the zero ring: it has no entries to evaluate either way (the matrix has a zero
        dimension on that side), so there's nothing to mismatch.
        """
        if not self.source.is_zero() and not self.target.is_zero():
            if self.source.sizes != self.target.sizes or len(self.source.var) != len(self.target.var):
                raise ValueError("vectorspacesf2() requires source and target to share the same lattice.")

        sourceObj = self.source.vectorspacesf2()
        targetObj = self.target.vectorspacesf2()
        shiftMatrices = [toolbox.shift_matrix(l) for l in self.source.sizes]

        blocks = [
            [toolbox.sympy_expr_to_matrix_expr(self.morphism[row, col], self.source.var, shiftMatrices) for col in range(self.morphism.cols)]
            for row in range(self.morphism.rows)
        ]
        matrix = toolbox.block_matrix(blocks, shape=(targetObj.dimension, sourceObj.dimension))
        return VectorSpaceMorphismF2(sourceObj, targetObj, matrix)
