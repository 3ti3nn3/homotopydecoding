from __future__ import annotations
from .category import Morphism, Object
import sympy
from .vectorspacef2 import VectorSpaceF2, VectorSpaceMorphismF2
from .. import toolbox


class LaurentRing(Object):
    """
    Free module R^dimension over the Laurent ring R = F2[x_i^{+-1}] / (x_i^{l_i} - 1) in up to four variables x, y, z, w.
    """
    def __init__(self, nVar: int, sizes: list[int], dimension: int):
        """
        PARAMETERS
            nVar (int): number of variables, named x, y, z, w in this order
            sizes (list[int]): sizes[i] = l_i with x_i^{l_i} = 1, one per variable
            dimension (int): rank of the free module, e.g. 1 for R and 2 for R (+) R
        """
        var = [sympy.symbols('x'), sympy.symbols('y'), sympy.symbols('z'), sympy.symbols('w')]
        self.var = [var[i] for i in range(int(nVar))]
        self.sizes = [int(l) for l in sizes]
        self.dimension = int(dimension)

    @classmethod
    def identity(cls):
        """
        RETURN
            unit (LaurentRing): the ring without variables of dimension 1
        """
        return cls(0, [], 1)

    @classmethod
    def zero(cls):
        """
        RETURN
            zero (LaurentRing): the zero module
        """
        return cls(0, [], 0)

    @property
    def object(self) -> LaurentRing:
        """
        RETURN
            object (LaurentRing): self
        """
        return self

    # direct sums and tensor products
    def oplus(self, other: LaurentRing) -> LaurentRing:
        """
        Direct sum of two modules over the same ring, where the zero module combines with any ring.

        PARAMETERS
            other (LaurentRing): the second summand
        RETURN
            sum (LaurentRing): self (+) other
        """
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
        """
        Tensor product, joining the variables of both rings. Only implemented if one factor has dimension 1.

        PARAMETERS
            other (LaurentRing): the second factor
        RETURN
            product (LaurentRing): self (x) other
        """
        if self.dimension != 1 and other.dimension != 1:
            raise ValueError("Implementation does not cover the tensor product of object where none of the factors has dimension 1.")
        nVar = len(self.var) + len(other.var)
        sizes = self.sizes + other.sizes
        dimension = self.dimension + other.dimension -1
        return LaurentRing(nVar, sizes, dimension)

    # comparison and duality
    def is_zero(self) -> bool:
        """
        RETURN
            zero (bool): True if the dimension is 0
        """
        return self.dimension == 0

    def compare(self, other: Object) -> bool:
        """
        Whether other is a Laurent ring module with the same dimension and sizes.

        PARAMETERS
            other (Object): the object to compare with
        RETURN
            equal (bool): True if they agree
        """
        if not isinstance(other, LaurentRing):
            return False
        return self.dimension == other.dimension and all([l1 == l2 for l1, l2 in zip(self.sizes, other.sizes)])

    def dual(self) -> LaurentRing:
        """
        RETURN
            dual (LaurentRing): self, identified with its dual via the standard basis
        """
        return self

    # reduction to vector spaces over F2
    def vectorspacesf2(self) -> VectorSpaceF2:
        """
        The underlying vector space over F2, of dimension dimension * prod_i l_i.

        RETURN
            space (VectorSpaceF2): the vector space
        """
        latticeSize = 1
        for l in self.sizes:
            latticeSize *= l
        return VectorSpaceF2(self.dimension * latticeSize)


class LaurentRingMorphism(Morphism):
    """
    Module map between Laurent ring modules, given by a sympy matrix of Laurent polynomials with coefficients mod 2.
    """
    def __init__(self, source: LaurentRing, target: LaurentRing, morphism):
        """
        Stores the matrix with coefficients reduced mod 2 and checks its shape.

        PARAMETERS
            source (LaurentRing): source
            target (LaurentRing): target
            morphism (sympy.Matrix): matrix, shape (target.dimension, source.dimension)
        """
        if not isinstance(source, LaurentRing) or not isinstance(target, LaurentRing):
            raise ValueError("source and target must be LaurentRing.")
        self.source = source
        self.target = target
        self._morphism = toolbox.mod2_sympy_matrix(sympy.Matrix(morphism))
        self._check_shape()

    def _check_shape(self):
        """
        Raises a ValueError if the matrix does not have the shape (target.dimension, source.dimension).
        """
        expected = (self.target.dimension, self.source.dimension)
        got = (self._morphism.rows, self._morphism.cols)
        if got != expected:
            raise ValueError(f"morphism must have shape {expected}, got {got}.")

    @classmethod
    def identity(cls, sourcetarget: LaurentRing) -> LaurentRingMorphism:
        """
        PARAMETERS
            sourcetarget (LaurentRing): source and target
        RETURN
            identity (LaurentRingMorphism): the identity matrix
        """
        return cls(sourcetarget, sourcetarget, sympy.eye(sourcetarget.dimension))

    @classmethod
    def zero(cls, source: LaurentRing = None, target: LaurentRing = None) -> LaurentRingMorphism:
        """
        PARAMETERS
            source (LaurentRing | None): the source, the zero module if None
            target (LaurentRing | None): the target, the zero module if None
        RETURN
            zero (LaurentRingMorphism): the zero matrix
        """
        if source is None:
            source = LaurentRing.zero()
        if target is None:
            target = LaurentRing.zero()
        return cls(source, target, sympy.zeros(target.dimension, source.dimension))

    @property
    def morphism(self):
        """
        RETURN
            morphism (sympy.Matrix): the matrix of Laurent polynomials
        """
        return self._morphism

    def _check_structure(self):
        """
        Nothing to check beyond the shape, see _check_shape.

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
    def plus(self, other: LaurentRingMorphism) -> LaurentRingMorphism:
        """
        PARAMETERS
            other (LaurentRingMorphism): map with the same source and target
        RETURN
            sum (LaurentRingMorphism): self + other
        """
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for addition.")
        return LaurentRingMorphism(self.source, self.target, self.morphism + other.morphism)

    def minus(self, other: LaurentRingMorphism) -> LaurentRingMorphism:
        """
        PARAMETERS
            other (LaurentRingMorphism): map with the same source and target
        RETURN
            difference (LaurentRingMorphism): self - other
        """
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for subtraction.")
        return LaurentRingMorphism(self.source, self.target, self.morphism - other.morphism)

    def times(self, other: LaurentRingMorphism) -> LaurentRingMorphism:
        """
        Composition self . other: other.source -> self.target.

        PARAMETERS
            other (LaurentRingMorphism): map whose target is the source of self
        RETURN
            composition (LaurentRingMorphism): self . other
        """
        if not self.source.compare(other.target):
            raise ValueError("Source of self must match target of other for composition.")
        return LaurentRingMorphism(other.source, self.target, self.morphism * other.morphism)

    # direct sums and tensor products
    def oplus(self, other: LaurentRingMorphism) -> LaurentRingMorphism:
        """
        PARAMETERS
            other (LaurentRingMorphism): the second summand
        RETURN
            sum (LaurentRingMorphism): the block diagonal map self (+) other
        """
        newSource = self.source.oplus(other.source)
        newTarget = self.target.oplus(other.target)
        return LaurentRingMorphism(newSource, newTarget, sympy.diag(self.morphism, other.morphism))

    def otimes(self, other: LaurentRingMorphism) -> LaurentRingMorphism:
        """
        PARAMETERS
            other (LaurentRingMorphism): the second factor
        RETURN
            product (LaurentRingMorphism): the Kronecker product self (x) other
        """
        newSource = self.source.otimes(other.source)
        newTarget = self.target.otimes(other.target)
        return LaurentRingMorphism(newSource, newTarget, toolbox.kron_sympy_matrix(self.morphism, other.morphism))

    # comparison
    def compare(self, other: Morphism) -> bool:
        """
        Whether other is a Laurent ring map with the same source, target and matrix.

        PARAMETERS
            other (Morphism): the map to compare with
        RETURN
            equal (bool): True if they agree
        """
        if not isinstance(other, LaurentRingMorphism):
            return False
        return (
            self.source.compare(other.source)
            and self.target.compare(other.target)
            and self.morphism.equals(other.morphism)
        )

    def is_zero(self) -> bool:
        """
        RETURN
            zero (bool): True if the matrix is zero
        """
        return bool(self.morphism.is_zero_matrix)

    def is_empty(self) -> bool:
        """
        RETURN
            empty (bool): True if source or target has dimension 0
        """
        return self.source.dimension == 0 or self.target.dimension == 0

    # duality
    def dual(self) -> LaurentRingMorphism:
        """
        Dual map f^*: target^* -> source^*, the transposed matrix with every variable inverted, x_i -> x_i^{-1}. This
        holds since dualizing the monomial x_i^k gives x_i^{l_i-k} = x_i^{-k}.

        RETURN
            dual (LaurentRingMorphism): f^*
        """
        substitutions = {v: v**-1 for v in sympy.symbols('x y z w')}
        dualMorphism = self.morphism.transpose().applyfunc(
            lambda entry: sympy.expand(entry.subs(substitutions))
        )
        return LaurentRingMorphism(self.target.dual(), self.source.dual(), dualMorphism)

    # reduction to vector spaces over F2
    def vectorspacesf2(self) -> VectorSpaceMorphismF2:
        """
        The underlying map of vector spaces over F2, evaluating every Laurent polynomial with the shift matrices. Source
        and target must have the same variables and sizes, unless one of them is the zero module.

        RETURN
            map (VectorSpaceMorphismF2): the map over F2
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
