from __future__ import annotations
import numpy as np
from .category import Morphism, Object
from ldpc import mod2
from scipy.sparse import csr_matrix, eye, block_diag, kron, vstack
from .. import toolbox


class VectorSpaceF2(Object):
    """
    Finite dimensional vector space over F2, given by its dimension.
    """
    def __init__(self, dim: int):
        """
        PARAMETERS
            dim (int): dimension of the vector space
        """
        self.dimension = int(dim)

    @classmethod
    def identity(cls):
        """
        RETURN
            unit (VectorSpaceF2): F2, the unit of the tensor product
        """
        return cls(1)

    @classmethod
    def zero(cls):
        """
        RETURN
            zero (VectorSpaceF2): the zero vector space
        """
        return cls(0)

    @property
    def object(self) -> VectorSpaceF2:
        """
        RETURN
            object (VectorSpaceF2): self
        """
        return self

    # direct sums and tensor products
    def oplus(self, other: VectorSpaceF2) -> VectorSpaceF2:
        """
        Direct sum, of dimension the sum of the dimensions.

        PARAMETERS
            other (VectorSpaceF2): the second summand
        RETURN
            sum (VectorSpaceF2): self (+) other
        """
        if not isinstance(other, VectorSpaceF2):
            raise ValueError("other unexpected class object.")
        return VectorSpaceF2(self.dimension+other.dimension)

    def otimes(self, other: VectorSpaceF2) -> VectorSpaceF2:
        """
        Tensor product, of dimension the product of the dimensions.

        PARAMETERS
            other (VectorSpaceF2): the second factor
        RETURN
            product (VectorSpaceF2): self (x) other
        """
        if not isinstance(other, VectorSpaceF2):
            raise ValueError("other unexpected class object.")
        return VectorSpaceF2(self.dimension*other.dimension)

    # comparison and duality
    def is_zero(self) -> bool:
        """
        RETURN
            zero (bool): True if the dimension is 0
        """
        return self.dimension == 0

    def compare(self, other: Object) -> bool:
        """
        Whether other is a vector space over F2 of the same dimension.

        PARAMETERS
            other (Object): the object to compare with
        RETURN
            equal (bool): True if they agree
        """
        if not isinstance(other, VectorSpaceF2):
            return False
        else:
            return self.dimension == other.dimension

    def dual(self) -> VectorSpaceF2:
        """
        RETURN
            dual (VectorSpaceF2): self, identified with its dual via the standard basis
        """
        return self


class VectorSpaceMorphismF2(Morphism):
    """
    Linear map between vector spaces over F2, given by a sparse matrix of shape (target.dimension, source.dimension).
    """
    def __init__(self, source: VectorSpaceF2, target: VectorSpaceF2, morphism):
        """
        Stores the matrix reduced mod 2 and checks its shape.

        PARAMETERS
            source (VectorSpaceF2): source
            target (VectorSpaceF2): target
            morphism (np.ndarray | scipy.sparse matrix): matrix, shape (target.dimension, source.dimension)
        """
        if not isinstance(source, VectorSpaceF2) or not isinstance(target, VectorSpaceF2):
            raise ValueError("source and target must be VectorSpaceF2.")
        self.source = source
        self.target = target
        self._morphism = toolbox.mod2_sparse(csr_matrix(morphism, dtype=np.uint8))
        self._check_shape()

    def _check_shape(self):
        """
        Raises a ValueError if the matrix does not have the shape (target.dimension, source.dimension).
        """
        expected = (self.target.dimension, self.source.dimension)
        if self._morphism.shape != expected:
            raise ValueError(f"morphism must have shape {expected}, got {self._morphism.shape}.")

    @classmethod
    def identity(cls, sourcetarget: VectorSpaceF2) -> VectorSpaceMorphismF2:
        """
        PARAMETERS
            sourcetarget (VectorSpaceF2): source and target
        RETURN
            identity (VectorSpaceMorphismF2): the identity matrix
        """
        return cls(sourcetarget, sourcetarget, eye(sourcetarget.dimension, dtype=np.uint8, format="csr"))

    @classmethod
    def zero(cls, source: VectorSpaceF2 = None, target: VectorSpaceF2 = None) -> VectorSpaceMorphismF2:
        """
        PARAMETERS
            source (VectorSpaceF2 | None): the source, the zero vector space if None
            target (VectorSpaceF2 | None): the target, the zero vector space if None
        RETURN
            zero (VectorSpaceMorphismF2): the zero matrix
        """
        if source is None:
            source = VectorSpaceF2.zero()
        if target is None:
            target = VectorSpaceF2.zero()
        return cls(source, target, csr_matrix((target.dimension, source.dimension), dtype=np.uint8))

    @property
    def morphism(self):
        """
        RETURN
            morphism (csr_matrix): the matrix, entries 0 or 1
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
    def plus(self, other: VectorSpaceMorphismF2) -> VectorSpaceMorphismF2:
        """
        PARAMETERS
            other (VectorSpaceMorphismF2): map with the same source and target
        RETURN
            sum (VectorSpaceMorphismF2): self + other
        """
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for addition.")
        return VectorSpaceMorphismF2(self.source, self.target, self.morphism + other.morphism)

    def minus(self, other: VectorSpaceMorphismF2) -> VectorSpaceMorphismF2:
        """
        PARAMETERS
            other (VectorSpaceMorphismF2): map with the same source and target
        RETURN
            difference (VectorSpaceMorphismF2): self - other, equal to self + other over F2
        """
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for subtraction.")
        return VectorSpaceMorphismF2(self.source, self.target, self.morphism - other.morphism)

    def times(self, other: VectorSpaceMorphismF2) -> VectorSpaceMorphismF2:
        """
        Composition self . other: other.source -> self.target.

        PARAMETERS
            other (VectorSpaceMorphismF2): map whose target is the source of self
        RETURN
            composition (VectorSpaceMorphismF2): self . other
        """
        if not self.source.compare(other.target):
            raise ValueError("Source of self must match target of other for composition.")
        return VectorSpaceMorphismF2(other.source, self.target, self.morphism @ other.morphism)

    # direct sums and tensor products
    def oplus(self, other: VectorSpaceMorphismF2) -> VectorSpaceMorphismF2:
        """
        PARAMETERS
            other (VectorSpaceMorphismF2): the second summand
        RETURN
            sum (VectorSpaceMorphismF2): the block diagonal map self (+) other
        """
        newSource = self.source.oplus(other.source)
        newTarget = self.target.oplus(other.target)
        return VectorSpaceMorphismF2(newSource, newTarget, block_diag([self.morphism, other.morphism], format="csr"))

    def otimes(self, other: VectorSpaceMorphismF2) -> VectorSpaceMorphismF2:
        """
        PARAMETERS
            other (VectorSpaceMorphismF2): the second factor
        RETURN
            product (VectorSpaceMorphismF2): the Kronecker product self (x) other
        """
        newSource = self.source.otimes(other.source)
        newTarget = self.target.otimes(other.target)
        return VectorSpaceMorphismF2(newSource, newTarget, kron(self.morphism, other.morphism, format="csr"))

    # comparison
    def compare(self, other: Morphism) -> bool:
        """
        Whether other is a map over F2 with the same source, target and matrix.

        PARAMETERS
            other (Morphism): the map to compare with
        RETURN
            equal (bool): True if they agree
        """
        if not isinstance(other, VectorSpaceMorphismF2):
            return False
        return (
            self.source.compare(other.source)
            and self.target.compare(other.target)
            and toolbox.mod2_sparse(self.morphism - other.morphism).nnz == 0
        )

    def is_zero(self) -> bool:
        """
        RETURN
            zero (bool): True if the matrix has no nonzero entry
        """
        return self.morphism.nnz == 0

    def is_empty(self) -> bool:
        """
        RETURN
            empty (bool): True if source or target has dimension 0
        """
        return self.source.dimension == 0 or self.target.dimension == 0

    # duality
    def dual(self) -> VectorSpaceMorphismF2:
        """
        RETURN
            dual (VectorSpaceMorphismF2): f^*: target^* -> source^*, the transposed matrix
        """
        return VectorSpaceMorphismF2(self.target.dual(), self.source.dual(), self.morphism.transpose())

    # kernels, images and their splittings
    def kernel(self) -> VectorSpaceMorphismF2:
        """
        RETURN
            inclusion (VectorSpaceMorphismF2): Ker(f) -> source
        """
        kernelBasis = mod2.kernel(self.morphism)
        kernelObj = VectorSpaceF2(kernelBasis.shape[0])
        return VectorSpaceMorphismF2(kernelObj, self.source, kernelBasis.transpose())

    def image(self) -> VectorSpaceMorphismF2:
        """
        RETURN
            inclusion (VectorSpaceMorphismF2): Im(f) -> target
        """
        imageBasis = mod2.row_basis(self.morphism.transpose())
        imageObj = VectorSpaceF2(imageBasis.shape[0])
        return VectorSpaceMorphismF2(imageObj, self.target, imageBasis.transpose())

    def kernel_coimage_split(self) -> tuple[VectorSpaceMorphismF2, VectorSpaceMorphismF2, VectorSpaceMorphismF2, VectorSpaceMorphismF2]:
        """
        Splits the source A = ker(f) (+) coim(f), with a chosen retraction of the kernel inclusion and a chosen section
        of the coimage projection.

        RETURN
            inclusion (VectorSpaceMorphismF2): ker(f) -> A
            retraction (VectorSpaceMorphismF2): A -> ker(f), a left inverse of inclusion
            projection (VectorSpaceMorphismF2): A -> coim(f), the quotient projection
            section (VectorSpaceMorphismF2): coim(f) -> A, a right inverse of projection
        """
        kernelBasis = mod2.kernel(self.morphism)
        complement = mod2.row_complement_basis(kernelBasis)
        kernelObj = VectorSpaceF2(kernelBasis.shape[0])
        coimageObj = VectorSpaceF2(complement.shape[0])

        fullBasisInv = mod2.inverse(vstack((kernelBasis, complement)))
        retractionMat = fullBasisInv.transpose()[:kernelBasis.shape[0], :]
        projectionMat = fullBasisInv.transpose()[kernelBasis.shape[0]:, :]

        inclusion = VectorSpaceMorphismF2(kernelObj, self.source, kernelBasis.transpose())
        retraction = VectorSpaceMorphismF2(self.source, kernelObj, retractionMat)
        projection = VectorSpaceMorphismF2(self.source, coimageObj, projectionMat)
        section = VectorSpaceMorphismF2(coimageObj, self.source, complement.transpose())
        return inclusion, retraction, projection, section

    def image_cokernel_split(self) -> tuple[VectorSpaceMorphismF2, VectorSpaceMorphismF2, VectorSpaceMorphismF2, VectorSpaceMorphismF2]:
        """
        Splits the target B = im(f) (+) coker(f), with a chosen retraction of the image inclusion and a chosen section
        of the cokernel projection.

        RETURN
            inclusion (VectorSpaceMorphismF2): im(f) -> B
            retraction (VectorSpaceMorphismF2): B -> im(f), a left inverse of inclusion
            projection (VectorSpaceMorphismF2): B -> coker(f), the quotient projection
            section (VectorSpaceMorphismF2): coker(f) -> B, a right inverse of projection
        """
        imageBasis = mod2.row_basis(self.morphism.transpose())
        complement = mod2.row_complement_basis(imageBasis)
        imageObj = VectorSpaceF2(imageBasis.shape[0])
        cokernelObj = VectorSpaceF2(complement.shape[0])

        fullBasisInv = mod2.inverse(vstack((imageBasis, complement)))
        retractionMat = fullBasisInv.transpose()[:imageBasis.shape[0], :]
        projectionMat = fullBasisInv.transpose()[imageBasis.shape[0]:, :]

        inclusion = VectorSpaceMorphismF2(imageObj, self.target, imageBasis.transpose())
        retraction = VectorSpaceMorphismF2(self.target, imageObj, retractionMat)
        projection = VectorSpaceMorphismF2(self.target, cokernelObj, projectionMat)
        section = VectorSpaceMorphismF2(cokernelObj, self.target, complement.transpose())
        return inclusion, retraction, projection, section
