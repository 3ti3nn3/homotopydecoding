from __future__ import annotations
import numpy as np
from .category import *
from ldpc import mod2
from scipy.sparse import csr_matrix, eye, block_diag, kron, vstack
from .. import toolbox


class VectorSpaceF2(Object):
    """
    Class to define vector spaces over F2.

    PARAMETERS
        dimension (int): dimension of the vector space
    """
    def __init__(self, dim: int):
        self.dimension = int(dim)

    @classmethod
    def identity(cls):
        return cls(1)

    @classmethod
    def zero(cls):
        return cls(0)

    @property
    def object(self) -> VectorSpaceF2:
        return self

    def is_zero(self) -> bool:
        return self.dimension == 0

    def oplus(self, other: VectorSpaceF2) -> VectorSpaceF2:
        if not isinstance(other, VectorSpaceF2):
            raise ValueError("other unexpected class object.")
        return VectorSpaceF2(self.dimension+other.dimension)

    def otimes(self, other: VectorSpaceF2) -> VectorSpaceF2:
        if not isinstance(other, VectorSpaceF2):
            raise ValueError("other unexpected class object.")
        return VectorSpaceF2(self.dimension*other.dimension)

    def compare(self, other: Object) -> bool:
        if not isinstance(other, VectorSpaceF2):
            return False
        else:
            return self.dimension == other.dimension

    def dual(self) -> VectorSpaceF2:
        return self


class VectorSpaceMorphismF2(Morphism):
    """
    Class to define vector space morphisms over F2.

    PARAMETERS
        source (VectorSpaceF2): source
        target (VectorSpaceF2): target
        morphism (scipy.sparse matrix): morphism, shape (target.dimension, source.dimension)
    """
    def __init__(self, source: VectorSpaceF2, target: VectorSpaceF2, morphism):
        if not isinstance(source, VectorSpaceF2) or not isinstance(target, VectorSpaceF2):
            raise ValueError("source and target must be VectorSpaceF2.")
        self.source = source
        self.target = target
        self._morphism = toolbox.mod2_sparse(csr_matrix(morphism, dtype=np.uint8))
        self._check_shape()

    def _check_shape(self):
        expected = (self.target.dimension, self.source.dimension)
        if self._morphism.shape != expected:
            raise ValueError(f"morphism must have shape {expected}, got {self._morphism.shape}.")

    @classmethod
    def identity(cls, sourcetarget: VectorSpaceF2) -> VectorSpaceMorphismF2:
        return cls(sourcetarget, sourcetarget, eye(sourcetarget.dimension, dtype=np.uint8, format="csr"))

    @classmethod
    def zero(cls, source: VectorSpaceF2 = None, target: VectorSpaceF2 = None) -> VectorSpaceMorphismF2:
        if source is None:
            source = VectorSpaceF2.zero()
        if target is None:
            target = VectorSpaceF2.zero()
        return cls(source, target, csr_matrix((target.dimension, source.dimension), dtype=np.uint8))

    @property
    def morphism(self):
        return self._morphism

    def _check_structure(self):
        return True

    def kind(self):
        return type(self).__name__

    def plus(self, other: VectorSpaceMorphismF2) -> VectorSpaceMorphismF2:
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for addition.")
        return VectorSpaceMorphismF2(self.source, self.target, self.morphism + other.morphism)

    def minus(self, other: VectorSpaceMorphismF2) -> VectorSpaceMorphismF2:
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for subtraction.")
        return VectorSpaceMorphismF2(self.source, self.target, self.morphism - other.morphism)

    def times(self, other: VectorSpaceMorphismF2) -> VectorSpaceMorphismF2:
        """
        Composition self . other : other.source -> self.target.
        """
        if not self.source.compare(other.target):
            raise ValueError("Source of self must match target of other for composition.")
        return VectorSpaceMorphismF2(other.source, self.target, self.morphism @ other.morphism)

    def oplus(self, other: VectorSpaceMorphismF2) -> VectorSpaceMorphismF2:
        newSource = self.source.oplus(other.source)
        newTarget = self.target.oplus(other.target)
        return VectorSpaceMorphismF2(newSource, newTarget, block_diag([self.morphism, other.morphism], format="csr"))

    def otimes(self, other: VectorSpaceMorphismF2) -> VectorSpaceMorphismF2:
        newSource = self.source.otimes(other.source)
        newTarget = self.target.otimes(other.target)
        return VectorSpaceMorphismF2(newSource, newTarget, kron(self.morphism, other.morphism, format="csr"))

    def compare(self, other: Morphism) -> bool:
        if not isinstance(other, VectorSpaceMorphismF2):
            return False
        return (
            self.source.compare(other.source)
            and self.target.compare(other.target)
            and toolbox.mod2_sparse(self.morphism - other.morphism).nnz == 0
        )

    def is_zero(self) -> bool:
        return self.morphism.nnz == 0

    def is_empty(self) -> bool:
        return self.source.dimension == 0 or self.target.dimension == 0

    def dual(self) -> VectorSpaceMorphismF2:
        """
        Dual map f^*: target^* -> source^*, represented by the transpose of the morphism.
        """
        return VectorSpaceMorphismF2(self.target.dual(), self.source.dual(), self.morphism.transpose())

    def kernel(self) -> VectorSpaceMorphismF2:
        """
        Inclusion iota: Ker(f) -> source of the kernel of the morphism.
        """
        kernelBasis = mod2.kernel(self.morphism)
        kernelObj = VectorSpaceF2(kernelBasis.shape[0])
        return VectorSpaceMorphismF2(kernelObj, self.source, kernelBasis.transpose())

    def image(self) -> VectorSpaceMorphismF2:
        """
        Inclusion iota: Im(f) -> target of the image of the morphism.
        """
        imageBasis = mod2.row_basis(self.morphism.transpose())
        imageObj = VectorSpaceF2(imageBasis.shape[0])
        return VectorSpaceMorphismF2(imageObj, self.target, imageBasis.transpose())

    def kernel_coimage_split(self) -> tuple[VectorSpaceMorphismF2, VectorSpaceMorphismF2, VectorSpaceMorphismF2, VectorSpaceMorphismF2]:
        """
        Computes ker(f) and coim(f) = A/ker(f) together with a chosen retraction of the kernel's
        inclusion and a chosen section of the coimage's canonical projection.

        RETURNS
            inclusion (VectorSpaceMorphismF2): ker(f) -> A
            retraction (VectorSpaceMorphismF2): A -> ker(f), a left-inverse of inclusion
            projection (VectorSpaceMorphismF2): A -> coim(f), the canonical quotient projection
            section (VectorSpaceMorphismF2): coim(f) -> A, a right-inverse of projection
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
        Computes im(f) and coker(f) = B/im(f) together with a chosen retraction of the image's
        inclusion and a chosen section of the cokernel's canonical projection.

        RETURNS
            inclusion (VectorSpaceMorphismF2): im(f) -> B
            retraction (VectorSpaceMorphismF2): B -> im(f), a left-inverse of inclusion
            projection (VectorSpaceMorphismF2): B -> coker(f), the canonical quotient projection
            section (VectorSpaceMorphismF2): coker(f) -> B, a right-inverse of projection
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