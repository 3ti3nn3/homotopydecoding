from __future__ import annotations
from .category import *
from ldpc import mod2
from scipy.sparse import csr_matrix, eye, kron, vstack
from .vectorspacef2 import VectorSpaceF2, VectorSpaceMorphismF2
from .. import toolbox
from .symbols import SymbolicMorphism, MatrixMorphism
from .laurentring import LaurentRingMorphism


def _rebuild(cls, fallback, *args):
    """
    Reconstructs a result of the same concrete class as an operand where possible (e.g. a plain
    ChainComplex stays a ChainComplex across oplus/otimes/dual) - but domain-specific subclasses
    with their own specialized constructor (e.g. RepititionChain(n), not (chains, differentials))
    can't be reconstructed this way, so this falls back to the generic fallback class in that case.
    """
    try:
        return cls(*args)
    except TypeError:
        return fallback(*args)


def _assert_vectorspacef2(self):
    """
    Guards the methods (homology, kernel, cokernel, ...) that are only implemented for the
    VectorSpaceF2 category, i.e. built entirely from ldpc.mod2 on the underlying sparse
    matrices - there's no generic Object/Morphism-level implementation for these, so calling
    them on any other category should fail here, not with an obscure error from inside ldpc.mod2.
    """
    morphismCls = self._morphism_class()
    assert morphismCls is VectorSpaceMorphismF2, (
        f"{type(self).__name__} method only implemented for VectorSpaceMorphismF2, got {morphismCls.__name__}."
    )


def _fold_oplus(blocks: list[Object]) -> Object:
    total = blocks[0]
    for block in blocks[1:]:
        total = total.oplus(block)
    return total


def _injections(morphismCls, blocks: list[Object]) -> list[Morphism]:
    """
    Injections iota_i: blocks[i] -> oplus(blocks), one per block. Built purely from
    identity/zero/oplus, since Object/Morphism expose no coproduct-injection primitive directly -
    padding every other slot with the zero morphism out of Object.zero() and oplus-ing the pieces
    together gives exactly that injection, up to the compare()-equality blocks[i].oplus(zero) == blocks[i].
    """
    injections = []
    for index in range(len(blocks)):
        pieces = [
            morphismCls.identity(obj) if i == index else morphismCls.zero(target=obj)
            for i, obj in enumerate(blocks)
        ]
        injections.append(_fold_oplus_morphisms(pieces))
    return injections


def _projections(morphismCls, blocks: list[Object]) -> list[Morphism]:
    """
    Projections pi_i: oplus(blocks) -> blocks[i], the mirror construction of _injections.
    """
    projections = []
    for index in range(len(blocks)):
        pieces = [
            morphismCls.identity(obj) if i == index else morphismCls.zero(source=obj)
            for i, obj in enumerate(blocks)
        ]
        projections.append(_fold_oplus_morphisms(pieces))
    return projections


def _fold_oplus_morphisms(pieces: list[Morphism]) -> Morphism:
    total = pieces[0]
    for piece in pieces[1:]:
        total = total.oplus(piece)
    return total


def _block_morphism(morphismCls, sourceBlocks: list[Object], targetBlocks: list[Object], entries: dict) -> Morphism:
    """
    Builds oplus(sourceBlocks) -> oplus(targetBlocks) from a sparse {(i, j): Morphism} dict of
    block entries, block (i, j): sourceBlocks[j] -> targetBlocks[i]; missing entries are the zero
    block. Assembled entirely from injections/projections/plus/times (component = iota_i . entry
    . pi_j), so this works for any category - no matrix-slicing primitive is required.

    For SymbolicMorphism specifically, delegates to MatrixMorphism.from_entries() instead: the
    injection/projection construction below is exactly correct but leaves its composites entirely
    unsimplified for a purely formal category (nothing collapses "iota_i . f . pi_j" back to f),
    where a real matrix-of-entries representation (backed by sympy, see MatrixMorphism in symbols.py) renders
    and composes far better.
    """
    if morphismCls is SymbolicMorphism:
        return MatrixMorphism.from_entries(sourceBlocks, targetBlocks, entries)

    sourceObj = _fold_oplus(sourceBlocks)
    targetObj = _fold_oplus(targetBlocks)
    injections = _injections(morphismCls, targetBlocks)
    projections = _projections(morphismCls, sourceBlocks)

    total = morphismCls.zero(sourceObj, targetObj)
    for (i, j), component in entries.items():
        total = total.plus(injections[i].times(component.times(projections[j])))
    return total


def _induced_subcomplex_with_maps(primaryBases: list, differential, numChains: int, keepComplement: bool):
    """
    Shared machinery behind ChainMorphism.kernel/coimage (primaryBases = per-degree kernels of
    self.morphism(i), differential = self.source.differential) and image/cokernel (primaryBases =
    per-degree image row bases, differential = self.target.differential): builds the induced
    sub/quotient chains and differentials by expressing the ambient differential in a
    [primaryBasis; complement] basis and projecting onto whichever half (primaryBasis for
    kernel/image, complement for coimage/cokernel) this is a subcomplex/quotient complex of.
    Only valid for the VectorSpaceF2 category (via ldpc.mod2); callers assert this first.

    Also returns the per-degree projection (ambient -> subcomplex) and inclusion (subcomplex ->
    ambient) matrices used to build that subcomplex, instead of discarding them like
    _induced_subcomplex -- callers that need the actual map (kernel_projection, cokernel_inclusion,
    ...), not just the resulting complex, build their ChainMorphism from these.

    PARAMETERS
        primaryBases (list[scipy.sparse matrix]): per-degree kernel or image row basis
        differential (Callable[[int], Morphism]): self.source.differential or self.target.differential
        numChains (int): number of degrees (len(source.chains) or len(target.chains))
        keepComplement (bool): False for kernel/image (keep the primary basis itself),
            True for coimage/cokernel (keep the complement, i.e. the quotient)
    RETURN
        subcomplex (ChainComplex)
        projections (list[scipy.sparse matrix]): per-degree ambient -> subcomplex matrix
        inclusions (list[scipy.sparse matrix]): per-degree subcomplex -> ambient matrix, as a row
            basis (i.e. shape (dim(subcomplex), dim(ambient)); transpose for morphism convention)
    """
    complements = [mod2.row_complement_basis(b) for b in primaryBases]
    inverses = [mod2.inverse(vstack((b, c)).tocsr()) for b, c in zip(primaryBases, complements)]

    if keepComplement:
        chains = [VectorSpaceF2(c.shape[0]) for c in complements]
        projections = [inv.transpose()[b.shape[0]:, :] for b, inv in zip(primaryBases, inverses)]
        inclusions = complements
    else:
        chains = [VectorSpaceF2(b.shape[0]) for b in primaryBases]
        projections = [inv.transpose()[:b.shape[0], :] for b, inv in zip(primaryBases, inverses)]
        inclusions = primaryBases

    differentials = [
        VectorSpaceMorphismF2(
            chains[i + 1], chains[i],
            toolbox.mod2_sparse(toolbox.mod2_sparse(csr_matrix(projections[i]) @ differential(i).morphism) @ inclusions[i + 1].transpose()),
        )
        for i in range(numChains - 1)
    ]
    return ChainComplex(chains, differentials), projections, inclusions


def _unchecked_chain_morphism(source: ChainComplex, target: ChainComplex, morphisms: list) -> ChainMorphism:
    """
    Builds a ChainMorphism without running _check_structure()'s degreewise commutativity check.

    Used only for the auxiliary per-degree pieces (kernel_projection, coimage_inclusion,
    image_projection, cokernel_inclusion) inside mapping_cone_retract: a subcomplex need not admit
    a complementary subcomplex in general (e.g. the identity map k -id-> k has a subcomplex - its
    target copy - with no complement), so these four are not always valid chain maps of A/B in
    isolation. They're still meaningful degree-by-degree building blocks: mapping_cone_retract only
    needs the final assembled p/c (which weave them together with f itself via the cone's
    differential) to actually commute, which ChainMorphism(...) does check when p/c are built.
    """
    morphism = object.__new__(ChainMorphism)
    morphism.source = source
    morphism.target = target
    morphism.morphisms = morphisms
    return morphism


def _induced_subcomplex(primaryBases: list, differential, numChains: int, keepComplement: bool) -> ChainComplex:
    """
    Thin wrapper around _induced_subcomplex_with_maps for the (common) callers that only need the
    resulting subcomplex, not the projection/inclusion maps that built it.

    RETURN
        subcomplex (ChainComplex)
    """
    complex, _, _ = _induced_subcomplex_with_maps(primaryBases, differential, numChains, keepComplement)
    return complex


class ChainComplex(Object):
    """
    Class to define a chain complex over a category

    PARAMETERS
        chains (list[Object]): list of chains
        differentials (list[Morphism]): differentials[i] = d_{i+1}: C_{i+1} -> C_i,
            shape (len(chains) - 1; no trivial d_0 stub is stored).
    """
    def __init__(self, chains, differentials):
        self.chains = chains
        self.differentials = differentials

        self._check_structure()

    @classmethod
    def identity(cls):
        raise ValueError(
            "Not implemented: a chain complex has no canonical tensor unit without knowing "
            "which concrete Object type its chains are built from."
        )

    @classmethod
    def zero(cls):
        return cls([], [])

    @property
    def object(self) -> Object:
        return self

    def _check_structure(self):
        """
        Checks the correct shape and the boundary condition.
        """
        if self.differentials and len(self.differentials) != len(self.chains) - 1:
            raise ValueError(
                f"Expected {len(self.chains) - 1} differentials for {len(self.chains)} chains, "
                f"got {len(self.differentials)}."
            )
        for i, d in enumerate(self.differentials):
            if not d.source.compare(self.chains[i + 1]) or not d.target.compare(self.chains[i]):
                raise ValueError(f"differentials[{i}] must be a morphism chains[{i + 1}] -> chains[{i}].")
        if self.differentials and self.differentials[0].verifiable:
            for i in range(len(self.differentials) - 1):
                if not self.differentials[i].times(self.differentials[i + 1]).is_zero():
                    raise ValueError(f"Boundary condition violated d^2=0 at degree {i}.")

    def _morphism_class(self):
        if self.differentials:
            return type(self.differentials[0])
        if self.chains and isinstance(self.chains[0], VectorSpaceF2):
            # A complex with no differentials at all (e.g. a single-chain complex) still has a
            # well-defined morphism type whenever its chains are VectorSpaceF2 - all differentials
            # are implicitly the zero morphism, so homology(i) == chain(i) via VectorSpaceMorphismF2.zero().
            return VectorSpaceMorphismF2
        raise ValueError("Cannot infer the morphism type: this complex has no differentials.")

    def is_zero(self) -> bool:
        return all(chain.is_zero() for chain in self.chains)

    def oplus(self, other: Object) -> Object:
        if not isinstance(other, ChainComplex):
            raise ValueError("other unexpected class object.")
        length = max(len(self.chains), len(other.chains))
        chains = [self.chain(i).oplus(other.chain(i)) for i in range(length)]
        differentials = [self.differential(i).oplus(other.differential(i)) for i in range(length - 1)]
        return _rebuild(type(self), ChainComplex, chains, differentials)

    def otimes(self, other: Object) -> Object:
        """
        Tensor product of two chain complexes, (C (x) D)_k = (+)_i C_i (x) D_{k-i} with the
        bidiagonal differential d^C_i (x) id_{D_j} + id_{C_i} (x) d^D_j placed via _block_morphism.
        """
        if not isinstance(other, ChainComplex):
            raise ValueError("other unexpected class object.")
        morphismCls = self._morphism_class()
        selfDegree = len(self.chains)
        otherDegree = len(other.chains)
        tensorDegree = selfDegree + otherDegree - 1

        def blocks(k):
            lo, hi = max(0, k - otherDegree + 1), min(selfDegree - 1, k)
            return list(range(lo, hi + 1)) if lo <= hi else []

        tensorChains = [
            _fold_oplus([self.chain(i).otimes(other.chain(k - i)) for i in blocks(k)])
            for k in range(tensorDegree)
        ]

        tensorDifferentials = []
        for k in range(1, tensorDegree):
            colBlocks, rowBlocks = blocks(k), blocks(k - 1)
            sourceBlocks = [self.chain(i).otimes(other.chain(k - i)) for i in colBlocks]
            targetBlocks = [self.chain(i).otimes(other.chain(k - 1 - i)) for i in rowBlocks]

            entries = {}
            for colIndex, i in enumerate(colBlocks):
                j = k - i
                if (i - 1) in rowBlocks:                          # d^C_i (x) id_{D_j}
                    rowIndex = rowBlocks.index(i - 1)
                    idDj = morphismCls.identity(other.chain(j))
                    entries[(rowIndex, colIndex)] = self.differential(i - 1).otimes(idDj)
                if j >= 1 and i in rowBlocks:                      # id_{C_i} (x) d^D_j
                    rowIndex = rowBlocks.index(i)
                    idCi = morphismCls.identity(self.chain(i))
                    entry = idCi.otimes(other.differential(j - 1))
                    if (rowIndex, colIndex) in entries:
                        entries[(rowIndex, colIndex)] = entries[(rowIndex, colIndex)].plus(entry)
                    else:
                        entries[(rowIndex, colIndex)] = entry

            tensorDifferentials.append(_block_morphism(morphismCls, sourceBlocks, targetBlocks, entries))

        return _rebuild(type(self), ChainComplex, tensorChains, tensorDifferentials)

    def compare(self, other: Object) -> bool:
        if not isinstance(other, ChainComplex):
            return False
        length = max(len(self.chains), len(other.chains))
        if any(not self.chain(i).compare(other.chain(i)) for i in range(length)):
            return False
        return all(self.differential(i).compare(other.differential(i)) for i in range(length - 1))

    def chain(self, i: int) -> Object:
        """
        Access for chain i.

        RETURN
            chain (Object): chain i
        """
        if 0 <= i < len(self.chains):
            return self.chains[i]
        return type(self.chains[0]).zero()

    def differential(self, i: int) -> Morphism:
        """
        Access for differential d_{i+1}: C_{i+1} -> C_i, treating any i outside [0, len(differentials)) as the implicit
        zero map of the correct shape.

        RETURN
            differential (Morphism): differential i
        """
        if 0 <= i < len(self.differentials):
            return self.differentials[i]
        return self._morphism_class().zero(self.chain(i + 1), self.chain(i))

    def vectorspacesf2(self) -> ChainComplex:
        """
        Converts a chain complex built over the LaurentRing category to the corresponding chain
        complex over VectorSpaceF2, by applying LaurentRing.vectorspacesf2()/
        LaurentRingMorphism.vectorspacesf2() to every chain/differential. Only implemented for
        complexes of LaurentRing/LaurentRingMorphism.

        RETURN
            complex (ChainComplex): the same complex, translated into VectorSpaceF2/VectorSpaceMorphismF2
        """
        if self._morphism_class() is not LaurentRingMorphism:
            raise ValueError(
                f"vectorspacesf2() only implemented for LaurentRingMorphism complexes, got {self._morphism_class().__name__}."
            )
        chains = [chain.vectorspacesf2() for chain in self.chains]
        differentials = [d.vectorspacesf2() for d in self.differentials]
        return ChainComplex(chains, differentials)

    def dual(self) -> ChainComplex:
        """
        Dual of the chain complex. Checks before execution whether underlying function is implemented.

        RETURN
            dualComplex (ChainComplex): dual chain complex, C^*_{i} = C_{i}, d_{C^*, i} = (d_{C, i})^T
        """
        dualChains = list(reversed([chain.dual() for chain in self.chains]))
        dualDifferentials = list(reversed([d.dual() for d in self.differentials]))
        return _rebuild(type(self), ChainComplex, dualChains, dualDifferentials)

    def subcomplex(self, low: int, high: int) -> ChainComplex:
        """
        Selects the subcomplex consisting of the chains C_i with low <= i < high, and the
        differentials between them (chain(i)/differential(i) already treat out-of-range indices
        as the zero object/morphism, so low/high need not lie within [0, len(self.chains))).

        PARAMETERS
            low (int): lowest degree to keep (inclusive)
            high (int): highest degree to keep (exclusive)
        RETURN
            subcomplex (ChainComplex): subcomplex spanning degrees [low, high)
        """
        chains = [self.chain(i) for i in range(low, high)]
        differentials = [self.differential(i) for i in range(low, high - 1)]
        return _rebuild(type(self), ChainComplex, chains, differentials)

    def cycles(self, i: int):
        """
        Computes the kernel of the boundary map d_i: C_i -> C_{i-1}. i may be outside the
        complex's own range, in which case it's treated as the (trivial) zero chain.
        Not implemented for every category.

        PARAMETER
            i (int): index of the chain complex
        RETURN
            kernel (): basis of the kernel, shape (dim(Z_i), dim(C_i)),
                kernel[j] = j-th basis representative of Z_i
        """
        return self.differential(i - 1).kernel()

    def boundaries(self, i: int):
        """
        Computes the image of the boundary map d_{i+1}: C_{i+1} -> C_i. i may be outside the
        complex's own range, in which case it's treated as the (trivial) zero chain.
        Not implemented for every category.

        PARAMETER
            i (int): index of the chain complex
        RETURN
            image (np.ndarray): basis of the image, shape (dim(B_i), dim(C_i)),
                image[j] = j-th basis representative of B_i
        """
        return self.differential(i).image()

    def _homology_representatives(self, i: int):
        """
        Row basis of C_i (as a sparse matrix) representing H_i(C) = Z_i/B_i: stack [B_i; Z_i] and
        take the pivot rows landing in the Z_i block - those are exactly a set of Z_i rows that
        are independent of B_i, i.e. coset representatives of Z_i/B_i. Only implemented for
        VectorSpaceF2.
        """
        _assert_vectorspacef2(self)
        Z = mod2.kernel(self.differential(i - 1).morphism)
        B = mod2.row_basis(self.differential(i).morphism.transpose())
        dimB = B.shape[0]
        pivots = mod2.pivot_rows(vstack((B, Z)).tocsr())
        repRows = [p - dimB for p in pivots if p >= dimB]
        if not repRows:
            return csr_matrix((0, self.chain(i).dimension), dtype=int)
        return Z.tocsr()[repRows, :]

    def homology(self, i: int) -> Object:
        """
        Computes the homology of the chain complex. i may be outside the complex's own range,
        in which case it's treated as the (trivial) zero chain. Only implemented for VectorSpaceF2.

        PARAMETER
            i (int): index of the chain complex
        RETURN
            homology (VectorSpaceF2): the i-th homology H_i, as an object
        """
        _assert_vectorspacef2(self)
        return VectorSpaceF2(self._homology_representatives(i).shape[0])

    def homology_complex(self) -> ChainComplex:
        """
        Computes the chain complex with homology as chains and zero differentials. Only
        implemented for VectorSpaceF2.

        RETURN
            homology (ChainComplex):
        """
        _assert_vectorspacef2(self)
        chains = [self.homology(i) for i in range(len(self.chains))]
        differentials = [VectorSpaceMorphismF2.zero(chains[i + 1], chains[i]) for i in range(len(chains) - 1)]
        return ChainComplex(chains, differentials)

    def homology_projection(self, i: int) -> Morphism:
        """
        Computes a projection onto the homology. Only implemented for VectorSpaceF2.

        PARAMETERS
            i (int): index of the chain complex
        RETURN
            projection (Morphism): projection C_i -> H_i(C)
        """
        _assert_vectorspacef2(self)
        B = mod2.row_basis(self.differential(i).morphism.transpose())
        H = self._homology_representatives(i)
        dimB, dimH = B.shape[0], H.shape[0]
        basis = vstack((B, H)).tocsr()
        complement = mod2.row_complement_basis(basis)
        fullBasisInv = mod2.inverse(vstack((basis, complement)).tocsr())
        projection = fullBasisInv.transpose()[dimB:dimB + dimH, :]
        return VectorSpaceMorphismF2(self.chain(i), self.homology(i), projection)

    def homology_inclusion(self, i: int) -> Morphism:
        """
        Computes an inclusion map from the homology into the chain. Only implemented for VectorSpaceF2.

        PARAMTERS
            i (int): index of the chain complex
        RETURN
            inclusion (Morphism): inclusion H_i(C) -> C_i
        """
        _assert_vectorspacef2(self)
        H = self._homology_representatives(i)
        return VectorSpaceMorphismF2(self.homology(i), self.chain(i), H.transpose())

    def homology_projection_morphism(self) -> ChainMorphism:
        """
        Computes the full projection onto the homology as a chain morphism. Only implemented for
        VectorSpaceF2.

        RETURN
            projection (ChainMorphism): projection chain morphism
        """
        _assert_vectorspacef2(self)
        complex = self.homology_complex()
        morphisms = [self.homology_projection(i) for i in range(len(self.chains))]
        return ChainMorphism(self, complex, morphisms)

    def homology_inclusion_morphism(self) -> ChainMorphism:
        """
        Computes the full inclusion of the homology into the chain complex as chain morphism. Only
        implemented for VectorSpaceF2.

        RETURN
            inclusion (ChainMorphism): inclusion chain morphism
        """
        _assert_vectorspacef2(self)
        complex = self.homology_complex()
        morphisms = [self.homology_inclusion(i) for i in range(len(self.chains))]
        return ChainMorphism(complex, self, morphisms)

    def canonical_homotopy(self) -> list[Morphism]:
        """
        Computes the canonical contracting homotopy. For each degree i, h_i: C_i -> C_{i+1} is the
        composition of the projection C_i -> im(d_{i+1}), the inverse of the isomorphism induced by
        d_{i+1}: C_{i+1}/ker(d_{i+1}) -> im(d_{i+1}), and the inclusion C_{i+1}/ker(d_{i+1}) -> C_{i+1}
        given by a chosen set of coset representatives (a complement of ker(d_{i+1}) in C_{i+1}).

        The projection C_i -> im(d_{i+1}) must be taken along the same complement used to build
        h_{i-1} (a complement of ker(d_i) in C_i, carried over from the previous degree) plus the
        same homology(i) representative used by homology_projection/homology_inclusion - not an
        arbitrary complement of im(d_{i+1}) - otherwise the two-sided identity g*f - id = dh + hd
        generally fails at interior degrees, since it combines terms from two adjacent degrees.

        Only implemented for VectorSpaceF2.

        RETURN
            homotopy (list[Morphism]): homotopy maps, h_i: C_{i} -> C_{i+1}
        """
        _assert_vectorspacef2(self)
        homotopy = []
        prevComplement = csr_matrix((0, self.chain(0).dimension), dtype=int)
        for i in range(len(self.differentials)):
            d = self.differentials[i].morphism
            kernel = mod2.kernel(d)
            complement = mod2.row_complement_basis(kernel)
            image = toolbox.mod2_sparse(complement @ d.transpose())
            dimB = image.shape[0]
            homologyRep = self._homology_representatives(i)
            imageComplement = vstack((prevComplement, homologyRep)).tocsr()
            fullBasisInv = mod2.inverse(vstack((image, imageComplement)).tocsr())
            boundaryCoordinates = csr_matrix(fullBasisInv.transpose()[:dimB, :])
            h = toolbox.mod2_sparse(complement.transpose() @ boundaryCoordinates)
            homotopy.append(VectorSpaceMorphismF2(self.chain(i), self.chain(i + 1), h))
            prevComplement = complement
            
        return homotopy

    def canonical_homotopy_data(self) -> tuple[ChainMorphism, ChainMorphism, list[Morphism]]:
        """
        Returns the canonical homotopy data for the reduction to the homology, as
        (projection, inclusion, homotopy) - not literally a homotopy.SpecialDeformationRetract,
        since that class is built on the old numpy-array ChainComplex/ChainMorphism from
        homotopy.py, an incompatible data model from the Object/Morphism-based classes here. Only
        implemented for VectorSpaceF2.

        RETURN
            data (tuple[ChainMorphism, ChainMorphism, list[Morphism]]): (projection, inclusion, homotopy)
        """
        _assert_vectorspacef2(self)
        return self.homology_projection_morphism(), self.homology_inclusion_morphism(), self.canonical_homotopy()


class ChainMorphism(Morphism):
    """
    Morphism between two chain complexes: a collection of linear maps
    f_i : C_i -> D_i commuting with the differentials.

    PARAMETERS
        source (ChainComplex): source chain complex
        target (ChainComplex): target chain complex
        morphisms (list[np.ndarray]): morphisms[i] = f_i, shape (dim(D_i), dim(C_i))
    """
    def __init__(self, source: ChainComplex, target: ChainComplex, morphisms: list[Morphism]):
        self.source = source
        self.target = target
        self.morphisms = morphisms
        self._check_structure()

    @classmethod
    def identity(cls, sourcetarget: ChainComplex) -> ChainMorphism:
        """
        Initializes the idenity chain map between the same complex: id: C_{i} -> C_{i}.

        PARAMETERS
            (ChainMorphism): identity chain morphism between sourcetarget
        """
        morphismCls = sourcetarget._morphism_class()
        morphisms = [morphismCls.identity(chain) for chain in sourcetarget.chains]
        return cls(sourcetarget, sourcetarget, morphisms)

    @classmethod
    def zero(cls, source: ChainComplex = None, target: ChainComplex = None) -> ChainMorphism:
        """
        Initializes the zero chain map between two complexes: 0: C_{i} -> D_{i}. Every degree is
        implicitly the zero map (see morphism()), so no explicit morphisms need constructing.

        PARAMETERS
            source (ChainComplex): source chain complex
            target (ChainComplex): target chain complex
        """
        if source is None:
            source = ChainComplex.zero()
        if target is None:
            target = ChainComplex.zero()
        return cls(source, target, [])

    def morphism(self, i: int) -> Morphism:
        """
        morphism C_i -> D_i, treating any i outside [0, len(morphisms)) as the implicit zero map of
        the correct shape - lets callers relate two morphisms of different lengths without
        padding them by hand.

        RETURN
            (Morphism): i-th morphism
        """
        if 0 <= i < len(self.morphisms):
            return self.morphisms[i]
        return self._morphism_class().zero(self.source.chain(i), self.target.chain(i))

    def _morphism_class(self):
        if self.morphisms:
            return type(self.morphisms[0])
        return self.source._morphism_class()

    def vectorspacesf2(self) -> ChainMorphism:
        """
        Converts a chain morphism built over the LaurentRing category to the corresponding chain
        morphism over VectorSpaceF2, by applying LaurentRingMorphism.vectorspacesf2() to every
        degree. Only implemented for LaurentRingMorphism chain morphisms.

        RETURN
            morphism (ChainMorphism): the same morphism, translated into VectorSpaceMorphismF2
        """
        if self._morphism_class() is not LaurentRingMorphism:
            raise ValueError(
                f"vectorspacesf2() only implemented for LaurentRingMorphism morphisms, got {self._morphism_class().__name__}."
            )
        morphisms = [m.vectorspacesf2() for m in self.morphisms]
        return ChainMorphism(self.source.vectorspacesf2(), self.target.vectorspacesf2(), morphisms)

    def _check_structure(self):
        length = max(len(self.source.chains), len(self.target.chains))
        for i, f in enumerate(self.morphisms):
            if not f.source.compare(self.source.chain(i)) or not f.target.compare(self.target.chain(i)):
                raise ValueError(f"morphisms[{i}] must be a morphism source.chain({i}) -> target.chain({i}).")
        if self._morphism_class().verifiable:
            for i in range(1, length):
                lhs = self.target.differential(i - 1).times(self.morphism(i))
                rhs = self.morphism(i - 1).times(self.source.differential(i - 1))
                if not lhs.compare(rhs):
                    raise ValueError(f"Chain morphism does not commute at degree {i}.")

    def plus(self, other: ChainMorphism) -> ChainMorphism:
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for addition.")
        length = max(len(self.source.chains), len(self.target.chains))
        morphisms = [self.morphism(i).plus(other.morphism(i)) for i in range(length)]
        return _rebuild(type(self), ChainMorphism, self.source, self.target, morphisms)

    def minus(self, other: ChainMorphism) -> ChainMorphism:
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for subtraction.")
        length = max(len(self.source.chains), len(self.target.chains))
        morphisms = [self.morphism(i).minus(other.morphism(i)) for i in range(length)]
        return _rebuild(type(self), ChainMorphism, self.source, self.target, morphisms)

    def times(self, other: ChainMorphism) -> ChainMorphism:
        """
        Composition self . other : other.source -> self.target.
        """
        if not self.source.compare(other.target):
            raise ValueError("Source of self must match target of other for composition.")
        length = max(len(other.source.chains), len(self.source.chains), len(self.target.chains))
        morphisms = [self.morphism(i).times(other.morphism(i)) for i in range(length)]
        return _rebuild(type(self), ChainMorphism, other.source, self.target, morphisms)

    def oplus(self, other: ChainMorphism) -> ChainMorphism:
        newSource = self.source.oplus(other.source)
        newTarget = self.target.oplus(other.target)
        length = max(len(self.source.chains), len(other.source.chains), len(self.target.chains), len(other.target.chains))
        morphisms = [self.morphism(i).oplus(other.morphism(i)) for i in range(length)]
        return _rebuild(type(self), ChainMorphism, newSource, newTarget, morphisms)

    def otimes(self, other: ChainMorphism) -> ChainMorphism:
        """
        Tensor product f (x) g : A (x) B -> C (x) D, block-diagonal in the same bidiagonal
        block layout as ChainComplex.otimes.
        """
        morphismCls = self._morphism_class()
        selfDegree = len(self.source.chains)
        otherDegree = len(other.source.chains)
        tensorDegree = selfDegree + otherDegree - 1

        source = self.source.otimes(other.source)
        target = self.target.otimes(other.target)

        def blocks(k):
            lo, hi = max(0, k - otherDegree + 1), min(selfDegree - 1, k)
            return list(range(lo, hi + 1)) if lo <= hi else []

        morphisms = []
        for k in range(tensorDegree):
            colBlocks = blocks(k)
            sourceBlocks = [self.source.chain(i).otimes(other.source.chain(k - i)) for i in colBlocks]
            targetBlocks = [self.target.chain(i).otimes(other.target.chain(k - i)) for i in colBlocks]
            entries = {
                (index, index): self.morphism(i).otimes(other.morphism(k - i))
                for index, i in enumerate(colBlocks)
            }
            morphisms.append(_block_morphism(morphismCls, sourceBlocks, targetBlocks, entries))

        return _rebuild(type(self), ChainMorphism, source, target, morphisms)

    def compare(self, other: ChainMorphism) -> bool:
        if not isinstance(other, ChainMorphism):
            return False
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            return False
        length = max(len(self.morphisms), len(other.morphisms))
        return all(self.morphism(i).compare(other.morphism(i)) for i in range(length))

    def is_zero(self) -> bool:
        length = max(len(self.source.chains), len(self.target.chains))
        return all(self.morphism(i).is_zero() for i in range(length))

    def is_empty(self) -> bool:
        return self.source.is_zero() or self.target.is_zero()

    def subcomplex(self, low: int, high: int) -> ChainMorphism:
        """
        Restricts the chain morphism to the degrees low <= i < high: source and target are each
        restricted via ChainComplex.subcomplex(low, high), and the per-degree maps morphism(i)
        (which already treats out-of-range i as the zero morphism) are sliced the same way, so the
        result still commutes with the (equally restricted) differentials of source/target.

        PARAMETERS
            low (int): lowest degree to keep (inclusive)
            high (int): highest degree to keep (exclusive)
        RETURN
            morphism (ChainMorphism): restriction of self to degrees [low, high)
        """
        source = self.source.subcomplex(low, high)
        target = self.target.subcomplex(low, high)
        morphisms = [self.morphism(i) for i in range(low, high)]
        return _rebuild(type(self), ChainMorphism, source, target, morphisms)

    def dual(self) -> ChainMorphism:
        """
        source.dual() and target.dual() each reverse their own chains list around their own
        length, so reversing self.morphisms only lines up correctly when source and target have
        the same number of degrees - which every chain morphism arising from a genuine map of
        complexes does; a length mismatch here means source/target were built inconsistently.
        """
        if len(self.source.chains) != len(self.target.chains):
            raise ValueError("dual() requires source and target to have the same number of degrees.")
        length = len(self.source.chains)
        dualMorphisms = list(reversed([self.morphism(i).dual() for i in range(length)]))
        return _rebuild(type(self), ChainMorphism, self.target.dual(), self.source.dual(), dualMorphisms)

    def kernel_coimage(self):
        """
        Kernel ker(f) of the chain morphism f: A -> B (f = self, A = source) together with the
        coimage coim(f) = A/ker(f): a subcomplex/quotient-complex pair of A, built from the
        per-degree kernel of f via _induced_subcomplex_with_maps. ker(f) is realized as the
        literal kernel subcomplex; coim(f) is realized concretely as a chosen complement of
        ker(f) in A, so coimageInclusion is an actual section of the quotient rather than just
        an abstract quotient object.

        kernelInclusion (inclusion of a genuine subcomplex) and coimageProjection (projection
        onto a genuine quotient complex) are always valid chain maps, independent of the chosen
        complement, so they're built with the checked ChainMorphism constructor. kernelProjection
        and coimageInclusion depend on that choice and are NOT guaranteed to commute with the
        differentials in isolation (a subcomplex need not admit a complementary subcomplex in
        general), so they're built unchecked, the same way mapping_cone_retract's auxiliary maps
        are (see _unchecked_chain_morphism).

        Only implemented for VectorSpaceF2.

        RETURN
            kernel (ChainComplex): the subcomplex ker(f) of A
            coimage (ChainComplex): the (concretely realized) quotient coim(f) = A/ker(f)
            kernelInclusion (ChainMorphism): canonical inclusion ker(f) -> A
            coimageInclusion (ChainMorphism): inclusion coim(f) -> A along the chosen complement
            kernelProjection (ChainMorphism): projection A -> ker(f) along the chosen complement
            coimageProjection (ChainMorphism): canonical quotient projection A -> coim(f)
        """
        _assert_vectorspacef2(self)
        length = len(self.source.chains)
        kernelBases = [mod2.kernel(self.morphism(i).morphism) for i in range(length)]

        kernel, kernelProjMats, kernelInclMats = _induced_subcomplex_with_maps(
            kernelBases, self.source.differential, length, keepComplement=False)
        coimage, coimageProjMats, coimageInclMats = _induced_subcomplex_with_maps(
            kernelBases, self.source.differential, length, keepComplement=True)

        kernelInclusion = ChainMorphism(kernel, self.source, [
            VectorSpaceMorphismF2(kernel.chain(i), self.source.chain(i), kernelInclMats[i].transpose())
            for i in range(length)
        ])
        coimageProjection = ChainMorphism(self.source, coimage, [
            VectorSpaceMorphismF2(self.source.chain(i), coimage.chain(i), coimageProjMats[i])
            for i in range(length)
        ])
        kernelProjection = _unchecked_chain_morphism(self.source, kernel, [
            VectorSpaceMorphismF2(self.source.chain(i), kernel.chain(i), kernelProjMats[i])
            for i in range(length)
        ])
        coimageInclusion = _unchecked_chain_morphism(coimage, self.source, [
            VectorSpaceMorphismF2(coimage.chain(i), self.source.chain(i), coimageInclMats[i].transpose())
            for i in range(length)
        ])

        return kernel, coimage, kernelInclusion, coimageInclusion, kernelProjection, coimageProjection


    def image_cokernel(self):
        """
        Image im(f) of the chain morphism f: A -> B (f = self, B = target) together with the
        cokernel coker(f) = B/im(f): mirrors kernel_coimage on the target side, built from the
        per-degree image of f (row basis of f) instead of the per-degree kernel.

        imageInclusion (inclusion of a genuine subcomplex) and cokernelProjection (projection
        onto a genuine quotient complex) are always valid chain maps, independent of the chosen
        complement, so they're built with the checked ChainMorphism constructor. imageProjection
        and cokernelInclusion depend on that choice and are NOT guaranteed to commute with the
        differentials in isolation, so they're built unchecked (see kernel_coimage).

        Only implemented for VectorSpaceF2.

        RETURN
            image (ChainComplex): the subcomplex im(f) of B
            cokernel (ChainComplex): the (concretely realized) quotient coker(f) = B/im(f)
            imageInclusion (ChainMorphism): canonical inclusion im(f) -> B
            cokernelInclusion (ChainMorphism): inclusion coker(f) -> B along the chosen complement
            imageProjection (ChainMorphism): projection B -> im(f) along the chosen complement
            cokernelProjection (ChainMorphism): canonical quotient projection B -> coker(f)
        """
        _assert_vectorspacef2(self)
        length = len(self.target.chains)
        imageBases = [mod2.row_basis(self.morphism(i).morphism.transpose()) for i in range(length)]

        image, imageProjMats, imageInclMats = _induced_subcomplex_with_maps(
            imageBases, self.target.differential, length, keepComplement=False)
        cokernel, cokernelProjMats, cokernelInclMats = _induced_subcomplex_with_maps(
            imageBases, self.target.differential, length, keepComplement=True)

        imageInclusion = ChainMorphism(image, self.target, [
            VectorSpaceMorphismF2(image.chain(i), self.target.chain(i), imageInclMats[i].transpose())
            for i in range(length)
        ])
        cokernelProjection = ChainMorphism(self.target, cokernel, [
            VectorSpaceMorphismF2(self.target.chain(i), cokernel.chain(i), cokernelProjMats[i])
            for i in range(length)
        ])
        imageProjection = _unchecked_chain_morphism(self.target, image, [
            VectorSpaceMorphismF2(self.target.chain(i), image.chain(i), imageProjMats[i])
            for i in range(length)
        ])
        cokernelInclusion = _unchecked_chain_morphism(cokernel, self.target, [
            VectorSpaceMorphismF2(cokernel.chain(i), self.target.chain(i), cokernelInclMats[i].transpose())
            for i in range(length)
        ])

        return image, cokernel, imageInclusion, cokernelInclusion, imageProjection, cokernelProjection


    def split_kernel_coimage(self):
        """
        kernel_coimage(), but with kernelProjection/coimageInclusion replaced by genuine, checked
        chain morphisms r: A -> ker(f) and s: coim(f) -> A, GIVEN THE ASSUMPTION that the short
        exact sequence 0 -> ker(f) -> A -> coim(f) -> 0 splits as chain complexes.

        Writes r = r0 + w.q, where r0/q/kappa/iota are kernel_coimage()'s (possibly non-chain-map)
        pieces and w: coim(f) -> ker(f) is a degreewise correction chosen so that the "defect"
        delta(i) = dK(i)@r0(i+1) + r0(i)@dA(i) (which always factors through q(i+1) as
        delta'(i) = delta(i)@iota(i+1), since kappa is a genuine chain map) is exactly cancelled:
        dK(i)@w(i+1) + w(i)@dQ(i) = delta'(i) for every degree. This is one global linear system
        coupling every w(i) to its neighbors w(i-1)/w(i+1) (not solvable degree-by-degree in
        isolation), solved at once by vectorizing every w(i) (column-major) and assembling one big
        sparse block operator via Kronecker products (vec(AXB) = (B^T kron A) vec(X)), then calling
        toolbox.mod2_solve_particular for a particular solution - guaranteed to exist exactly when
        the SES splits, which is exactly the hypothesis being assumed here.

        s is then derived from r via s(i) = (I - kappa(i)@r(i)) @ iota(i): kappa@r is idempotent
        (since r@kappa=I already holds regardless of w), so I-kappa@r is the projector onto a
        complementary subcomplex of ker(f) inside A that's isomorphic to coim(f) via q; s is the
        inverse of that isomorphism, composed with iota's inclusion back into A.

        Both r and s are built through the checked ChainMorphism constructor (unlike
        kernel_coimage()'s kernelProjection/coimageInclusion, which use _unchecked_chain_morphism)
        - if the splitting assumption is false, mod2_solve_particular raises first (a direct,
        specific diagnostic); if it were somehow still wrong despite that, ChainMorphism(...)'s own
        degreewise commutativity check would catch it as a second, independent safety net.

        Note on scale: mod2.inverse densifies internally, so the solve's memory cost is
        O(rows(D_total) * rank(D_total)), and D_total's size is a *product* of adjacent per-degree
        kernel/coimage dimensions, not a sum - fine at the scale exercised by this repo's existing
        examples, but worth revisiting before calling this on much larger complexes.

        Only implemented for VectorSpaceF2.

        RETURN
            kernel (ChainComplex): same as kernel_coimage()
            coimage (ChainComplex): same as kernel_coimage()
            kernelInclusion (ChainMorphism): same as kernel_coimage(), inclusion ker(f) -> A
            coimageInclusion (ChainMorphism): genuine checked section coim(f) -> A of coimageProjection
            kernelProjection (ChainMorphism): genuine checked retraction A -> ker(f) of kernelInclusion
            coimageProjection (ChainMorphism): same as kernel_coimage(), canonical quotient A -> coim(f)
        RAISES
            ValueError: if the kernel-coimage short exact sequence does not split as chain complexes
        """
        _assert_vectorspacef2(self)
        kernel, coimage, kernelInclusion, coimageInclusion0, kernelProjection0, coimageProjection = \
            self.kernel_coimage()
        length = len(self.source.chains)

        kap  = [kernelInclusion.morphism(i).morphism for i in range(length)]
        r0   = [kernelProjection0.morphism(i).morphism for i in range(length)]
        q    = [coimageProjection.morphism(i).morphism for i in range(length)]
        iota = [coimageInclusion0.morphism(i).morphism for i in range(length)]
        dA   = [self.source.differential(i).morphism for i in range(length - 1)]
        dK   = [kernel.differential(i).morphism for i in range(length - 1)]
        dQ   = [coimage.differential(i).morphism for i in range(length - 1)]
        Kdim = [c.dimension for c in kernel.chains]
        Qdim = [c.dimension for c in coimage.chains]

        # delta'(i) = (dK(i)@r0(i+1) + r0(i)@dA(i)) @ iota(i+1), for i in [0, length-1)
        deltaPrime = [
            toolbox.mod2_sparse((dK[i] @ r0[i + 1] + r0[i] @ dA[i]) @ iota[i + 1])
            for i in range(length - 1)
        ]

        # Unknowns w(i): K_i x Q_i, flattened column-major, concatenated over i=0..length-1.
        sizes = [Kdim[i] * Qdim[i] for i in range(length)]
        offsets = [0]
        for size in sizes:
            offsets.append(offsets[-1] + size)
        totalVars = offsets[-1]

        # Equation i (i=0..length-2): dK(i)@w(i+1) + w(i)@dQ(i) = delta'(i)
        #   vec(dK(i)@w(i+1)) = kron(I_{Q_{i+1}}, dK(i)) @ vec(w(i+1))   -- writes into w(i+1)'s slot
        #   vec(w(i)@dQ(i))   = kron(dQ(i)^T, I_{K_i})   @ vec(w(i))    -- writes into w(i)'s slot
        # Degree 0 only ever appears via its w(i) slot (equation i=0); degree length-1 only ever
        # appears via its w(i+1) slot (equation i=length-2) - boundaries fall out of the range
        # bounds automatically, no special-casing needed.
        rowBlocks, rhsBlocks = [], []
        for i in range(length - 1):
            rowSize = Kdim[i] * Qdim[i + 1]
            coeffNext = kron(eye(Qdim[i + 1], format="csr", dtype=int), dK[i], format="csr")
            coeffCur = kron(dQ[i].transpose(), eye(Kdim[i], format="csr", dtype=int), format="csr")
            row = csr_matrix((rowSize, totalVars), dtype=int).tolil()
            row[:, offsets[i + 1]:offsets[i + 2]] = coeffNext
            row[:, offsets[i]:offsets[i + 1]] = coeffCur
            rowBlocks.append(toolbox.mod2_sparse(row.tocsr()))
            rhsBlocks.append(deltaPrime[i].reshape((rowSize, 1), order="F"))

        D_total = vstack(rowBlocks, format="csr") if rowBlocks else csr_matrix((0, totalVars), dtype=int)
        rhs = vstack(rhsBlocks, format="csr") if rhsBlocks else csr_matrix((0, 1), dtype=int)

        try:
            xVec = toolbox.mod2_solve_particular(D_total, rhs)
        except ValueError as exc:
            raise ValueError(
                "split_kernel_coimage(): the kernel-coimage short exact sequence does not split "
                "as chain complexes - no chain-map retraction/section exists."
            ) from exc

        w = [
            xVec[offsets[i]:offsets[i + 1], :].reshape((Kdim[i], Qdim[i]), order="F")
            for i in range(length)
        ]
        r = [toolbox.mod2_sparse(r0[i] + w[i] @ q[i]) for i in range(length)]

        kernelProjection = ChainMorphism(self.source, kernel, [
            VectorSpaceMorphismF2(self.source.chain(i), kernel.chain(i), r[i]) for i in range(length)
        ])

        e = [
            toolbox.mod2_sparse(eye(kap[i].shape[0], format="csr", dtype=int) - kap[i] @ r[i])
            for i in range(length)
        ]
        s = [toolbox.mod2_sparse(e[i] @ iota[i]) for i in range(length)]

        coimageInclusion = ChainMorphism(coimage, self.source, [
            VectorSpaceMorphismF2(coimage.chain(i), self.source.chain(i), s[i]) for i in range(length)
        ])

        return kernel, coimage, kernelInclusion, coimageInclusion, kernelProjection, coimageProjection


    def split_image_cokernel(self):
        """
        image_cokernel(), but with imageProjection/cokernelInclusion replaced by genuine, checked
        chain morphisms r: B -> im(f) and s: coker(f) -> B, GIVEN THE ASSUMPTION that the short
        exact sequence 0 -> im(f) -> B -> coker(f) -> 0 splits as chain complexes.

        Mirrors split_kernel_coimage() exactly, with source/A/ker(f)/coim(f) replaced by
        target/B/im(f)/coker(f) respectively - image_cokernel()'s imageProjection/cokernelInclusion
        satisfy the same biorthogonality identities as kernel_coimage()'s kernelProjection/
        coimageInclusion, so the same defect-cancellation argument (solving one global sparse
        linear system via toolbox.mod2_solve_particular, see split_kernel_coimage()'s docstring
        for the full derivation) applies verbatim under this relabeling.

        Only implemented for VectorSpaceF2.

        RETURN
            image (ChainComplex): same as image_cokernel()
            cokernel (ChainComplex): same as image_cokernel()
            imageInclusion (ChainMorphism): same as image_cokernel(), inclusion im(f) -> B
            cokernelInclusion (ChainMorphism): genuine checked section coker(f) -> B of cokernelProjection
            imageProjection (ChainMorphism): genuine checked retraction B -> im(f) of imageInclusion
            cokernelProjection (ChainMorphism): same as image_cokernel(), canonical quotient B -> coker(f)
        RAISES
            ValueError: if the image-cokernel short exact sequence does not split as chain complexes
        """
        _assert_vectorspacef2(self)
        image, cokernel, imageInclusion, cokernelInclusion0, imageProjection0, cokernelProjection = \
            self.image_cokernel()
        length = len(self.target.chains)

        kap  = [imageInclusion.morphism(i).morphism for i in range(length)]
        r0   = [imageProjection0.morphism(i).morphism for i in range(length)]
        q    = [cokernelProjection.morphism(i).morphism for i in range(length)]
        iota = [cokernelInclusion0.morphism(i).morphism for i in range(length)]
        dB   = [self.target.differential(i).morphism for i in range(length - 1)]
        dIm  = [image.differential(i).morphism for i in range(length - 1)]
        dCok = [cokernel.differential(i).morphism for i in range(length - 1)]
        Imdim = [c.dimension for c in image.chains]
        Cokdim = [c.dimension for c in cokernel.chains]

        # delta'(i) = (dIm(i)@r0(i+1) + r0(i)@dB(i)) @ iota(i+1), for i in [0, length-1)
        deltaPrime = [
            toolbox.mod2_sparse((dIm[i] @ r0[i + 1] + r0[i] @ dB[i]) @ iota[i + 1])
            for i in range(length - 1)
        ]

        # Unknowns w(i): Im_i x Cok_i, flattened column-major, concatenated over i=0..length-1.
        sizes = [Imdim[i] * Cokdim[i] for i in range(length)]
        offsets = [0]
        for size in sizes:
            offsets.append(offsets[-1] + size)
        totalVars = offsets[-1]

        # Equation i (i=0..length-2): dIm(i)@w(i+1) + w(i)@dCok(i) = delta'(i)
        rowBlocks, rhsBlocks = [], []
        for i in range(length - 1):
            rowSize = Imdim[i] * Cokdim[i + 1]
            coeffNext = kron(eye(Cokdim[i + 1], format="csr", dtype=int), dIm[i], format="csr")
            coeffCur = kron(dCok[i].transpose(), eye(Imdim[i], format="csr", dtype=int), format="csr")
            row = csr_matrix((rowSize, totalVars), dtype=int).tolil()
            row[:, offsets[i + 1]:offsets[i + 2]] = coeffNext
            row[:, offsets[i]:offsets[i + 1]] = coeffCur
            rowBlocks.append(toolbox.mod2_sparse(row.tocsr()))
            rhsBlocks.append(deltaPrime[i].reshape((rowSize, 1), order="F"))

        D_total = vstack(rowBlocks, format="csr") if rowBlocks else csr_matrix((0, totalVars), dtype=int)
        rhs = vstack(rhsBlocks, format="csr") if rhsBlocks else csr_matrix((0, 1), dtype=int)

        try:
            xVec = toolbox.mod2_solve_particular(D_total, rhs)
        except ValueError as exc:
            raise ValueError(
                "split_image_cokernel(): the image-cokernel short exact sequence does not split "
                "as chain complexes - no chain-map retraction/section exists."
            ) from exc

        w = [
            xVec[offsets[i]:offsets[i + 1], :].reshape((Imdim[i], Cokdim[i]), order="F")
            for i in range(length)
        ]
        r = [toolbox.mod2_sparse(r0[i] + w[i] @ q[i]) for i in range(length)]

        imageProjection = ChainMorphism(self.target, image, [
            VectorSpaceMorphismF2(self.target.chain(i), image.chain(i), r[i]) for i in range(length)
        ])

        e = [
            toolbox.mod2_sparse(eye(kap[i].shape[0], format="csr", dtype=int) - kap[i] @ r[i])
            for i in range(length)
        ]
        s = [toolbox.mod2_sparse(e[i] @ iota[i]) for i in range(length)]

        cokernelInclusion = ChainMorphism(cokernel, self.target, [
            VectorSpaceMorphismF2(cokernel.chain(i), self.target.chain(i), s[i]) for i in range(length)
        ])

        return image, cokernel, imageInclusion, cokernelInclusion, imageProjection, cokernelProjection


    def cone(self) -> ChainComplex:
        """
        Mapping cone of the chain complex morphism f: C -> D:
            objects: MC(f)_i = D_i (+) C_{i-1}
            differentials d_{MC(f),i} = [[d_{D,i}, f_i], [0, d_{C,i-1}]]
        D first, C second (matching Grid's row order, where the row carrying the connecting map
        f sits below the row it maps into) - not the other convention some texts use.
        Source and target may have any number of degrees; degrees past either complex's own range are treated as the
        zero chain, so e.g. if target is longer than
        source, the "extra" trailing degrees are pure target with no C contribution.

        RETURN
            complex (ChainComplex): mapping cone chain complex of f
        """
        morphismCls = self._morphism_class()
        degrees = max(len(self.source.chains) + 1, len(self.target.chains))

        chains = [self.target.chain(i).oplus(self.source.chain(i - 1)) for i in range(degrees)]

        differentials = []
        for k in range(degrees - 1):
            sourceBlocks = [self.target.chain(k + 1), self.source.chain(k)]
            targetBlocks = [self.target.chain(k), self.source.chain(k - 1)]
            entries = {
                (0, 0): self.target.differential(k),
                (0, 1): self.morphism(k),
                (1, 1): self.source.differential(k - 1),
            }
            differentials.append(_block_morphism(morphismCls, sourceBlocks, targetBlocks, entries))

        return _rebuild(type(self.source), ChainComplex, chains, differentials)

    def mapping_cone_retract(self):
        """
        Special deformation retract of the mapping cone MC(f) onto ker(f)[-1] (+) coker(f), by the
        elementary-vector-space construction: writing source = ker(f) (+) coim(f) and
        target = im(f) (+) coker(f), MC(f)_i = target_i (+) source_{i-1} decomposes into 4 blocks
        (im_i, coker_i, ker_{i-1}, coim_{i-1}). The "naive" maps
            p0_i(im, coker, ker, coim) = (ker, coker)
            c0_i(ker, coker) = (0, coker, ker, 0)
            h_i(im, coker, ker, coim) = (0, 0, 0, K_i(im))     where K_i = (f_i|coim(f))^{-1}
        satisfy p0.c0=id, h.c0=0, p0.h=0, h.h=0 unconditionally (pure linear algebra of the block
        structure), but are only chain maps w.r.t. the "unperturbed" cone differential that ignores
        two leakage terms coming from kernel_coimage()/image_cokernel()'s arbitrary (not
        necessarily differential-compatible) complements: beta_n: coker_{n+1} -> im_n (from d_B
        applied to a coker representative landing partly back in im(f)) and gamma_n: coim_{n+1} ->
        ker_n (symmetrically, from d_A applied to a coim representative). The actual cone
        differential is d_X0 + delta, delta built from beta/gamma - p0, c0 as coded are NOT
        chain maps of the real complex in general (this was the bug: neither p nor c commuted).

        Since coim(f) (+) im(f) is *always* contractible via h (unconditionally - h doesn't depend
        on any complement choice), the Basic Perturbation Lemma applies unconditionally to correct
        this: with phi := h.delta, psi := delta.h (both nilpotent here - phi^2=psi^2=0, since h only
        ever reads/writes the im/coim slots and delta only ever reads/writes the other two, so two
        applications always hit an all-zero slot), the corrected data
            p = p0 + p0.psi            c = c0 + phi.c0            h unchanged
            d_Y = kernel.differential (+) cokernel.differential + p0.delta.(1+phi).c0
        is a genuine special deformation retract of the real MC(f) onto ker(f)[-1] (+) coker(f)
        equipped with this (possibly off-diagonal-corrected) d_Y - verified numerically against a
        non-split example before being written here. Only implemented for VectorSpaceF2.

        Also returns the (corrected) biproduct structure maps of ker(f)[-1] (+) coker(f): the two
        injections and two projections satisfy the usual biproduct identities w.r.t. the PLAIN
        (uncorrected) kernel.differential (+) cokernel.differential --
        kernelSumProjection . kernelSumInjection = id on ker(f)[-1], cokernelSumProjection .
        cokernelSumInjection = id on coker(f), the cross composites kernelSumProjection .
        cokernelSumInjection and cokernelSumProjection . kernelSumInjection are 0, and
        kernelSumInjection . kernelSumProjection + cokernelSumInjection . cokernelSumProjection
        = id on the direct sum. Against the CORRECTED d_Y used by the retract above, though,
        kernelSumInjection/cokernelSumProjection stay genuine chain maps (verified numerically -
        the correction only ever touches the ker(f)[-1]<-coker(f) block, which these two never
        read from/write into), but kernelSumProjection/cokernelSumInjection are NOT guaranteed to
        individually be chain maps of the corrected d_Y (same "arbitrary complement" phenomenon one
        level up - there's no local contracting homotopy between ker(f)[-1] and coker(f) the way h
        provides one between coim(f) and im(f)), so they come back built with
        _unchecked_chain_morphism, exactly like kernel_coimage()/image_cokernel()'s analogous pieces.

        RETURN
            kernelSumInjection (ChainMorphism): injection ker(f)[-1] -> ker(f)[-1] (+) coker(f)
            kernelSumProjection (ChainMorphism): projection ker(f)[-1] (+) coker(f) -> ker(f)[-1]
                (unchecked - not guaranteed to individually commute, see above)
            cokernelSumInjection (ChainMorphism): injection coker(f) -> ker(f)[-1] (+) coker(f)
                (unchecked - not guaranteed to individually commute, see above)
            cokernelSumProjection (ChainMorphism): projection ker(f)[-1] (+) coker(f) -> coker(f)
            retract (SpecialDeformationRetract): (MC(f), ker(f)[-1] (+) coker(f) with corrected d_Y, p, c, h)
        """
        from .homotopy import SpecialDeformationRetract

        _assert_vectorspacef2(self)
        A, B = self.source, self.target

        # kernel_inclusion/cokernel_projection are always valid chain maps (inclusion of a
        # subcomplex, projection onto a quotient complex) and come back from kernel_coimage()/
        # image_cokernel() built through the checked, validated ChainMorphism constructor.
        # kernel_projection/coimage_inclusion/image_projection/cokernel_inclusion are NOT
        # guaranteed valid in isolation (see _unchecked_chain_morphism) and come back unchecked.
        kernelRaw, coimageComplex, kernelInclusion, coimageInclusion, kernelProjection, coimageProjection = self.kernel_coimage()
        imageComplex, cokernel, imageInclusion, cokernelInclusion, imageProjection, cokernelProjection = self.image_cokernel()

        # K = ker(f)[-1]: same idiom as the shift used elsewhere in this codebase (e.g.
        # mc_qgpu.py's fCC) -- prepend a zero chain so that K.chain(i) = kernelRaw.chain(i - 1).
        # Over F2, -x = x, so the sign flip a genuine [-1] shift carries doesn't affect anything.
        kernel = ChainComplex(
            [VectorSpaceF2.zero()] + kernelRaw.chains,
            [VectorSpaceMorphismF2.zero(source=kernelRaw.chain(0))] + kernelRaw.differentials
        )

        cone = self.cone()
        dirSumPlain = kernel.oplus(cokernel)
        length = len(cone.chains)

        def zeroCone(i):
            return VectorSpaceMorphismF2.zero(cone.chain(i), cone.chain(i))

        # K_i: im(f_i) -> coim(f_i), the inverse of the iso f_i|coim(f_i): coim(f_i) -> im(f_i)
        # induced by f -- both sides have the same dimension (rank-nullity), so mod2.inverse's
        # left inverse (its only supported case) is automatically a genuine two-sided inverse here.
        fRestricted = [
            imageProjection.morphism(i).times(self.morphism(i)).times(coimageInclusion.morphism(i))
            for i in range(len(B.chains))
        ]
        kInverse = [
            VectorSpaceMorphismF2(fr.target, fr.source, mod2.inverse(fr.morphism))
            for fr in fRestricted
        ]

        pMorphisms, cMorphisms = [], []
        for i in range(length):
            sourceBlocksP = [B.chain(i), A.chain(i - 1)]
            targetBlocksP = [kernel.chain(i), cokernel.chain(i)]
            pMorphisms.append(_block_morphism(VectorSpaceMorphismF2, sourceBlocksP, targetBlocksP, {
                (0, 1): kernelProjection.morphism(i - 1),
                (1, 0): cokernelProjection.morphism(i),
            }))
            cMorphisms.append(_block_morphism(VectorSpaceMorphismF2, targetBlocksP, sourceBlocksP, {
                (0, 1): cokernelInclusion.morphism(i),
                (1, 0): kernelInclusion.morphism(i - 1),
            }))

        hMorphisms = []
        for i in range(length - 1):
            sourceBlocksH = [B.chain(i), A.chain(i - 1)]
            targetBlocksH = [B.chain(i + 1), A.chain(i)]
            entry = coimageInclusion.morphism(i).times(kInverse[i].times(imageProjection.morphism(i))) if i < len(kInverse) else None
            entries = {(1, 0): entry} if entry is not None else {}
            hMorphisms.append(_block_morphism(VectorSpaceMorphismF2, sourceBlocksH, targetBlocksH, entries))

        def h(i):
            return hMorphisms[i] if 0 <= i < len(hMorphisms) else zeroCone(i)

        # delta(i): cone.chain(i+1) -> cone.chain(i), the leakage the naive p0/c0/h miss: an
        # im_i <- coker_{i+1} block (from d_B not respecting cokernel_inclusion's arbitrary
        # complement) and a ker_{i-1} <- coim_i block (symmetrically, from d_A not respecting
        # coimage_inclusion's arbitrary complement).
        def deltaMorphism(i):
            sourceBlocks = [B.chain(i + 1), A.chain(i)]
            targetBlocks = [B.chain(i), A.chain(i - 1)]
            entries = {}
            if 0 <= i < len(B.chains) - 1:
                beta = imageProjection.morphism(i).times(B.differential(i)).times(cokernelInclusion.morphism(i + 1))
                entries[(0, 0)] = imageInclusion.morphism(i).times(beta).times(cokernelProjection.morphism(i + 1))
            if i - 1 >= 0:
                gamma = kernelProjection.morphism(i - 1).times(A.differential(i - 1)).times(coimageInclusion.morphism(i))
                entries[(1, 1)] = kernelInclusion.morphism(i - 1).times(gamma).times(coimageProjection.morphism(i))
            return _block_morphism(VectorSpaceMorphismF2, sourceBlocks, targetBlocks, entries)

        def delta(i):
            return deltaMorphism(i) if 0 <= i < length - 1 else zeroCone(i)

        # phi = h.delta, psi = delta.h : cone.chain(i) -> cone.chain(i), both nilpotent (phi^2=
        # psi^2=0) since delta only reads/writes the im/coker-vs-ker/coim-crossing blocks that h
        # never touches, and vice versa - so (1+phi)/(1+psi) are their own exact inverses (mod 2)
        # and the Basic Perturbation Lemma's geometric series truncates after one term.
        def phi(i):
            return h(i - 1).times(delta(i - 1))

        def psi(i):
            return delta(i).times(h(i))

        pCorrected = [pMorphisms[i].plus(pMorphisms[i].times(psi(i))) for i in range(length)]
        cCorrected = [cMorphisms[i].plus(phi(i).times(cMorphisms[i])) for i in range(length)]

        dYCorrection = [
            pMorphisms[i].times(delta(i)).times(
                VectorSpaceMorphismF2.identity(cone.chain(i + 1)).plus(phi(i + 1))
            ).times(cMorphisms[i + 1])
            for i in range(len(dirSumPlain.differentials))
        ]
        dirSum = ChainComplex(dirSumPlain.chains, [
            dirSumPlain.differentials[i].plus(dYCorrection[i]) for i in range(len(dirSumPlain.differentials))
        ])

        p = ChainMorphism(cone, dirSum, pCorrected)
        c = ChainMorphism(dirSum, cone, cCorrected)
        retract = SpecialDeformationRetract(p, c, hMorphisms)

        # Canonical biproduct injections/projections of ker(f)[-1] (+) coker(f), built degree-wise
        # with the same _injections/_projections helpers _block_morphism uses. kernelSumInjection/
        # cokernelSumProjection stay checked (the corrected d_Y's only new entry is a
        # ker(f)[-1]<-coker(f) block, which neither of these reads from/writes into); the other two
        # are built unchecked (see the docstring above and _unchecked_chain_morphism).
        kernelSumInjectionMorphisms, cokernelSumInjectionMorphisms = [], []
        kernelSumProjectionMorphisms, cokernelSumProjectionMorphisms = [], []
        for i in range(len(dirSum.chains)):
            blocks = [kernel.chain(i), cokernel.chain(i)]
            kernelInj, cokernelInj = _injections(VectorSpaceMorphismF2, blocks)
            kernelProj, cokernelProj = _projections(VectorSpaceMorphismF2, blocks)
            kernelSumInjectionMorphisms.append(kernelInj)
            cokernelSumInjectionMorphisms.append(cokernelInj)
            kernelSumProjectionMorphisms.append(kernelProj)
            cokernelSumProjectionMorphisms.append(cokernelProj)

        kernelSumInjection = ChainMorphism(kernel, dirSum, kernelSumInjectionMorphisms)
        cokernelSumInjection = _unchecked_chain_morphism(cokernel, dirSum, cokernelSumInjectionMorphisms)
        kernelSumProjection = _unchecked_chain_morphism(dirSum, kernel, kernelSumProjectionMorphisms)
        cokernelSumProjection = ChainMorphism(dirSum, cokernel, cokernelSumProjectionMorphisms)

        return kernelSumInjection, kernelSumProjection, cokernelSumInjection, cokernelSumProjection, retract
