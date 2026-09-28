from __future__ import annotations
from .category import *
from ldpc import mod2
from scipy.sparse import csr_matrix, eye, kron, vstack
from .vectorspacef2 import VectorSpaceF2, VectorSpaceMorphismF2
from .. import toolbox
from .laurentring import LaurentRingMorphism


def _assert_vectorspacef2(self):
    morphismCls = self._morphism_class()
    assert morphismCls is VectorSpaceMorphismF2, (
        f"{type(self).__name__} method only implemented for VectorSpaceMorphismF2, got {morphismCls.__name__}."
    )


def split_short_exact_sequence(inclusion: ChainMorphism, retraction: list[Morphism], projection: ChainMorphism, section: list[Morphism]) -> tuple[ChainMorphism, ChainMorphism]:
    """
    Corrects a candidate degreewise retraction/section of a split short exact sequence of chain
    complexes 0 -> A -inclusion-> B -projection-> C -> 0 into genuine chain morphisms B -> A /
    C -> B. Solves one global sparse linear system (Kronecker-vectorized, since neighboring
    degrees are coupled) for the correction via toolbox.mod2_solve_particular - solvable exactly
    when the sequence splits as chain complexes.

    PARAMETERS
        inclusion (ChainMorphism): A -> B
        retraction (list[Morphism]): candidate retraction, retraction[d]: B_d -> A_d
        projection (ChainMorphism): B -> C
        section (list[Morphism]): candidate section, section[d]: C_d -> B_d
    RETURN
        retraction (ChainMorphism): B -> A
        section (ChainMorphism): C -> B
    RAISES
        ValueError: if the sequence does not split as chain complexes
    """
    A, B, C = inclusion.source, inclusion.target, projection.target
    _assert_vectorspacef2(B)
    length = len(B.chains)

    iMat = [inclusion.morphism(d).morphism for d in range(length)]
    rMat = [retraction[d].morphism for d in range(length)]
    pMat = [projection.morphism(d).morphism for d in range(length)]
    sMat = [section[d].morphism for d in range(length)]
    dB = [B.differential(d).morphism for d in range(length - 1)]
    dA = [A.differential(d).morphism for d in range(length - 1)]
    dC = [C.differential(d).morphism for d in range(length - 1)]

    Adim = [m.shape[1] for m in iMat]
    Cdim = [m.shape[0] for m in pMat]

    deltaPrime = [
        toolbox.mod2_sparse((dA[d] @ rMat[d + 1] + rMat[d] @ dB[d]) @ sMat[d + 1])
        for d in range(length - 1)
    ]

    # Unknowns w(d): A_d x C_d, flattened column-major, concatenated over d=0..length-1.
    sizes = [Adim[d] * Cdim[d] for d in range(length)]
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + size)
    totalVars = offsets[-1]

    # Equation d (d=0..length-2): dA(d)@w(d+1) + w(d)@dC(d) = delta'(d)
    #   vec(dA(d)@w(d+1)) = kron(I_{C_{d+1}}, dA(d)) @ vec(w(d+1))  -- writes into w(d+1)'s slot
    #   vec(w(d)@dC(d))   = kron(dC(d)^T, I_{A_d})   @ vec(w(d))    -- writes into w(d)'s slot
    # Degree 0 only ever appears via its w(d) slot (equation d=0); degree length-1 only ever
    # appears via its w(d+1) slot (equation d=length-2) - boundaries fall out of the range
    # bounds automatically, no special-casing needed.
    rowBlocks, rhsBlocks = [], []
    for d in range(length - 1):
        rowSize = Adim[d] * Cdim[d + 1]
        coeffNext = kron(eye(Cdim[d + 1], format="csr", dtype=int), dA[d], format="csr")
        coeffCur = kron(dC[d].transpose(), eye(Adim[d], format="csr", dtype=int), format="csr")
        row = csr_matrix((rowSize, totalVars), dtype=int).tolil()
        row[:, offsets[d + 1]:offsets[d + 2]] = coeffNext
        row[:, offsets[d]:offsets[d + 1]] = coeffCur
        rowBlocks.append(toolbox.mod2_sparse(row.tocsr()))
        rhsBlocks.append(deltaPrime[d].reshape((rowSize, 1), order="F"))

    D_total = vstack(rowBlocks, format="csr") if rowBlocks else csr_matrix((0, totalVars), dtype=int)
    rhs = vstack(rhsBlocks, format="csr") if rhsBlocks else csr_matrix((0, 1), dtype=int)

    try:
        xVec = toolbox.mod2_solve_particular(D_total, rhs)
    except ValueError as exc:
        raise ValueError(
            "split_short_exact_sequence(): the sequence does not split as chain complexes - no "
            "chain-map retraction/section exists."
        ) from exc

    w = [
        xVec[offsets[d]:offsets[d + 1], :].reshape((Adim[d], Cdim[d]), order="F")
        for d in range(length)
    ]
    correctedR = [toolbox.mod2_sparse(rMat[d] + w[d] @ pMat[d]) for d in range(length)]

    e = [
        toolbox.mod2_sparse(eye(iMat[d].shape[0], format="csr", dtype=int) - iMat[d] @ correctedR[d])
        for d in range(length)
    ]
    correctedS = [toolbox.mod2_sparse(e[d] @ sMat[d]) for d in range(length)]

    retraction = ChainMorphism(B, A, [
        VectorSpaceMorphismF2(B.chain(d), A.chain(d), correctedR[d]) for d in range(length)
    ])
    section = ChainMorphism(C, B, [
        VectorSpaceMorphismF2(C.chain(d), B.chain(d), correctedS[d]) for d in range(length)
    ])
    return retraction, section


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
        return ChainComplex(chains, differentials)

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
            Object.fold_oplus([self.chain(i).otimes(other.chain(k - i)) for i in blocks(k)])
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

            tensorDifferentials.append(morphismCls._block_morphism(sourceBlocks, targetBlocks, entries))

        return ChainComplex(tensorChains, tensorDifferentials)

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
        return ChainComplex(dualChains, dualDifferentials)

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
        return ChainComplex(chains, differentials)

    def shift(self, n: int) -> ChainComplex:
        """
        Shifts the chains and the differentials of the chain complex by n>0.

        PARAMETERS
            n (int): number to shift the complex by
        RETURNS
            (ChainComplex): shifted chain comlpex
        """
        morphismCls = self._morphism_class()

        chains = [type(self.chains[0]).zero()] + self.chains
        differenetials = morphismCls.zero(chains[1], chains[0]) + self.differentials

        return ChainComplex(chains, differenetials)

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

    def _homology(self, i: int) -> tuple[VectorSpaceF2, Morphism, Morphism]:
        """
        Computes H_i(C) = Z_i/B_i together with its canonical projection C_i -> H_i(C) and an
        inclusion H_i(C) -> C_i built from a chosen set of coset representatives of B_i in Z_i:
        stack [B_i; Z_i] and take the pivot rows landing in the Z_i block - those are exactly a
        set of Z_i rows independent of B_i. Shares this and the (B_i; H_i; complement)
        change-of-basis inverse across all three results instead of recomputing them separately,
        the way homology()/homology_projection()/homology_inclusion() used to. Only implemented
        for VectorSpaceF2.

        RETURN
            homology (VectorSpaceF2): H_i, as an object
            projection (Morphism): C_i -> H_i(C)
            inclusion (Morphism): H_i(C) -> C_i
        """
        _assert_vectorspacef2(self)
        Z = self.cycles(i).morphism.transpose()
        B = self.boundaries(i).morphism.transpose()
        dimB = B.shape[0]

        pivots = mod2.pivot_rows(vstack((B, Z)).tocsr())
        repRows = [p - dimB for p in pivots if p >= dimB]
        H = Z.tocsr()[repRows, :] if repRows else csr_matrix((0, self.chain(i).dimension), dtype=int)
        dimH = H.shape[0]

        homology = VectorSpaceF2(dimH)
        basis = vstack((B, H)).tocsr()
        complement = mod2.row_complement_basis(basis)
        fullBasisInv = mod2.inverse(vstack((basis, complement)).tocsr())
        projectionMat = fullBasisInv.transpose()[dimB:dimB + dimH, :]

        projection = VectorSpaceMorphismF2(self.chain(i), homology, projectionMat)
        inclusion = VectorSpaceMorphismF2(homology, self.chain(i), H.transpose())
        return homology, projection, inclusion

    def homology(self, i: int) -> Object:
        _assert_vectorspacef2(self)
        Z = self.cycles(i).morphism.transpose()
        B = self.boundaries(i).morphism.transpose()
        dimB = B.shape[0]
        pivots = mod2.pivot_rows(vstack((B, Z)).tocsr())
        return VectorSpaceF2(sum(1 for p in pivots if p >= dimB))

    def homology_projection(self, i: int) -> Morphism:
        return self._homology(i)[1]

    def homology_inclusion(self, i: int) -> Morphism:
        return self._homology(i)[2]
    
    def homology_complex(self) -> ChainComplex:
        chains = [self.homology(i) for i in range(len(self.chains))]
        differentials = [VectorSpaceMorphismF2.zero(chains[i + 1], chains[i]) for i in range(len(chains) - 1)]
        return ChainComplex(chains, differentials)

    def sdr(self) -> "SpecialDeformationRetract":
        """
        Computes the canonical deformation retract of the chain complex onto its homology.
        Only implemented for VectorSpaceF2.

        RETURN
            retract (SpecialDeformationRetract): (projection, inclusion, homotopy) onto the homology
        """
        from ..homotopy.homotopy import SpecialDeformationRetract

        _assert_vectorspacef2(self)

        homologyData = [self._homology(i) for i in range(len(self.chains))]

        homotopy = []
        prevComplement = csr_matrix((0, self.chain(0).dimension), dtype=int)
        for i in range(len(self.differentials)):
            d = self.differentials[i].morphism
            kernel = self.cycles(i + 1).morphism.transpose()
            complement = mod2.row_complement_basis(kernel)
            image = toolbox.mod2_sparse(complement @ d.transpose())
            dimB = image.shape[0]
            homologyRep = homologyData[i][2].morphism.transpose()
            imageComplement = vstack((prevComplement, homologyRep)).tocsr()
            fullBasisInv = mod2.inverse(vstack((image, imageComplement)).tocsr())
            boundaryCoordinates = csr_matrix(fullBasisInv.transpose()[:dimB, :])
            h = toolbox.mod2_sparse(complement.transpose() @ boundaryCoordinates)
            homotopy.append(VectorSpaceMorphismF2(self.chain(i), self.chain(i + 1), h))
            prevComplement = complement

        homologyChains = [data[0] for data in homologyData]
        homologyDifferentials = [
            VectorSpaceMorphismF2.zero(homologyChains[i + 1], homologyChains[i]) for i in range(len(homologyChains) - 1)
        ]
        homologyComplex = ChainComplex(homologyChains, homologyDifferentials)
        projection = ChainMorphism(self, homologyComplex, [data[1] for data in homologyData])
        inclusion = ChainMorphism(homologyComplex, self, [data[2] for data in homologyData])
        return SpecialDeformationRetract(projection, inclusion, homotopy)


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

    @classmethod
    def block(cls, morphisms: list[list[Morphism]]) -> ChainMorphism:
        """
        Builds a chain morphism from a matrix of block morphisms: source = (+)_j source_j,
        target = (+)_i target_i.

        PARAMETERS
            morphisms (list[list[Morphisms]]): blocks of morphisms
                morphism[i][j]: source_j -> target_i
                morphism[i]j] = 0: zero map: source_j -> target_i
        RETURNS
            ChainMorphism: (+)_j source_j -> (+)_i target_i
        """
        numRows = len(morphisms)
        numCols = len(morphisms[0]) if numRows else 0
        if any(len(row) != numCols for row in morphisms):
            raise ValueError("All rows of the block matrix must have the same number of columns.")

        sourceBlocks = [None] * numCols
        targetBlocks = [None] * numRows
        for i, row in enumerate(morphisms):
            for j, entry in enumerate(row):
                if entry == 0:
                    continue
                if sourceBlocks[j] is None:
                    sourceBlocks[j] = entry.source
                elif not sourceBlocks[j].compare(entry.source):
                    raise ValueError(f"Inconsistent source for column {j}: blocks disagree on source_j.")
                if targetBlocks[i] is None:
                    targetBlocks[i] = entry.target
                elif not targetBlocks[i].compare(entry.target):
                    raise ValueError(f"Inconsistent target for row {i}: blocks disagree on target_i.")

        if any(block is None for block in sourceBlocks):
            raise ValueError("Cannot infer source_j for a column that is entirely zero.")
        if any(block is None for block in targetBlocks):
            raise ValueError("Cannot infer target_i for a row that is entirely zero.")

        source = Object.fold_oplus(sourceBlocks)
        target = Object.fold_oplus(targetBlocks)
        morphismCls = next(entry for row in morphisms for entry in row if entry != 0)._morphism_class()

        length = max(len(source.chains), len(target.chains))
        degreeMorphisms = []
        for d in range(length):
            sourceChainBlocks = [block.chain(d) for block in sourceBlocks]
            targetChainBlocks = [block.chain(d) for block in targetBlocks]
            entries = {
                (i, j): morphisms[i][j].morphism(d)
                for i in range(numRows) for j in range(numCols) if morphisms[i][j] != 0
            }
            degreeMorphisms.append(morphismCls._block_morphism(sourceChainBlocks, targetChainBlocks, entries))

        return cls(source, target, degreeMorphisms)

    def morphism(self, i: int) -> Morphism:
        """
        morphism C_i -> D_i, treating any i outside [0, len(morphisms)) as the implicit zero map of
        the correct shape.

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
        morphism over VectorSpaceF2.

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
        return ChainMorphism(self.source, self.target, morphisms)

    def minus(self, other: ChainMorphism) -> ChainMorphism:
        if not self.source.compare(other.source) or not self.target.compare(other.target):
            raise ValueError("Source and target must match for subtraction.")
        length = max(len(self.source.chains), len(self.target.chains))
        morphisms = [self.morphism(i).minus(other.morphism(i)) for i in range(length)]
        return ChainMorphism(self.source, self.target, morphisms)

    def times(self, other: ChainMorphism) -> ChainMorphism:
        """
        Composition self . other : other.source -> self.target.
        """
        if not self.source.compare(other.target):
            raise ValueError("Source of self must match target of other for composition.")
        length = max(len(other.source.chains), len(self.source.chains), len(self.target.chains))
        morphisms = [self.morphism(i).times(other.morphism(i)) for i in range(length)]
        return ChainMorphism(other.source, self.target, morphisms)

    def oplus(self, other: ChainMorphism) -> ChainMorphism:
        newSource = self.source.oplus(other.source)
        newTarget = self.target.oplus(other.target)
        length = max(len(self.source.chains), len(other.source.chains), len(self.target.chains), len(other.target.chains))
        morphisms = [self.morphism(i).oplus(other.morphism(i)) for i in range(length)]
        return ChainMorphism(newSource, newTarget, morphisms)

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
            morphisms.append(morphismCls._block_morphism(sourceBlocks, targetBlocks, entries))

        return ChainMorphism(source, target, morphisms)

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
        Restricts the chain morphism to the degrees low <= i < high.

        PARAMETERS
            low (int): lowest degree to keep (inclusive)
            high (int): highest degree to keep (exclusive)
        RETURN
            morphism (ChainMorphism): restriction of self to degrees [low, high)
        """
        source = self.source.subcomplex(low, high)
        target = self.target.subcomplex(low, high)
        morphisms = [self.morphism(i) for i in range(low, high)]
        return ChainMorphism(source, target, morphisms)

    def dual(self) -> ChainMorphism:
        """
        Computes the dual of object. 
        """
        if len(self.source.chains) != len(self.target.chains):
            raise ValueError("dual() requires source and target to have the same number of degrees.")
        length = len(self.source.chains)
        dualMorphisms = list(reversed([self.morphism(i).dual() for i in range(length)]))
        return ChainMorphism(self.target.dual(), self.source.dual(), dualMorphisms)

    def kernel(self) -> ChainMorphism:
        """
        Kernel of the chain morphism. Always well-defined, unlike kernel_coimage_split()'s
        retraction/section: the induced differential only uses each degree's retraction as a raw
        linear map, never requiring it to itself commute with the differentials.

        RETURN
            inclusion (ChainMorphism): ker(f) -> source
        """
        _assert_vectorspacef2(self)
        length = len(self.source.chains)
        splits = [self.morphism(i).kernel_coimage_split() for i in range(length)]
        inclusions = [split[0] for split in splits]
        retractions = [split[1] for split in splits]

        chains = [inclusion.source for inclusion in inclusions]
        differentials = [
            retractions[i].times(self.source.differential(i)).times(inclusions[i + 1])
            for i in range(length - 1)
        ]
        kernelComplex = ChainComplex(chains, differentials)
        return ChainMorphism(kernelComplex, self.source, inclusions)

    def coimage(self) -> ChainMorphism:
        """
        Coimage of the chain morphism, coim(f) = source/ker(f). Always well-defined, mirroring
        kernel() - see its docstring: the induced differential only uses each degree's section as
        a raw linear map, never requiring it to itself commute with the differentials.

        RETURN
            projection (ChainMorphism): source -> coim(f)
        """
        _assert_vectorspacef2(self)
        length = len(self.source.chains)
        splits = [self.morphism(i).kernel_coimage_split() for i in range(length)]
        projections = [split[2] for split in splits]
        sections = [split[3] for split in splits]

        chains = [projection.target for projection in projections]
        differentials = [
            projections[i].times(self.source.differential(i)).times(sections[i + 1])
            for i in range(length - 1)
        ]
        coimageComplex = ChainComplex(chains, differentials)
        return ChainMorphism(self.source, coimageComplex, projections)

    def image(self) -> ChainMorphism:
        """
        Image of the chain morphism. Always well-defined, mirroring kernel() - see its docstring.

        RETURN
            inclusion (ChainMorphism): im(f) -> target
        """
        _assert_vectorspacef2(self)
        length = len(self.target.chains)
        splits = [self.morphism(i).image_cokernel_split() for i in range(length)]
        inclusions = [split[0] for split in splits]
        retractions = [split[1] for split in splits]

        chains = [inclusion.source for inclusion in inclusions]
        differentials = [
            retractions[i].times(self.target.differential(i)).times(inclusions[i + 1])
            for i in range(length - 1)
        ]
        imageComplex = ChainComplex(chains, differentials)
        return ChainMorphism(imageComplex, self.target, inclusions)

    def cokernel(self) -> ChainMorphism:
        """
        Cokernel of the chain morphism, coker(f) = target/im(f). Always well-defined, mirroring
        image() - see its docstring.

        RETURN
            projection (ChainMorphism): target -> coker(f)
        """
        _assert_vectorspacef2(self)
        length = len(self.target.chains)
        splits = [self.morphism(i).image_cokernel_split() for i in range(length)]
        projections = [split[2] for split in splits]
        sections = [split[3] for split in splits]

        chains = [projection.target for projection in projections]
        differentials = [
            projections[i].times(self.target.differential(i)).times(sections[i + 1])
            for i in range(length - 1)
        ]
        cokernelComplex = ChainComplex(chains, differentials)
        return ChainMorphism(self.target, cokernelComplex, projections)

    def kernel_coimage_split(self) -> tuple[ChainMorphism, ChainMorphism, ChainMorphism, ChainMorphism]:
        """
        Mirrors VectorSpaceMorphismF2.kernel_coimage_split() at the chain level. inclusion/
        projection are always genuine chain maps (built like kernel()). retraction/section are
        used as-is if they already commute, else corrected via split_short_exact_sequence() -
        which succeeds only if 0 -> ker(f) -> A -> coim(f) -> 0 splits as chain complexes (!!).

        Only implemented for VectorSpaceF2.

        RETURN
            inclusion (ChainMorphism): ker(f) -> A
            retraction (ChainMorphism): A -> ker(f)
            projection (ChainMorphism): A -> coim(f), the canonical quotient
            section (ChainMorphism): coim(f) -> A
        RAISES
            ValueError: if the short exact sequence does not split as chain complexes
        """
        _assert_vectorspacef2(self)
        length = len(self.source.chains)
        splits = [self.morphism(i).kernel_coimage_split() for i in range(length)]
        inclusions = [split[0] for split in splits]
        retractions0 = [split[1] for split in splits]
        projections = [split[2] for split in splits]
        sections0 = [split[3] for split in splits]

        kernelChains = [morphism.source for morphism in inclusions]
        coimageChains = [morphism.target for morphism in projections]
        kernelDifferentials = [
            retractions0[i].times(self.source.differential(i)).times(inclusions[i + 1])
            for i in range(length - 1)
        ]
        coimageDifferentials = [
            projections[i].times(self.source.differential(i)).times(sections0[i + 1])
            for i in range(length - 1)
        ]
        kernelComplex = ChainComplex(kernelChains, kernelDifferentials)
        coimageComplex = ChainComplex(coimageChains, coimageDifferentials)

        inclusion = ChainMorphism(kernelComplex, self.source, inclusions)
        projection = ChainMorphism(self.source, coimageComplex, projections)

        try:
            retraction = ChainMorphism(self.source, kernelComplex, retractions0)
            section = ChainMorphism(coimageComplex, self.source, sections0)
        except ValueError:
            retraction, section = split_short_exact_sequence(inclusion, retractions0, projection, sections0)
        return inclusion, retraction, projection, section

    def image_cokernel_split(self) -> tuple[ChainMorphism, ChainMorphism, ChainMorphism, ChainMorphism]:
        """
        Mirrors kernel_coimage_split() on the target side (B = self.target, not self.source) -
        splits only if 0 -> im(f) -> B -> coker(f) -> 0 splits as chain complexes (!!).

        Only implemented for VectorSpaceF2.

        RETURN
            inclusion (ChainMorphism): im(f) -> B
            retraction (ChainMorphism): B -> im(f)
            projection (ChainMorphism): B -> coker(f), the canonical quotient
            section (ChainMorphism): coker(f) -> B
        RAISES
            ValueError: if the short exact sequence does not split as chain complexes
        """
        _assert_vectorspacef2(self)
        length = len(self.target.chains)
        splits = [self.morphism(i).image_cokernel_split() for i in range(length)]
        inclusions = [split[0] for split in splits]
        retractions0 = [split[1] for split in splits]
        projections = [split[2] for split in splits]
        sections0 = [split[3] for split in splits]

        imageChains = [morphism.source for morphism in inclusions]
        cokernelChains = [morphism.target for morphism in projections]
        imageDifferentials = [
            retractions0[i].times(self.target.differential(i)).times(inclusions[i + 1])
            for i in range(length - 1)
        ]
        cokernelDifferentials = [
            projections[i].times(self.target.differential(i)).times(sections0[i + 1])
            for i in range(length - 1)
        ]
        imageComplex = ChainComplex(imageChains, imageDifferentials)
        cokernelComplex = ChainComplex(cokernelChains, cokernelDifferentials)

        inclusion = ChainMorphism(imageComplex, self.target, inclusions)
        projection = ChainMorphism(self.target, cokernelComplex, projections)

        try:
            retraction = ChainMorphism(self.target, imageComplex, retractions0)
            section = ChainMorphism(cokernelComplex, self.target, sections0)
        except ValueError:
            retraction, section = split_short_exact_sequence(inclusion, retractions0, projection, sections0)
        
        return inclusion, retraction, projection, section

    def cone(self) -> ChainComplex:
        """
        Mapping cone of the chain complex morphism f: C -> D:
            objects: MC(f)_i = D_i (+) C_{i-1}
            differentials d_{MC(f),i} = [[d_{D,i}, f_i], [0, d_{C,i-1}]]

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
            differentials.append(morphismCls._block_morphism(sourceBlocks, targetBlocks, entries))

        return ChainComplex(chains, differentials)

    def cone_homotopy(self) -> "HomotopyEquivalence":
        """
        Computes the canonical homotopy equivalence cone(f) ~ ker(f)[-1] (+) coker(f).

        RETURN  
            homEquiv (HomotopyEquivalence): homotopy equivalence cone(f) ~ ker(f)[-1] (+) coker(f)
        """
        from ..homotopy.homotopy import HomotopyEquivalence
        from ..homotopy.grid import Grid

        C = self.source
        D = self.target

        grid = {
            (2, 3): [D.chain(2), 0, D.differential(1), 0, 0], 
            (2, 2): [D.chain(1), 0, D.differential(0), 0, 0], 
            (2, 1): [D.chain(0), 0, 0, 0, 0], 
            (3, 2): [C.chain(1), self.morphism(1), C.differential(0), 0, 0], 
            (3, 1): [C.chain(0), self.morphism(0), 0, 0, 0]
        }

        X = Grid(grid)
        sdr = X.apply_hpl()

        return sdr.perturbedHomotopySection, X
    
    def cone_split_sequence(self):
        """
        Checks whether the short exact sequence
            0 -> ker(f)[-1] -> Y -> coker(f) -> 0
        splits as chain complexes, where Y is cone_homotopy()'s reduced middle complex rather
        than the raw cone(f).

        RETURNS
            inclusion (ChainMorphism): inclusion ker(f)[-1] -> Y
            retraction (ChainMorphism): Y -> ker(f)[-1]
            projection (ChainMorphism): Y -> coker(f)
            section (ChainMorphism): coker(f) -> Y
        RAISES
            ValueError: if the short exact sequence does not split as chain complexes
        """
        morphismCls = self._morphism_class()

        kernelUnshifted = self.kernel().source
        _, _, proCoker, _ = self.image_cokernel_split()
        cokernel = proCoker.target

        homEquiv, _ = self.cone_homotopy()
        Y = homEquiv.section.target

        length = max(len(kernelUnshifted.chains), len(cokernel.chains), len(Y.chains))

        kernelChains = [kernelUnshifted.chain(i - 1) for i in range(length + 1)]
        kernelDifferentials = [kernelUnshifted.differential(i - 1) for i in range(length)]
        kernel = ChainComplex(kernelChains, kernelDifferentials)

        incY = [morphismCls.block([[morphismCls.zero(kernel.chain(i), cokernel.chain(i))], [morphismCls.identity(kernel.chain(i))]]) for i in range(length+1)]
        proY = [morphismCls.block([[morphismCls.zero(cokernel.chain(i), kernel.chain(i)), morphismCls.identity(kernel.chain(i))]]) for i in range(length+1)]

        incCoker = [morphismCls.block([[morphismCls.identity(cokernel.chain(i))], [morphismCls.zero(cokernel.chain(i), kernel.chain(i))]]) for i in range(length+1)]
        proCokerBlock = [morphismCls.block([[morphismCls.identity(cokernel.chain(i)), morphismCls.zero(kernel.chain(i), cokernel.chain(i))]]) for i in range(length+1)]

        inclusion = ChainMorphism(kernel, Y, incY)
        projection = ChainMorphism(Y, cokernel, proCokerBlock)

        retraction, section = split_short_exact_sequence(inclusion, proY, projection, incCoker)

        return inclusion, retraction, projection, section




        