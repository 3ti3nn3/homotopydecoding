import numpy as np
from scipy.sparse import csr_matrix, coo_matrix, hstack
from ..category.chaincomplex import ChainComplex
from .decoder import Decoder
from ..homotopy.homotopy import HomotopySectionRetraction


class Homotopy(Decoder):
    """
    Decoder of A via a decoder of B and a homotopy section A -f-> B -g-> A, using the homotopy condition in degree one:
    correction = g(D(f(syndrome))) - h(syndrome).
    """
    def __init__(self, homotopySection, qLevel, decoder):
        """
        Stores the decoder and precomputes f0, g1 and h0, which do not depend on the syndromes.

        PARAMETERS
            homotopySection (HomotopySectionRetraction | SpecialDeformationRetract): the homotopy section A -> B -> A
            qLevel (int): level of the qubits, the syndromes live at qLevel - 1
            decoder (Decoder): decoder of B
        """
        self.decoder = decoder
        self.qLevel = qLevel
        self.homotopySection = homotopySection
        # f0/g1/h0 don't depend on the syndromes -- fixed for the decoder's lifetime, so precomputed
        # once here instead of on every decode() call.
        self._f0 = csr_matrix(homotopySection.section.morphism(qLevel - 1).morphism)
        self._g1 = csr_matrix(homotopySection.retraction.morphism(qLevel).morphism)
        self._h0 = csr_matrix(homotopySection._homotopy_map(qLevel - 1).morphism)

    # decoding
    def decode(self, syndromes):
        """
        Decodes a batch of syndromes of A by decoding their images in B and mapping the corrections back.

        PARAMETERS
            syndromes (csr_matrix): shape (batch size, size of a syndrome)
        RETURN
            corrections (csr_matrix): corrections, shape (batch size, number of qubits)
        """
        syndromes = csr_matrix(syndromes)

        decInputMod2 = (self._f0 @ syndromes.T).T
        decInputMod2.data %= 2
        corrections = csr_matrix(self.decoder.decode(decInputMod2))

        decOutputMod2 = corrections @ self._g1.T - syndromes @ self._h0.T
        decOutputMod2.data %= 2

        return decOutputMod2


class DirectSum(Decoder):
    """
    Decoder for a homotopy section A -f-> B -g-> A into a direct sum B = (+)_r B_r, decoding every summand B_r with its
    own decoder, with f = (+)_r f_r and g = sum_r g_r.
    """
    def __init__(self, homotopySection, qLevel, decoders, projections):
        """
        Stores the decoders and precomputes the projections f_r, g1 and h0, which do not depend on the syndromes.

        PARAMETERS
            homotopySection (HomotopySectionRetraction): A -f-> B -g-> A
            qLevel (int): level of the qubits
            decoders (list[Decoder]): decoders[r] decodes the summand B_r
            projections (list[ChainMorphism]): projections[r] = f_r: A -> B_r
        """
        self.decoders = decoders
        self.qLevel = qLevel
        self.homotopySection = homotopySection
        self.projections = projections
        # None of these depend on the syndromes -- fixed for the decoder's lifetime, so precomputed
        # once here instead of on every decode() call. self._project dispatches polymorphically, so
        # subclasses overriding it (e.g. TensorF2) still get their own extraction cached correctly.
        self._f0s = [self._project(projection) for projection in projections]
        self._g1 = csr_matrix(homotopySection.retraction.morphism(qLevel).morphism)
        self._h0 = csr_matrix(homotopySection._homotopy_map(qLevel - 1).morphism)

    def _project(self, projection):
        """
        The sparse matrix of a projection in degree qLevel - 1, overridden by subclasses whose projections are single
        morphisms instead of chain morphisms.

        PARAMETERS
            projection (ChainMorphism): f_r
        RETURN
            f0 (csr_matrix): f_r in degree qLevel - 1
        """
        return csr_matrix(projection.morphism(self.qLevel - 1).morphism)

    # decoding
    def decode(self, syndromes):
        """
        Decodes a batch of syndromes summand by summand and maps the stacked corrections back.

        PARAMETERS
            syndromes (csr_matrix): shape (batch size, size of a syndrome)
        RETURN
            corrections (csr_matrix): corrections, shape (batch size, number of qubits)
        """
        syndromes = csr_matrix(syndromes)

        corrections = []
        for decoder, f0 in zip(self.decoders, self._f0s):
            decInputMod2 = (f0 @ syndromes.T).T
            decInputMod2.data %= 2
            corrections.append(csr_matrix(decoder.decode(decInputMod2)))

        corrections = hstack(corrections).tocsr()

        decOutputMod2 = (self._g1 @ corrections.T - self._h0 @ syndromes.T).T
        decOutputMod2.data %= 2

        return decOutputMod2


class DirectSumOtimes(Decoder):
    """
    DirectSum for a homotopy section ((+)_j homEquiv_j) (x) otherHom, e.g. several colours tensored with a repetition
    chain. The tensor product orders its blocks by the degree of otherChain first and the colour second, while stacking
    the per-colour corrections orders them by colour first, so the corrections are permuted before mapping them back.
    """
    def __init__(self, homotopySection, qLevel, decoders, projections, targets, otherChain):
        """
        Stores the decoders, builds the permutation of the corrections and precomputes f_r, g1 and h0.

        PARAMETERS
            homotopySection (HomotopySectionRetraction): built as (combined colour homotopy).otimes(otherHom)
            qLevel (int): level of the qubits
            decoders (list[Decoder]): decoders[j] decodes colour j
            projections (list[ChainMorphism]): projections[j] onto colour j
            targets (list[ChainComplex]): target complex per colour (e.g. [tcBlue, tcGreen]) before tensoring, in the
                order of decoders
            otherChain (ChainComplex): the other tensor factor (e.g. a repetition chain)
        """
        self.decoders = decoders
        self.qLevel = qLevel
        self.homotopySection = homotopySection
        self.projections = projections
        self.permutation = self._correction_permutation(targets, otherChain, qLevel)
        # None of these depend on the syndromes -- fixed for the decoder's lifetime, so precomputed
        # once here instead of on every decode() call.
        self._f0s = [csr_matrix(projection.morphism(qLevel - 1).morphism) for projection in projections]
        self._g1 = csr_matrix(homotopySection.retraction.morphism(qLevel).morphism)
        self._h0 = csr_matrix(homotopySection._homotopy_map(qLevel - 1).morphism)

    # permutation from colour-first to degree-first order of the corrections
    @staticmethod
    def _otimes_blocks(selfDegree, otherDegree, k):
        """
        The degrees i of the first tensor factor contributing to total degree k, as in ChainComplex.otimes.

        PARAMETERS
            selfDegree (int): number of chains of the first factor
            otherDegree (int): number of chains of the second factor
            k (int): total degree
        RETURN
            degrees (list[int]): the degrees i in ascending order
        """
        lo, hi = max(0, k - otherDegree + 1), min(selfDegree - 1, k)
        return list(range(lo, hi + 1)) if lo <= hi else []

    @classmethod
    def _correction_permutation(cls, targets, otherChain, degree):
        """
        Permutation matrix P reordering the colour-first stacked corrections into the degree-first order that
        homotopySection.retraction expects.

        PARAMETERS
            targets (list[ChainComplex]): target complex per colour, all with the same number of chains
            otherChain (ChainComplex): the other tensor factor
            degree (int): total degree of the corrections
        RETURN
            permutation (csr_matrix): P
        """
        selfDegree = len(targets[0].chains)
        otherDegree = len(otherChain.chains)
        iBlocks = cls._otimes_blocks(selfDegree, otherDegree, degree)

        def size(i, j):
            """
            Dimension of the block of degree i of colour j.
            """
            return targets[j].chain(i).dimension * otherChain.chain(degree - i).dimension

        colorFirst = []
        offset = 0
        for j in range(len(targets)):
            for i in iBlocks:
                colorFirst.append((i, j, offset))
                offset += size(i, j)
        n = offset

        degreeFirst = []
        offset = 0
        for i in iBlocks:
            for j in range(len(targets)):
                degreeFirst.append((i, j, offset))
                offset += size(i, j)

        colorFirstStart = {(i, j): start for i, j, start in colorFirst}
        rows, cols = [], []
        for i, j, dStart in degreeFirst:
            cStart = colorFirstStart[(i, j)]
            s = size(i, j)
            rows.extend(range(dStart, dStart + s))
            cols.extend(range(cStart, cStart + s))
        return coo_matrix((np.ones(n), (rows, cols)), shape=(n, n)).tocsr()

    # decoding
    def decode(self, syndromes):
        """
        Decodes a batch of syndromes as DirectSum.decode, but permutes the stacked corrections before mapping them back.

        PARAMETERS
            syndromes (csr_matrix): shape (batch size, size of a syndrome)
        RETURN
            corrections (csr_matrix): corrections, shape (batch size, number of qubits)
        """
        syndromes = csr_matrix(syndromes)

        corrections = []
        for decoder, f0 in zip(self.decoders, self._f0s):
            decInputMod2 = (f0 @ syndromes.T).T
            decInputMod2.data %= 2
            corrections.append(csr_matrix(decoder.decode(decInputMod2)))

        corrections = hstack(corrections).tocsr()
        corrections = (self.permutation @ corrections.T).T
        corrections.data %= 2

        decOutputMod2 = (self._g1 @ corrections.T - self._h0 @ syndromes.T).T
        decOutputMod2.data %= 2

        return decOutputMod2


class TensorF2(Decoder):
    """
    Decoder of F2^m (x) Q or Q (x) F2^m. Since F2^m has zero differential, this splits into m independent copies of Q,
    each decoded by the decoder of Q.
    """
    def __init__(self, m, Q, qLevel, decoder, factor):
        """
        Builds the projections onto the m syndrome blocks and the inclusions of the m correction blocks.

        PARAMETERS
            m (int): dimension of F2^m
            Q (ChainComplex): chain complex of the code
            qLevel (int): level of the qubits
            decoder (Decoder): decoder of Q
            factor (int): 1 if F2^m is the first tensor factor, 2 if it is the second
        """
        self.qLevel = qLevel
        self.decoder = decoder

        # dimQ0 (degree qLevel-1) is Q's syndrome space, dimQ1 (degree qLevel) its correction
        # space -- same convention as Homotopy/DirectSum: syndromes = degree qLevel-1, corrections
        # = degree qLevel (see e.g. HammingCode, whose chain(0) is the 3 checks and chain(1) the 7 bits).
        dimQ0 = Q.chain(qLevel-1).dimension
        dimQ1 = Q.chain(qLevel).dimension
        self._outDim = m * dimQ1  # m == 0 (e.g. a trivial homology group) leaves the decode loop empty

        if int(factor) == 1:
            self.projections = [csr_matrix(np.kron(np.eye(m)[i], np.eye(dimQ0))) for i in range(m)]
            self.inclusions = [csr_matrix(np.kron(np.eye(m)[i], np.eye(dimQ1)).T) for i in range(m)]
        elif int(factor) == 2:
            self.projections = [csr_matrix(np.kron(np.eye(dimQ0), np.eye(m)[i])) for i in range(m)]
            self.inclusions = [csr_matrix(np.kron(np.eye(dimQ1), np.eye(m)[i]).T) for i in range(m)]
        else:
            raise ValueError(f'factor expected to be either integer 1 or 2, got {factor}.')

    # decoding
    def decode(self, syndromes):
        """
        Decodes a batch of syndromes block by block and sums the included corrections.

        PARAMETERS
            syndromes (csr_matrix): shape (batch size, size of a syndrome)
        RETURN
            corrections (csr_matrix): corrections, shape (batch size, number of qubits)
        """
        syndromes = csr_matrix(syndromes)

        correction = None
        for p, incl in zip(self.projections, self.inclusions):
            decInputMod2 = (p @ syndromes.T).T
            decInputMod2.data %= 2
            blockCorrection = csr_matrix(self.decoder.decode(decInputMod2))
            contribution = blockCorrection @ incl.T
            correction = contribution if correction is None else correction + contribution

        if correction is None:
            correction = csr_matrix((syndromes.shape[0], self._outDim), dtype=np.uint8)
        correction.data %= 2
        return correction


class FullRank(Decoder):
    """
    Decoder of the tensor product Q (x) C of a quantum code with a classical code C whose parity check matrix has full
    rank, via the homotopy section to H(Q) (x) C.
    """
    def __init__(self, homotopySection: HomotopySectionRetraction, C: ChainComplex, Q: ChainComplex, qLevel: int, decoder: Decoder):
        """
        Precomputes f0, g1 and h0, the inclusion H(Q)_{qLevel-1} (x) C_qLevel -> B_qLevel and the TensorF2 decoder.

        PARAMETERS
            homotopySection (HomotopySectionRetraction): homotopy section A -> B -> A with A = Q (x) C
            C (ChainComplex): classical code
            Q (ChainComplex): quantum code
            qLevel (int): level of the qubits
            decoder (Decoder): decoder of the classical code C
        """
        self.homotopySection = homotopySection
        self.C = C
        self.Q = Q
        self.qLevel = qLevel
        # f0/g1/h0 don't depend on the syndromes -- fixed for the decoder's lifetime, so precomputed
        # once here instead of on every decode() call.
        self._f0 = csr_matrix(homotopySection.section.morphism(qLevel - 1).morphism)
        self._g1 = csr_matrix(homotopySection.retraction.morphism(qLevel).morphism)
        self._h0 = csr_matrix(homotopySection._homotopy_map(qLevel - 1).morphism)

        HQ = Q.homology_complex()
        # B_qLevel = H(Q)_{qLevel-1}(x)C_qLevel (+) H(Q)_qLevel(x)C_{qLevel-1}, in that order --
        # ChainComplex.otimes((+)_k)_i builds a total-degree-k chain by ascending i (see otimes'
        # blocks()), so the i=qLevel-1 block comes first. self.decoder (TensorF2) only produces
        # the first (H(Q)_{qLevel-1}(x)C_qLevel) block, so its output is included via a vstacked
        # [identity; zero] embedding, not the horizontal np.block the buggy version used (which
        # requires the two blocks to have the SAME row count, not the same column count).
        n0 = HQ.chain(qLevel-1).otimes(C.chain(qLevel)).dimension
        n1 = HQ.chain(qLevel).otimes(C.chain(qLevel-1)).dimension
        self.inclusion = csr_matrix(np.block([
            [np.eye(n0, dtype=np.uint8)],
            [np.zeros((n1, n0), dtype=np.uint8)]
        ]))

        self.decoder = TensorF2(HQ.chain(qLevel-1).dimension, C, qLevel, decoder, 1)

    # decoding
    def decode(self, syndromes):
        """
        Decodes a batch of syndromes in H(Q) (x) C and maps the included corrections back.

        PARAMETERS
            syndromes (csr_matrix): shape (batch size, size of a syndrome)
        RETURN
            corrections (csr_matrix): corrections, shape (batch size, number of qubits)
        """
        syndromes = csr_matrix(syndromes)

        decInputMod2 = (self._f0 @ syndromes.T).T
        decInputMod2.data %= 2
        corrections = csr_matrix(self.decoder.decode(decInputMod2))

        decOutputMod2 = corrections @ self.inclusion.T @ self._g1.T - syndromes @ self._h0.T
        decOutputMod2.data %= 2

        return decOutputMod2
