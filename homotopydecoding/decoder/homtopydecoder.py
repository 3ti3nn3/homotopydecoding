import numpy as np
from scipy.sparse import csr_matrix, coo_matrix, vstack, hstack
from .. import toolbox
from ..category.chaincomplex import ChainComplex
from .decoder import Decoder
from ..homotopy.homotopy import *
from ..category.vectorspacef2 import VectorSpaceF2, VectorSpaceMorphismF2


class Homotopy(Decoder):
	"""
	Class to define a decoder based on homotopy condition in degree one. 

	PARAMETERS
		homotopySection (HomotopySectionRetraction/ SpecialDeformationRetract):
		qLevel (int): qLevel of qubit/error encoding, syndromes are assumend to correpsond to qLevel-1
		decoder (Decoder): decoder
	"""
	def __init__(self, homotopySection, qLevel, decoder):
		self.decoder = decoder
		self.qLevel = qLevel
		self.homotopySection = homotopySection
		# f0/g1/h0 don't depend on the syndromes -- fixed for the decoder's lifetime, so precomputed
		# once here instead of on every decode() call.
		self._f0 = csr_matrix(homotopySection.section.morphism(qLevel - 1).morphism)
		self._g1 = csr_matrix(homotopySection.retraction.morphism(qLevel).morphism)
		self._h0 = csr_matrix(homotopySection._homotopy_map(qLevel - 1).morphism)

	def decode(self, syndromes):
		"""
		A decodding function that returns a correction based on a syndrome.

		PARAMETERS
			syndromes (csr_matrix): shape (batch size, number of qubits)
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
	Class to define a decoder for the direct sum of quantum codes. A -f-> B -g-> A with B^i = (+)_r B^i_r
	and f = (+)_r f_r and g = sum_r g_r. 

	PARAMETERS
		homtopySection (HomotopySection): (A, B, projection, inclusion, homotopy), A -projection=f-> B -inclusion=g-> A 
		qLevel (int): level of qubit encoding
		decoders list[Decoder]: decoder[r] = D^{B_r}: B^{qLevel-1}_r -> B^{qLevel}_r
		projections (Morphism): of chain complexes [g1, ..., gn] with (+)_r g^i_r = projection[i]
	"""
	def __init__(self, homotopySection, qLevel, decoders, projections):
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
		Extracts the degree-(qLevel-1) sparse matrix of a projection. Projections are ChainMorphisms
		by default (.morphism is a method taking a degree); overridden by subclasses whose
		projections are already single-degree morphisms (.morphism is a property).
		"""
		return csr_matrix(projection.morphism(self.qLevel - 1).morphism)

	def decode(self, syndromes):
		"""
		A decodding function that returns a correction based on a syndrome.

		PARAMETERS
			syndromes (csr_matrix): shape (batch size, number of qubits)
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
	Variant of DirectSum for a homotopySection built as (homEquivA.otimes(homEquivOther)),
	where homEquivA is itself already a combination of several colors (e.g. blue/green) via a plain
	oplus.

	ChainComplex.otimes((+)_j targets[j], otherChain) builds its degree-`qLevel` chain by grouping
	blocks by the *otherChain* degree `i` first, and only within each `i` by color `j` - i.e.
	TC (x) R (+) TC (x) R (+) ... in "which R-degree" order. A plain concatenation of the per-color
	tensor products targets[j].otimes(otherChain), e.g. via scipy.sparse.hstack (as DirectSum
	does), instead groups by color `j` first and `i` within each color - i.e.
	(TC (+) TC (+) ...) (x) R in "which color" order. These are the same set of blocks in different
	order, not the same map, so homotopySection.retraction (built in the first grouping) cannot be
	fed corrections stacked in the second grouping without reordering them first.

	PARAMETERS
		homtopySection (HomotopySection): built via (combined color homotopy).otimes(otherHom)
		qLevel (int):
		decoders (list[Decoder]):
		projections (list[Morphism]):
		targets (list[ChainComplex]): the per-color target complexes (e.g. [tcBlue, tcGreen])
			before tensoring, in the same order as decoders/projections
		otherChain (ChainComplex): the tensor factor combined in via otimes (e.g. a repetition chain)
	"""
	def __init__(self, homotopySection, qLevel, decoders, projections, targets, otherChain):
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

	@staticmethod
	def _otimes_blocks(selfDegree, otherDegree, k):
		"""
		Same block-index rule as ChainComplex.otimes/_block_morphism: which degrees `i` of the first
		tensor factor contribute to total degree k, given the second factor has `otherDegree` chains.
		"""
		lo, hi = max(0, k - otherDegree + 1), min(selfDegree - 1, k)
		return list(range(lo, hi + 1)) if lo <= hi else []

	@classmethod
	def _correction_permutation(cls, targets, otherChain, degree):
		"""
		Permutation matrix P such that P @ hstack([...]) reorders the color-first concatenation of
		the per-color corrections into the otherChain-degree-first ordering that
		homotopySection.retraction expects (see class docstring).

		PARAMETERS
			targets (list[ChainComplex]): the per-summand target complexes, all sharing the same
				number of chain degrees
			otherChain (ChainComplex): the tensor factor combined in via otimes
			degree (int): total degree at which to build the permutation
		RETURNS
			permutation (scipy.sparse.csr_matrix)
		"""
		selfDegree = len(targets[0].chains)
		otherDegree = len(otherChain.chains)
		iBlocks = cls._otimes_blocks(selfDegree, otherDegree, degree)

		def size(i, j):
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

	def decode(self, syndromes):
		"""
		Same as DirectSum.decode, but reorders the stacked per-color corrections into the
		otherChain-degree-first ordering that homotopySection.retraction expects before lifting them
		back through g1.

		PARAMETERS
			syndromes (csr_matrix): shape (batch size, number of qubits)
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
    Class to define a decoder for the direct sum of quantum codes:
		1) F2^m (x) Q -> (+)_k Q
		2) Q (x) F2^m -> (+)_k Q

	Since F2^m has trivial differential, syndromes/corrections of F2^m (x) Q (or Q (x) F2^m) split
	into m independent copies of Q's own syndrome/correction spaces, one per standard basis vector
	of F2^m; each copy is decoded independently by `decoder` and the results are recombined.

    PARAMETERS
		qLevel (int): level of qubit encoding
        decoder (Decoder): decoder on Q
		projections (list[csr_matrix]): projections[i] extracts the i-th Q-syndrome block, shape
			(dim Q_{qLevel-1}, m * dim Q_{qLevel-1})
		inclusions (list[csr_matrix]): inclusions[i] embeds the i-th Q-correction block back into
			the full space, shape (m * dim Q_qLevel, dim Q_qLevel)
    """
	def __init__(self, m, Q, qLevel, decoder, factor):
		"""
        PARAMETERS
			m (int): dimension
			Q (ChainComplex): error correctino code
			factor (int): integer indicating 1 for first factor or 2 for secdong factor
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

	def decode(self, syndromes):
		"""
		A decodding function that returns a correction based on a syndrome.

		PARAMETERS
			syndromes (csr_matrix): shape (batch size, number of qubits)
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
	Class to define a decoder for tensor product of quantum and classical code. The classical code has parity-check matrix of full rank.
	
	PARAMETERS
		homotopySection (HomotopySectionRetraction): homotopy section A -> B -> A with A = Q (x) C
		C (ChainComplex): classical code
		Q (ChainComplex): quantum Code
		qLevel (int): level of qubit encoding
		self.inclusion: inclusion: H0(Q)(x)C_1 ->  H1(Q)(x)C_0 (+) H0(Q)(x)C_1 
		decoder: decoder H0(Q) (x) C_0 -> H0(Q) (x) C_1
 	RETURNS 
	"""
	def __init__(self, homotopySection: HomotopySectionRetraction, C: ChainComplex, Q: ChainComplex, qLevel: int, decoder: Decoder):
		"""
		PARAMETERS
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

	def decode(self, syndromes):
		"""
		A decodding function that returns a correction based on a syndrome.

		PARAMETERS
			syndromes (csr_matrix): shape (batch size, number of qubits)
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


