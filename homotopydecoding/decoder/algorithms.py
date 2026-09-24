import numpy as np
import pymatching
import stim
import tesseract_decoder.tesseract as tesseract
import relay_bp
# from frontier import FrontierModel, decode_frontier
# from frontier.progressive import (
# 	FactorTransition,
# 	OutcomeTransition,
# 	build_frontier_layout,
# 	columns_from_factor_transitions,
# 	optimize_column_order,
# )
from ldpc import BpOsdDecoder
from ldpc.bp_decoder import BpDecoder
from scipy.sparse import csr_matrix, coo_matrix, vstack, hstack
from .. import toolbox
from ldpc.mod2 import inverse
from .decoder import Decoder


def _bitmask(indices):
	"""
	Packs an iterable of bit indices into a single int, bit i set iff i is in indices.
	"""
	mask = 0
	for i in indices:
		mask |= 1 << int(i)
	return mask


class MatrixInversion():
	"""
	A base decoder for Frontier decoding.

	PARAMETERS
		decoder (csr_matrix): right inverse of pcm
	"""
	def __init__(self, pcm):
		"""
		PARAMETERS
			pcm (np.ndarra/csr_matrix): parity check matrix to be inverted such pcm & R = id
		"""
		pcm = toolbox.mod2_sparse(csr_matrix(pcm))
		# ldpc.mod2.inverse only solves the full-column-rank (tall) case, giving a left inverse of
		# its argument. pcm is typically wide (full row rank), so invert pcm.T instead and
		# transpose back to get an actual right inverse of pcm.
		self.decoder = csr_matrix(inverse(pcm.T)).T
		product = toolbox.mod2_sparse(pcm @ self.decoder)
		assert np.all(product.toarray() == np.eye(pcm.shape[0])), "Not a valid right inverse."

	def decode(self, syndromes):
		"""
		Decodes a batch of syndromes by applying the precomputed right inverse of pcm.

		PARAMETERS
			syndromes (csr_matrix): a batch of syndromes, shape (size of the batch, size of a single syndrome)
		RETURN
			corrections (csr_matrix): corrections, shape (batch size, number of qubits)
		"""
		return syndromes @ self.decoder.T


class MWPM(Decoder):
	"""
	Class to define minimal weight perfect matching decoding.

	PARAMETERS
		matching (pymatching.Matching): MWPM model to decode from
	"""
	def __init__(self, pcm, probability):
		"""
		PARAMETERS
			pcm (csr_matrix): parity check matrix of the code
			probability (float): error probability of every edge, needed to reweight the graph to translate
				maximum-likelihood decoding into minimium-weight-perfect-matching decoding
		"""
		weights = np.log((1 - probability) / probability)
		pcmSparse = csr_matrix(pcm)
		self.matching = pymatching.Matching.from_check_matrix(pcmSparse, weights=weights)

	def decode(self, syndromes):
		"""
		Decodes a batch of syndrome based on pymatching's implementation of minimial weight perfect matching.

		PARAMETERS
			syndromes (csr_matrix): a batch of syndromes, shape (batch size, single syndrome size)
		RETURN
			corrections (np.ndarray): corrections, shape (batch size, number of qubits)
		"""
		if hasattr(syndromes, "toarray"):
			syndromes = syndromes.toarray()
		syndromes = np.asarray(syndromes, dtype=np.uint8)
		return self.matching.decode_batch(syndromes)


class Tesseract(Decoder):
	"""
	Class to define Tesseract decoder.

	Builds a stim.DetectorErrorModel where detector D{i} is check row i of pcm and
	logical observable L{j} is qubit/error column j, so the compiled decoder's flipped-observable
	output is directly a correction in qubit space -- matching DecoderMWPM's convention.

	PARAMETERS
		decoder (tesseract_decoder.tesseract.TesseractDecoder): compiled Tesseract decoder
	"""
	def __init__(self, pcm, probability, **tesseractConfigKwargs):
		"""
		PARAMETERS
			pcm (csr_matrix): parity check matrix of the code
			probability (float): error probability of every qubit/error mechanism (column),
				used to build the detector error model tesseract decodes against
			tesseractConfigKwargs: forwarded to tesseract_decoder.tesseract.TesseractConfig
				(e.g. det_beam, beam_climbing, pqlimit, det_orders)
		"""
		H = csr_matrix(pcm).tocoo()
		numChecks, numQubits = H.shape

		detectorsByColumn = [[] for _ in range(numQubits)]
		for row, col in zip(H.row, H.col):
			detectorsByColumn[col].append(int(row))

		lines = [
			f"error({probability}) " + " ".join(f"D{r}" for r in dets) + f" L{j}"
			for j, dets in enumerate(detectorsByColumn)
		]
		# registers every check as a detector even if no error triggers it, so
		# dem.num_detectors always matches pcm's row count
		lines += [f"detector D{i}" for i in range(numChecks)]

		dem = stim.DetectorErrorModel("\n".join(lines))
		config = tesseract.TesseractConfig(dem=dem, **tesseractConfigKwargs)
		self.decoder = config.compile_decoder()

	def decode(self, syndromes):
		"""
		Decodes a batch of syndromes using the Tesseract decoder.

		PARAMETERS
			syndromes (csr_matrix): a batch of syndromes, shape (batch size, single syndrome size)
		RETURN
			corrections (np.ndarray): corrections, shape (batch size, number of qubits)
		"""
		if hasattr(syndromes, "toarray"):
			syndromes = syndromes.toarray()
		syndromes = np.asarray(syndromes, dtype=bool)
		return self.decoder.decode_batch(syndromes)


# class Frontier(Decoder):
# 	"""
# 	Class to define the Frontier decoder (github.com/aleverrier/frontier), a pruned
# 	dynamic-programming QLDPC decoder.

# 	Frontier only decides a logical class (a bitmask over homologyProjection's rows), never a
# 	physical correction -- its whole design intentionally sums probability mass over merged,
# 	degenerate error paths rather than tracking representatives, so no per-shot correction can be
# 	recovered from it directly. To still satisfy Decoder.decode's contract, this wraps a
# 	baseDecoder that supplies any correction x0 with pcm @ x0 = syndrome, then patches
# 	x0 with a logical operator (via homologyInclusion) so its homology class (read via
# 	homologyProjection) matches Frontier's predicted class.

# 	homologyProjection/homologyInclusion must be the (P, S) retraction pair from
# 	ChainComplex.homology_projection/homology_inclusion (P @ S = identity on H_qLevel), not
# 	Code.logical_operators() alone: same-type logical-operator representatives pair trivially with
# 	each other (L @ L.T = 0 mod 2 in general), so L @ correction can't distinguish which of the
# 	2**k cosets a correction is in. homology_projection is instead built from inverting the full
# 	[boundaries; homology-representatives; complement] basis, so it correctly reads the homology
# 	class of any cocycle, not just ones built from homology_inclusion.

# 	PARAMETERS
# 		model (frontier.FrontierModel): compiled Frontier model, with num_observables equal to
# 			homologyProjection's row count
# 		P (csr_matrix): homologyProjection, shape (k, n)
# 		S (csr_matrix): homologyInclusion, shape (n, k)
# 		baseDecoder (Decoder): supplies the particular correction Frontier's class prediction patches
# 		K, Delta: Frontier beam-search parameters, forwarded to every decode_frontier call
# 	"""
# 	def __init__(self, code, probability, baseDecoder, K, Delta, **frontierDecodeKwargs):
# 		"""
# 		PARAMETERS
# 			code (Code): error correction code to decode; pcm/homologyProjection/homologyInclusion
# 				are all derived from code.H/code.complex.homology_projection(code.qLevel).morphism/
# 				code.complex.homology_inclusion(code.qLevel).morphism -- always at code.qLevel, the
# 				same degree code.H is already built at (see Code.__init__)
# 			probability (float): error probability of every qubit/error mechanism (column), used to
# 				build the Frontier model this decoder decodes against
# 			baseDecoder (Decoder): decoder supplying a particular correction per shot
# 			K (int): Frontier beam width -- no library default, must be chosen per code/distance
# 			Delta (float): Frontier pruning threshold -- no library default
# 			frontierDecodeKwargs: forwarded to frontier.decode_frontier (e.g. score_alpha, metric_mode)
# 		"""
# 		pcm = code.H
# 		homologyProjection = code.complex.homology_projection(code.qLevel).morphism
# 		homologyInclusion = code.complex.homology_inclusion(code.qLevel).morphism

# 		H = csr_matrix(pcm).tocoo()
# 		P = csr_matrix(homologyProjection).tocoo()
# 		numChecks, numQubits = H.shape
# 		k = P.shape[0]

# 		detectorsByColumn = [[] for _ in range(numQubits)]
# 		for row, col in zip(H.row, H.col):
# 			detectorsByColumn[col].append(int(row))
# 		logicalsByColumn = [[] for _ in range(numQubits)]
# 		for row, col in zip(P.row, P.col):
# 			logicalsByColumn[col].append(int(row))

# 		factors = [
# 			FactorTransition(
# 				factor_id=j,
# 				outcomes=(
# 					OutcomeTransition(probability=1 - probability, detector_mask=0, logical_mask=0),
# 					OutcomeTransition(
# 						probability=probability,
# 						detector_mask=_bitmask(detectorsByColumn[j]),
# 						logical_mask=_bitmask(logicalsByColumn[j]),
# 					),
# 				),
# 			)
# 			for j in range(numQubits)
# 		]
# 		columns, _ = optimize_column_order(columns_from_factor_transitions(factors), num_detectors=numChecks)
# 		layout = build_frontier_layout(columns, num_detectors=numChecks)
# 		self.model = FrontierModel(columns=tuple(columns), layout=layout, num_detectors=numChecks, num_observables=k)

# 		self.P = csr_matrix(homologyProjection)
# 		self.S = csr_matrix(homologyInclusion)
# 		self.baseDecoder = baseDecoder
# 		self.K = K
# 		self.Delta = Delta
# 		self.frontierDecodeKwargs = frontierDecodeKwargs

# 	def decode(self, syndromes):
# 		"""
# 		Decodes a batch of syndromes: gets a particular correction from baseDecoder, then patches
# 		its homology class shot by shot (Frontier's own API decodes one syndrome at a time) to match
# 		Frontier's logical-class prediction.

# 		PARAMETERS
# 			syndromes (csr_matrix): a batch of syndromes, shape (batch size, single syndrome size)
# 		RETURN
# 			corrections (csr_matrix): corrections, shape (batch size, number of qubits)
# 		"""
# 		syndromes = csr_matrix(syndromes)
# 		x0 = csr_matrix(self.baseDecoder.decode(syndromes))

# 		k = self.P.shape[0]
# 		baseClass = toolbox.mod2_sparse(self.P @ x0.T).T.toarray()

# 		syndromesDense = syndromes.toarray().astype(np.uint8)
# 		patchRows = np.zeros((syndromes.shape[0], k), dtype=np.uint8)
# 		for row in range(syndromes.shape[0]):
# 			syndromeInt = _bitmask(np.flatnonzero(syndromesDense[row]))
# 			result = decode_frontier(self.model, syndromeInt, K=self.K, Delta=self.Delta, **self.frontierDecodeKwargs)
# 			if result.logical_hat is not None:
# 				target = np.array([(result.logical_hat >> i) & 1 for i in range(k)], dtype=np.uint8)
# 				patchRows[row] = (target - baseClass[row]) % 2

# 		correction = x0 + (self.S @ csr_matrix(patchRows).T).T
# 		return toolbox.mod2_sparse(correction)


class BP(Decoder):
	"""
	Class to define belief propagation decoding.

	PARAMETERS
		decoder (ldpc.bp_decoder.BpDecoder): compiled BP decoder
	"""
	def __init__(self, pcm, probability, max_iter=25, ms_scaling_factor=0.9, schedule='parallel', bp_method='minimum_sum'):
		"""
		PARAMETERS
			pcm (csr_matrix): parity check matrix of the code
			probability (float): error probability of every qubit/error mechanism (column), used
				as the BP decoder's initial error rate
			max_iter (int): maximum number of BP iterations
			ms_scaling_factor (float): minimum-sum scaling factor
			schedule (str): message passing schedule, 'parallel' or 'serial'
			bp_method (str): BP method, e.g. 'minimum_sum'
		"""
		self.decoder = BpDecoder(
			pcm,
			error_rate=probability,
			max_iter=max_iter,
			ms_scaling_factor=ms_scaling_factor,
			schedule=schedule,
			bp_method=bp_method
		)

	def decode(self, syndromes):
		"""
		Decodes a batch of syndromes. BpDecoder.decode only accepts a single dense 1D vector at a
		time (no native batching), so each shot is decoded individually.

		PARAMETERS
			syndromes (csr_matrix): a batch of syndromes, shape (batch size, single syndrome size)
		RETURN
			corrections (np.ndarray): corrections, shape (batch size, number of qubits)
		"""
		if hasattr(syndromes, "toarray"):
			syndromes = syndromes.toarray()
		syndromes = np.asarray(syndromes, dtype=np.uint8)

		return np.array([self.decoder.decode(s) for s in syndromes])


class BPOSD(Decoder):
	"""
	Class to define belief propagationn decoding with OSD.

	PARAMETERS
		decoder (ldpc.bposd_decoder.BpOsdDecoder): compiled BP-OSD decoder
	"""
	def __init__(self, pcm, probability, bp_method='minimum_sum', ms_scaling_factor=1, max_iter=200, osd_method='OSD_CS', osd_order=0):
		self.decoder = BpOsdDecoder(
			pcm,
			error_rate=probability,
			bp_method=bp_method,
			ms_scaling_factor=ms_scaling_factor,
			max_iter=max_iter,
			osd_method=osd_method,
			osd_order=osd_order
		)

	def decode(self, syndromes):
		"""
		Decodes a batch of syndromes. BpDecoder.decode only accepts a single dense 1D vector at a
		time (no native batching), so each shot is decoded individually.

		PARAMETERS
			syndromes (csr_matrix): a batch of syndromes, shape (batch size, single syndrome size)
		RETURN
			corrections (np.ndarray): corrections, shape (batch size, number of qubits)
		"""
		if hasattr(syndromes, "toarray"):
			syndromes = syndromes.toarray()
		syndromes = np.asarray(syndromes, dtype=np.uint8)

		return np.array([self.decoder.decode(s) for s in syndromes])


class BPRelay(Decoder):
	"""
	Class to define the Relay-BP decoder (github.com/trmue/relay; Müller et al., "Improved Belief
	Propagation Is Sufficient for Real-Time Decoding of Quantum Memory", arXiv:2506.01779).

	PARAMETERS
		decoder (relay_bp.RelayDecoderF64): compiled Relay-BP decoder
	"""
	def __init__(self, pcm, probability, gamma0=0.1, pre_iter=80, num_sets=300, set_max_iter=60,
			gamma_dist_interval=None, stop_nconv=1, alpha=None):
		"""
		PARAMETERS
			pcm (csr_matrix): parity check matrix of the code
			probability (float): error probability of every qubit/error mechanism (column), used
				as the uniform prior for every error variable
			gamma0 (float): memory strength of the first, ordered ensemble member
			pre_iter (int): max BP iterations spent on that first ensemble member
			num_sets (int): number of disordered relay ensemble members run afterwards
			set_max_iter (int): max BP iterations per relay ensemble member
			gamma_dist_interval (tuple[float, float]): uniform sampling range for the disordered
				per-variable memory strengths of every ensemble member after the first; None (the
				default) omits the argument and defers to relay_bp's own choice
			stop_nconv (int): number of converged (syndrome-matching) solutions to collect before
				returning early
			alpha (float): min-sum check-to-variable message scaling factor; None (the default)
				omits the argument and defers to relay_bp's own choice
		"""
		pcm = csr_matrix(pcm)
		errorPriors = np.full(pcm.shape[1], probability, dtype=np.float64)
		relayKwargs = {}
		if gamma_dist_interval is not None:
			relayKwargs["gamma_dist_interval"] = gamma_dist_interval
		if alpha is not None:
			relayKwargs["alpha"] = alpha
		self.decoder = relay_bp.RelayDecoderF64(
			pcm,
			error_priors=errorPriors,
			gamma0=gamma0,
			pre_iter=pre_iter,
			num_sets=num_sets,
			set_max_iter=set_max_iter,
			stop_nconv=stop_nconv,
			**relayKwargs,
		)

	def decode(self, syndromes):
		"""
		Decodes a batch of syndromes using the Relay-BP decoder's native batch API.

		PARAMETERS
			syndromes (csr_matrix): a batch of syndromes, shape (batch size, single syndrome size)
		RETURN
			corrections (np.ndarray): corrections, shape (batch size, number of qubits)
		"""
		if hasattr(syndromes, "toarray"):
			syndromes = syndromes.toarray()
		syndromes = np.asarray(syndromes, dtype=np.uint8)
		return np.asarray(self.decoder.decode_batch(syndromes))


_HAMMING_TABLE = {
	(0, 0, 0): np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.uint8),
	(1, 0, 0): np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.uint8),
	(0, 1, 0): np.array([0, 1, 0, 0, 0, 0, 0], dtype=np.uint8),
	(1, 1, 0): np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.uint8),
	(0, 0, 1): np.array([0, 0, 1, 0, 0, 0, 0], dtype=np.uint8),
	(1, 0, 1): np.array([0, 0, 0, 0, 0, 1, 0], dtype=np.uint8),
	(0, 1, 1): np.array([0, 0, 0, 0, 1, 0, 0], dtype=np.uint8),
	(1, 1, 1): np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.uint8),
}


class HammingLookUp(Decoder):
	"""
	Class to define a syndrome lookup-table decoder for the Hamming code specifically. The
	syndrome -> minimum-weight correction table (_HAMMING_TABLE) is hardcoded, not rebuilt on
	every use.

	PARAMETERS
		table (dict[tuple, np.ndarray]): syndrome (as a plain tuple of 0/1 check outcomes) ->
			minimum-weight correction reproducing that syndrome
		numBits (int): number of bits (dimension of a correction), 7 for the Hamming code
	"""
	def __init__(self):
		self.table = _HAMMING_TABLE
		self.numBits = 7

	def decode(self, syndromes):
		"""
		Decodes a batch of syndromes by table lookup.

		PARAMETERS
			syndromes (csr_matrix): a batch of syndromes, shape (batch size, single syndrome size)
		RETURN
			corrections (np.ndarray): corrections, shape (batch size, number of bits)
		"""
		if hasattr(syndromes, "toarray"):
			syndromes = syndromes.toarray()
		syndromes = np.asarray(syndromes, dtype=np.uint8)
		zero = np.zeros(self.numBits, dtype=np.uint8)
		return np.array([
			self.table.get(tuple(row), zero)
			for row in syndromes
		], dtype=np.uint8)


class SteaneLookUp(HammingLookUp):
	"""
	Class to define a syndrome lookup-table for the Stean code. Delegating decoding the the classical
	lookup-table Hamming decoder.
	"""
	pass
