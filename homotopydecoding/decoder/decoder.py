class Decoder():
	"""
	Class to ensure access to a decoder function.
	"""
	def __init__(self):
		"""
		Nothing to initiate.
		"""

	def decode(self, syndromes):
		"""
		If the self.decoder function of the actual base class is called, raise an error that the decoder
		is not yet implemented.

		PARAMETERS
			syndromes (csr_matrix): a batch of syndromes, shape (size of the batch, size of a single syndrome)
		"""
		raise ValueError("Decoding function is not implemented.")
