class Code(): 
	"""
	Class to define a error correction code [[n,k ,d]] for quantum codes and [n,k,d] for classical codes. 

	PARAMETERS
		n (int): number of qubits
		k (int): number of logical qubits
 		d (int): distance of the code
 		qLevel (int): level of qubit encoding in code 
 		complex (ChainComplex): underlying chain comlpex of a CSS code
 		H (scipy.sparse): sparse parity check matrix
	"""
	def __init__(self, n, k, d, qLevel, complex):
		self.n = n
		self.k = k
		self.d = d
		self.qLevel = qLevel
		self.complex = complex
		self.H = self.complex.differential(self.qLevel - 1).morphism
		self._check_code_properties()

	def __repr__(self):
		return "Not implemented!"

	@classmethod
	def from_complex(cls, complex, d, qLevel=1):
		"""
		Builds a Code from a chain complex, deriving n/k from complex.chain(qLevel).dimension and
		complex.homology(qLevel).dimension -- the pattern used at nearly every simulation call site.
		"""
		return cls(complex.chain(qLevel).dimension, complex.homology(qLevel).dimension, d, qLevel, complex)

	def _check_code_properties(self):
		"""
		Checks if the code properties are consistent with the underlying chain complex.
		"""
		if self.n != self.complex.chain(self.qLevel).dimension:
			raise ValueError("Number of qubits does not match the underlying chain complex.")
		try:
			dimH1 = self.complex.homology(self.qLevel).dimension
		except ValueError:
			dimH1 = self.k
		if self.k != dimH1:
			raise ValueError(f"Number of logical qubits does not match the underlying chain complex: {self.k} vs {dimH1}")

	@property
	def chains(self):
		return self.complex.chains

	@property
	def differentials(self):
		return self.complex.differentials

	def logical_operators(self):
		"""
		Returns a basis of logical operators of the code.
		"""
		return self.complex.homology_inclusion(self.qLevel).morphism.transpose().toarray()


class CodeFamily():
	"""
	Class to define a code family, i.e. a set of codes in dependence of a variable for examples the distance. 

	PARAMETERS
		distances (list[int]): list of distances
		codes (list[Code]):
	"""
	def __init__(self, codes):
		self.codes = codes
		self.distances = [code.d for code in codes]