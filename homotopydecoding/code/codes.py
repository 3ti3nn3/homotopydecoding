class Code():
    """
    An error correction code, [[n, k, d]] for quantum codes and [n, k, d] for classical codes, given by its chain complex.
    """
    def __init__(self, n, k, d, qLevel, complex):
        """
        Stores the code parameters and the parity check matrix, and checks them against the chain complex.

        PARAMETERS
            n (int): number of qubits
            k (int): number of logical qubits
            d (int): distance of the code
            qLevel (int): level of the chain complex the qubits live on
            complex (ChainComplex): underlying chain complex of a CSS code
        """
        self.n = n
        self.k = k
        self.d = d
        self.qLevel = qLevel
        self.complex = complex
        self.H = self.complex.differential(self.qLevel - 1).morphism
        self._check_code_properties()

    @classmethod
    def from_complex(cls, complex, d, qLevel=1):
        """
        Builds a code from a chain complex, reading n and k off the chain and homology at qLevel.

        PARAMETERS
            complex (ChainComplex): underlying chain complex
            d (int): distance of the code
            qLevel (int): level of the chain complex the qubits live on
        RETURN
            code (Code): the code
        """
        return cls(complex.chain(qLevel).dimension, complex.homology(qLevel).dimension, d, qLevel, complex)

    def _check_code_properties(self):
        """
        Checks that n and k are consistent with the underlying chain complex, raises a ValueError otherwise.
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
        """
        The chains of the underlying chain complex.

        RETURN
            chains (list[Object]): the chains
        """
        return self.complex.chains

    @property
    def differentials(self):
        """
        The differentials of the underlying chain complex.

        RETURN
            differentials (list[Morphism]): the differentials
        """
        return self.complex.differentials

    # representation
    def __repr__(self):
        """
        Placeholder, the subclasses name the code.

        RETURN
            repr (str): "Not implemented!"
        """
        return "Not implemented!"

    # logical operators
    def logical_operators(self):
        """
        A basis of the logical operators of the code, from the homology at qLevel.

        RETURN
            logicals (np.ndarray): one logical operator per row
        """
        return self.complex.homology_inclusion(self.qLevel).morphism.transpose().toarray()


class CodeFamily():
    """
    A family of codes, e.g. the same code at several distances.
    """
    def __init__(self, codes):
        """
        Stores the codes and their distances.

        PARAMETERS
            codes (list[Code]): the codes of the family
        """
        self.codes = codes
        self.distances = [code.d for code in codes]
