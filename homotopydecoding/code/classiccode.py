import numpy as np
from ..category.vectorspacef2 import VectorSpaceF2, VectorSpaceMorphismF2
from ..category.chaincomplex import ChainComplex
from .codes import Code


class RepititionChain(ChainComplex):
    """
    Class to define the chain complex of the repitition code, a classical error correction code.
    """
    def __init__(self, n):
        """
        PARAMETERS
            n (int): number of qubits
        """
        H = np.zeros((n-1, n), dtype=np.int64)
        for check in range(n-1):
            H[check, check] = 1
            H[check, check + 1] = 1
        C0, C1 = VectorSpaceF2(n - 1), VectorSpaceF2(n)
        super().__init__([C0, C1], [VectorSpaceMorphismF2(C1, C0, H)])


class RepititionDangChain(ChainComplex):
    """
    Class to define the chain complex of the repitition code, a classical error correction code.
    """
    def __init__(self, n):
        """
        PARAMETERS
            n (int): number of qubits
        """
        H = np.zeros((n, n), dtype=np.int64)
        for check in range(n-1):
            H[check, check] = 1
            H[check + 1, check] = 1
        H[n - 1 , n - 1] = 1
        C0, C1 = VectorSpaceF2(n), VectorSpaceF2(n)
        super().__init__([C0, C1], [VectorSpaceMorphismF2(C1, C0, H)])


class RepititionCyclicChain(ChainComplex):
    """
    Class to define the chain complex of the repitition code with cyclic boundary conditions.
    """
    def __init__(self, n):
        """
        PARAMETERS
            n (int): number of qubits
        """
        H = np.zeros((n, n), dtype=np.int64)
        for check in range(n):
            H[check, check] = 1
            H[(check + 1) % n, check] = 1
        C0, C1 = VectorSpaceF2(n), VectorSpaceF2(n)
        super().__init__([C0, C1], [VectorSpaceMorphismF2(C1, C0, H)])
    

class RepititionCode(Code):
    """
	Class to define the repition code, a classical error correction code.
	"""
    def __init__(self, n):
        """
        PARAMETERS
            n (int): number of qubits
        """
        super().__init__(n, 1, n, 1, RepititionChain(n))

    def __repr__(self):
        return f"Repitition code [[{self.n}, {self.k}, {self.d}]]"


class RepititionDangCode(Code):
    """
    Class to define the repition code, a classical error correction code.
    """
    def __init__(self, n):
        """
        PARAMETERS
            n (int): number of qubits
        """
        super().__init__(n, 0, 0, 1, RepititionDangChain(n))

    def __repr__(self):
        return f"Dangeling Repitition code [[{self.n}, {self.k}, {self.d}]]"


class RepititionCyclicCode(Code):
    """
    Class to define the repition code, a classical error correction code.
    """
    def __init__(self, n):
        """
        PARAMETERS
            n (int): number of qubits
        """
        super().__init__(n, 1, n, 1, RepititionCyclicChain(n))

    def __repr__(self):
        return f"Cyclic Repitition code [[{self.n}, {self.k}, {self.d}]]"

class HammingCode(Code): 
    """
    Class to define the Hamming code.

    PARAMETERS
        n (int): number of qubits
        k (int): number of logical qubits
        d (int): distance of the code
        qLevel (int): level of qubit encoding in code 
        complex (ChainComplex): underlying chain comlpex of a CSS code
        H (scipy.sparse): sparse parity check matrix
    """
    def __init__(self):
        H = np.array([
            [1, 0, 0, 1, 0, 1, 1],
            [0, 1, 0, 1, 1, 0, 1],
            [0, 0, 1, 0, 1, 1, 1]
        ])
        C0, C1 = VectorSpaceF2(3), VectorSpaceF2(7)
        complex = ChainComplex([C0, C1], [VectorSpaceMorphismF2(C1, C0, H)])
        super().__init__(7, 4, 3, 1, complex)

    def __repr__(self):
        return f"Hamming code [{self.n}, {self.k}, {self.d}]"
