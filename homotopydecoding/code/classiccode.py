import numpy as np
from ..category.vectorspacef2 import VectorSpaceF2, VectorSpaceMorphismF2
from ..category.chaincomplex import ChainComplex
from .codes import Code


class RepititionCode(Code):
    """
    The repetition code, a classical code with checks between neighbouring bits.
    """
    def __init__(self, n):
        """
        Builds the (n-1) x n parity check matrix of the open repetition code.

        PARAMETERS
            n (int): number of bits
        """
        H = np.zeros((n-1, n), dtype=np.int64)
        for check in range(n-1):
            H[check, check] = 1
            H[check, check + 1] = 1
        C0, C1 = VectorSpaceF2(n - 1), VectorSpaceF2(n)
        complex = ChainComplex([C0, C1], [VectorSpaceMorphismF2(C1, C0, H)])
        super().__init__(n, 1, n, 1, complex)

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name and parameters of the code
        """
        return f"Repitition code [[{self.n}, {self.k}, {self.d}]]"


class RepititionDangCode(Code):
    """
    The repetition code with an additional check on the last bit, which has no logical bits.
    """
    def __init__(self, n):
        """
        Builds the n x n parity check matrix of the dangling repetition code.

        PARAMETERS
            n (int): number of bits
        """
        H = np.zeros((n, n), dtype=np.int64)
        for check in range(n-1):
            H[check, check] = 1
            H[check + 1, check] = 1
        H[n - 1 , n - 1] = 1
        C0, C1 = VectorSpaceF2(n), VectorSpaceF2(n)
        complex = ChainComplex([C0, C1], [VectorSpaceMorphismF2(C1, C0, H)])
        super().__init__(n, 0, 0, 1, complex)

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name and parameters of the code
        """
        return f"Dangeling Repitition code [[{self.n}, {self.k}, {self.d}]]"


class RepititionCyclicCode(Code):
    """
    The cyclic repetition code, with an additional check between the last and the first bit.
    """
    def __init__(self, n):
        """
        Builds the n x n parity check matrix of the cyclic repetition code.

        PARAMETERS
            n (int): number of bits
        """
        H = np.zeros((n, n), dtype=np.int64)
        for check in range(n):
            H[check, check] = 1
            H[(check + 1) % n, check] = 1
        C0, C1 = VectorSpaceF2(n), VectorSpaceF2(n)
        complex = ChainComplex([C0, C1], [VectorSpaceMorphismF2(C1, C0, H)])
        super().__init__(n, 1, n, 1, complex)

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name and parameters of the code
        """
        return f"Cyclic Repitition code [[{self.n}, {self.k}, {self.d}]]"


class HammingCode(Code):
    """
    The classical [7, 4, 3] Hamming code.
    """
    def __init__(self):
        """
        Builds the 3 x 7 parity check matrix of the Hamming code.
        """
        H = np.array([
            [1, 0, 0, 1, 0, 1, 1],
            [0, 1, 0, 1, 1, 0, 1],
            [0, 0, 1, 0, 1, 1, 1]
        ])
        C0, C1 = VectorSpaceF2(3), VectorSpaceF2(7)
        complex = ChainComplex([C0, C1], [VectorSpaceMorphismF2(C1, C0, H)])
        super().__init__(7, 4, 3, 1, complex)

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name and parameters of the code
        """
        return f"Hamming code [{self.n}, {self.k}, {self.d}]"
