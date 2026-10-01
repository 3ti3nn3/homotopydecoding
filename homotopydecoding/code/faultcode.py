from .codes import Code, CodeFamily
from .classiccode import *
from .quantumcode import *

class FaultComplex(Code):
    """
    The fault complex of a quantum code, the tensor product of its chain complex with the dual of a repetition code.
    """
    def __init__(self, qCode, l):
        """
        Builds the fault complex of qCode over l rounds.

        PARAMETERS
            qCode (Code): quantum error correction code
            l (int): length of the repetition code
        """
        self.qCode = qCode

        repT = RepititionCode(l).complex.dual()
        faultComplex = qCode.complex.otimes(repT)
        n = faultComplex.chain(1).dimension
        k = faultComplex.homology(1).dimension
        super().__init__(n, k, self.qCode.d, 1, faultComplex)

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name of the fault complex and its code
        """
        return f"Fault complex of {self.qCode!r}"


class ToricCodeFaultComplexFamily(CodeFamily):
    """
    The fault complexes of toric codes at several distances.
    """
    def __init__(self, distances, l):
        """
        Builds the fault complex of the d x d toric code for every distance.

        PARAMETERS
            distances (list[int]): distances
            l (int): length of the repetition code
        """
        codes = []
        for d in distances:
            codes.append(FaultComplex(ToricCode(d, d), l))
        super().__init__(codes)

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name of the family
        """
        return f"Code family of Fault Complex of {self.codes[0]!r}"
