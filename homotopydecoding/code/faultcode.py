from .codes import Code, CodeFamily
from .classiccode import *
from .quantumcode import *

class FaultComplex(Code): 
    """
    Class to define a fault complex of a quantum error correction code. Mathematically, 
    the fault-complex is the tensor product of 

    PARAMETERS
        qCode (Code): underlying quantum code
    """
    def __init__(self, qCode, l):
        """
        PARAMETERS
            qCode (Code): quantum error correction code
            l (int): lenght of the repition code
        """
        self.qCode = qCode

        repT = RepititionCode(l).complex.dual()
        faultComplex = qCode.complex.otimes(repT)
        n = faultComplex.chain(1).dimension
        k = faultComplex.homology(1).dimension
        super().__init__(n, k, self.qCode.d, 1, faultComplex)
    
    def __repr__(self):
        return f"Fault complex of {self.qCode!r}"


class ToricCodeFaultComplexFamily(CodeFamily):
    """
    Class to define a family of fault complexes of toric code. 
    """
    def __init__(self, distances, l):
        """
        PARAMETERS
            distances (list[int]): distances
            l (int): lenght of the repition code
        """
        codes = []
        for d in distances:
            codes.append(FaultComplex(ToricCode(d, d), l))
        super().__init__(codes)
    
    def __repr__(self): 
        return f"Code family of Fault Complex of {self.codes[0]!r}"