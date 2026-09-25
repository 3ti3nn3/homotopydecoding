from .codes import Code, CodeFamily
from .classiccode import *
import csv
from pathlib import Path
from scipy.io import mmread
from scipy.sparse import csr_matrix
from ..category.laurentring import *
from sympy import Matrix, symbols


class SurfaceCode(Code):
    """
    Class to define the surface code, a quantum error correction code.

    PARAMETERS
        n (int): number of qubits
        k (int): number of logical qubits
        d (int): distance of the code
        qLevel (int): level of qubit encoding in code 
        complex (ChainComplex): underlying chain comlpex of a CSS code
        H (scipy.sparse): sparse parity check matrix
    """
    def __init__(self, l1, l2):
        """
        PARAMETERS
            l1 (int): length of the surface code
            l2 (int): width of the surface code
        """
        rep1 = RepititionCode(l1).complex
        rep2 = RepititionCode(l2).complex
        complex = rep1.otimes(rep2.dual())
        super().__init__(complex.chain(1).dimension, 1, l1, 1, complex)
    
    def __repr__(self):
        return f"Surface code [[{self.n}, {self.k}, {self.d}]]"


class SurfaceSmoothCode(Code):
    """
    Class to define the surface code with smooth boundary conditions, a quantum error correction code.

    PARAMETERS
        n (int): number of qubits
        k (int): number of logical qubits
        d (int): distance of the code
        qLevel (int): level of qubit encoding in code 
        complex (ChainComplex): underlying chain comlpex of a CSS code
        H (scipy.sparse): sparse parity check matrix
    """
    def __init__(self, l1, l2):
        """
        PARAMETERS
            l1 (int): length of the surface code
            l2 (int): width of the surface code
        """
        rep1 = RepititionCode(l1).complex
        rep2 = RepititionCode(l2).complex
        complex = rep1.otimes(rep2)
        super().__init__(complex.chain(1).dimension, 0, 0, 1, complex)

    def __repr__(self):
        return f"Surface code [[{self.n}, {self.k}, {self.d}]] with smooth boundary conditions"


class SurfaceRoughCode(Code):
    """
    Class to define the surface code with rough boundary conditions, a quantum error correction code.

    PARAMETERS
        n (int): number of qubits
        k (int): number of logical qubits
        d (int): distance of the code
        qLevel (int): level of qubit encoding in code 
        complex (ChainComplex): underlying chain comlpex of a CSS code
        H (scipy.sparse): sparse parity check matrix
    """
    def __init__(self, l1, l2):
        """
        PARAMETERS
            l1 (int): length of the surface code
            l2 (int): width of the surface code
        """
        rep1 = RepititionCode(l1).complex
        rep2 = RepititionCode(l2).complex
        rep1Dual = rep1.dual()
        rep2Dual = rep2.dual()
        complex = rep1Dual.otimes(rep2Dual)
        super().__init__(complex.chain(1).dimension, 0, 0, 1, complex)
    
    def __repr__(self):
        return f"Surface code [[{self.n}, {self.k}, {self.d}]] with rough boundary conditions"


class ToricCode(Code):
    """
    Class to define the toric code, a quantum error correction code.
    
    PARAMETERS
        n (int): number of qubits
        k (int): number of logical qubits
        d (int): distance of the code
        qLevel (int): level of qubit encoding in code 
        complex (ChainComplex): underlying chain comlpex of a CSS code
        H (scipy.sparse): sparse parity check matrix
    """
    def __init__(self, l1, l2):
        """
        PARAMETERS
            l1 (int): length of the toric code
            l2 (int): width of the toric code
        """
        rep1 = RepititionCyclicCode(l1).complex
        rep2 = RepititionCyclicCode(l2).complex
        complex = rep1.otimes(rep2)
        super().__init__(complex.chain(1).dimension, 2, min(l1, l2), 1, complex)
    
    def __repr__(self):
        return f"Toric code [[{self.n}, {self.k}, {self.d}]]"


class SteaneCode(Code): 
    """
    Class to define the Steane code.

    PARAMETERS
        n (int): number of qubits
        k (int): number of logical qubits
        d (int): distance of the code
        qLevel (int): level of qubit encoding in code 
        complex (ChainComplex): underlying chain comlpex of a CSS code
        H (scipy.sparse): sparse parity check matrix
    """
    def __init__(self):
        H = csr_matrix([
            [1, 0, 0, 1, 0, 1, 1],
            [0, 1, 0, 1, 1, 0, 1],
            [0, 0, 1, 0, 1, 1, 1]
        ])
        # self-dual Hamming(7,4,3) parity check matrix, used for both X- and Z-checks (H @ H.T = 0
        # mod 2), giving the 3-term chain complex C_2 --H.T--> C_1 --H--> C_0 of the [[7,1,3]] code
        C0, C1, C2 = VectorSpaceF2(3), VectorSpaceF2(7), VectorSpaceF2(3)
        complex = ChainComplex([C0, C1, C2], [VectorSpaceMorphismF2(C1, C0, H), VectorSpaceMorphismF2(C2, C1, H.transpose())])
        super().__init__(7, 1, 3, 1, complex)

    def __repr__(self):
        return f"Steane code [[{self.n}, {self.k}, {self.d}]]"


class QuantumTensorOneChain(Code):
    """
    Class to define a quantum code as the tensor product of another quantum code  
    with a chain complex of lenght one. 

    PARAMETERS
        n (int): number of qubits
        k (int): number of logical qubits
        d (int): distance of the code
        qLevel (int): level of qubit encoding in code 
        complex (ChainComplex): underlying chain comlpex of a CSS code
        H (scipy.sparse): sparse parity check matrix
    """
    def __init__(self, qCode, oChain):
        """
        PARAMETERS
            qCode (Code): quantum error correction code
            oChain (ChainComplex): one chain chain complex
        """
        prod = qCode.complex.otimes(oChain)
        super().__init__(prod.chain(1).dimension, qCode.k, qCode.d, 1, prod)
    
    def __repr__(self):
        return f"Q (x) C_0 code [[{self.n}, {self.k}, {self.d}]]"


class QTannerCode(Code):
    """
    Class to define a quantum Tanner code from the qtanner-search database
    (https://aleverrier.github.io/qtanner-search/best_codes/), read from the parity check matrices
    stored in code/qtanner_data (see qtanner_fetch.py to download more).

    PARAMETERS
        n (int): number of qubits
        k (int): number of logical qubits
        d (int): upper bound on the distance of the code as reported by the database (found with m4ri)
        qLevel (int): level of qubit encoding in code
        complex (ChainComplex): underlying chain comlpex of a CSS code
        H (scipy.sparse): sparse parity check matrix
        codeId (str): identifier of the code in the database
        group (str): group the code is built from
    """
    dataDir = Path(__file__).parent / "qtanner_data"

    def __init__(self, codeId=None, track=None, n=None, k=None, d=None, group=None):
        """
        Select the code either by codeId or by properties, e.g. QTannerCode(n=288, k=12). If several
        stored codes match the properties, the one with the largest distance bound is taken.

        PARAMETERS
            codeId (str): identifier of the code in the database, see QTannerCode.available
            track (str): local code of the database ("633", "844" or "212"), inferred from the index if None
            n (int): number of qubits
            k (int): number of logical qubits
            d (int): distance upper bound as reported by the database
            group (str): group the code is built from, as reported by the database, e.g. "SmallGroup(8,1)"
        """
        info = self._lookup(codeId, track, n=n, k=k, d_ub=d, group=group)
        codeId = info["code_id"]
        folder = self.dataDir / info["track"]
        Hx = csr_matrix(mmread(folder / f"{codeId}__Hx.mtx")).astype(int)
        Hz = csr_matrix(mmread(folder / f"{codeId}__Hz.mtx")).astype(int)
        Hx.data %= 2
        Hz.data %= 2
        Hx.eliminate_zeros()
        Hz.eliminate_zeros()
        if ((Hx @ Hz.T).data % 2).any():
            raise ValueError("Hx and Hz do not commute, so they do not define a CSS code.")

        # X- and Z-checks enter the chain complex C_2 --Hz^T--> C_1 --Hx--> C_0 symmetrically
        C0, C1, C2 = VectorSpaceF2(Hx.shape[0]), VectorSpaceF2(Hx.shape[1]), VectorSpaceF2(Hz.shape[0])
        complex = ChainComplex([C0, C1, C2], [VectorSpaceMorphismF2(C1, C0, Hx), VectorSpaceMorphismF2(C2, C1, Hz.transpose().tocsr())])
        self.codeId = codeId
        self.group = info["group"]
        super().__init__(Hx.shape[1], int(info["k"]), int(info["d_ub"]), 1, complex)

    @classmethod
    def available(cls, track=None, **filters):
        """
        Lists the codes stored locally.

        PARAMETERS
            track (str): only codes of this local code of the database
            filters: only codes whose index column (n, k, d_ub, group) equals the given value
        RETURN
            list of dicts with keys code_id, track, group, n, k, d_ub
        """
        with open(cls.dataDir / "index.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        return [r for r in rows
                if (track is None or r["track"] == str(track))
                and all(r[key] == str(value) for key, value in filters.items())]

    @classmethod
    def _lookup(cls, codeId, track, **filters):
        filters = {key: value for key, value in filters.items() if value is not None}
        if codeId is not None:
            filters["code_id"] = codeId
        if not filters:
            raise ValueError("Specify codeId or some of n, k, d, group.")
        matches = cls.available(track, **filters)
        if not matches:
            raise ValueError(f"No stored qTanner code matches {filters}, see QTannerCode.available.")
        return max(matches, key=lambda r: int(r["d_ub"]))

    def __repr__(self):
        return f"qTanner code [[{self.n}, {self.k}, <={self.d}]] ({self.group})"


class ToricCodeFamily(CodeFamily):
    """
    Class to define a code family of Toric Codes. 

	PARAMETERS
		distances (list[int]): list of distances
		codes (list[Code]):
    """
    def __init__(self, distances):
        """
        PARAMETERS 
            distances (list[int]): list of distances
        """
        codes = []
        for d in distances:
            codes.append(ToricCode(d, d))
        super().__init__(codes)
    
    def __repr__(self):
        return f"Code family of Toric Code {[[(code.n, code.k, code.d)] for code in self.codes]}"


class ColorCode(Code):
    """
    Class to define the 2-dimensional color code with periodic boundary condition.
    """
    def __init__(self, xSize: int, ySize: int):
        """
        PARAMETERS
            xSize (int): size of the color code in x direction, must be dividable by 3
            ySize (int): size of the color code in y direction, must be dividable by 3
        """
        assert xSize % 3 == 0, "Size in x direction must be dividable by 3."
        assert ySize % 3 == 0, "Size in y direction must be dividable by 3."

        x, y = sympy.symbols('x y')
        
        R = LaurentRing(2, [xSize, ySize], 1)
        R2 = LaurentRing(2, [xSize, ySize], 2)

        dCC2 = LaurentRingMorphism(R, R2, sympy.Matrix([
            [1 + x**-1 + y**-1],
            [x**-1 + y**-1*x**-1 + y**-1]
        ]))
        dCC1 = LaurentRingMorphism(R2, R, sympy.Matrix([
            [1 + x + y, x + y + x*y]
        ]))
        ccLaur = ChainComplex([R, R2, R], [dCC1, dCC2])

        cc = ccLaur.vectorspacesf2()

        super().__init__(cc.chain(1).dimension, cc.homology(1).dimension, min(xSize, ySize), 1, cc)

    def __repr__(self):
        return f"Color code"


class GrossCode(Code): 
    """
    Class to define the Gross code. 
    """
    def __init__(self):
        x, y = sympy.symbols('x y')

        A = x**3 + y**2 + y
        B = y**3 + x**2 + x 
        m = int(6)
        l = int(12)

        R = LaurentRing(2, [l, m], 1)
        R2 = R.oplus(R)
        d1 = LaurentRingMorphism(R2, R, sympy.Matrix([[A, B]]))
        d2 = LaurentRingMorphism(R, R2, sympy.Matrix([[B], [A]]))
        gc = ChainComplex([R, R2, R], [d1, d2]).vectorspacesf2().dual()

        super().__init__(gc.chain(1).dimension, gc.homology(1).dimension, int(12), 1, gc)

    def __repr__(self):
        return f"Gross code [[144, 12, 12]]"
