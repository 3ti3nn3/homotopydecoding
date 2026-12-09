from .codes import Code, CodeFamily
import sympy
from .classiccode import RepetitionCode, RepetitionCyclicCode
from ..category.laurentring import LaurentRing, LaurentRingMorphism
from ..category.chaincomplex import ChainComplex
from ..category.vectorspacef2 import VectorSpaceF2, VectorSpaceMorphismF2
import csv
from pathlib import Path
from scipy.io import mmread
from scipy.sparse import csr_matrix


class SurfaceCode(Code):
    """
    The surface code, the tensor product of a repetition code with the dual of another one.
    """
    def __init__(self, l1, l2):
        """
        Builds the l1 x l2 surface code.

        PARAMETERS
            l1 (int): length of the surface code
            l2 (int): width of the surface code
        """
        rep1 = RepetitionCode(l1).complex
        rep2 = RepetitionCode(l2).complex
        complex = rep1.otimes(rep2.dual())
        super().__init__(complex.chain(1).dimension, 1, l1, 1, complex)

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name and parameters of the code
        """
        return f"Surface code [[{self.n}, {self.k}, {self.d}]]"


class SurfaceSmoothCode(Code):
    """
    The surface code with smooth boundaries on all sides, which has no logical qubits.
    """
    def __init__(self, l1, l2):
        """
        Builds the l1 x l2 smooth surface code as the tensor product of two repetition codes.

        PARAMETERS
            l1 (int): length of the surface code
            l2 (int): width of the surface code
        """
        rep1 = RepetitionCode(l1).complex
        rep2 = RepetitionCode(l2).complex
        complex = rep1.otimes(rep2)
        super().__init__(complex.chain(1).dimension, 0, 0, 1, complex)

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name and parameters of the code
        """
        return f"Surface code [[{self.n}, {self.k}, {self.d}]] with smooth boundary conditions"


class SurfaceRoughCode(Code):
    """
    The surface code with rough boundaries on all sides, which has no logical qubits.
    """
    def __init__(self, l1, l2):
        """
        Builds the l1 x l2 rough surface code as the tensor product of two dual repetition codes.

        PARAMETERS
            l1 (int): length of the surface code
            l2 (int): width of the surface code
        """
        rep1 = RepetitionCode(l1).complex
        rep2 = RepetitionCode(l2).complex
        rep1Dual = rep1.dual()
        rep2Dual = rep2.dual()
        complex = rep1Dual.otimes(rep2Dual)
        super().__init__(complex.chain(1).dimension, 0, 0, 1, complex)

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name and parameters of the code
        """
        return f"Surface code [[{self.n}, {self.k}, {self.d}]] with rough boundary conditions"


class ToricCode(Code):
    """
    The toric code, the tensor product of two cyclic repetition codes.
    """
    def __init__(self, l1, l2):
        """
        Builds the l1 x l2 toric code.

        PARAMETERS
            l1 (int): length of the toric code
            l2 (int): width of the toric code
        """
        rep1 = RepetitionCyclicCode(l1).complex
        rep2 = RepetitionCyclicCode(l2).complex
        complex = rep1.otimes(rep2)
        super().__init__(complex.chain(1).dimension, 2, min(l1, l2), 1, complex)

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name and parameters of the code
        """
        return f"Toric code [[{self.n}, {self.k}, {self.d}]]"


class SteaneCode(Code):
    """
    The [[7, 1, 3]] Steane code, built from the self-dual Hamming code.
    """
    def __init__(self):
        """
        Builds the chain complex C_2 --H^T--> C_1 --H--> C_0 of the Hamming parity check matrix H.
        """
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

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name and parameters of the code
        """
        return f"Steane code [[{self.n}, {self.k}, {self.d}]]"


class QuantumTensorOneChain(Code):
    """
    A quantum code tensored with a chain complex of length one, with the same k and d.
    """
    def __init__(self, qCode, oChain):
        """
        Builds the tensor product of the chain complex of qCode with oChain.

        PARAMETERS
            qCode (Code): quantum error correction code
            oChain (ChainComplex): chain complex with a single chain
        """
        prod = qCode.complex.otimes(oChain)
        super().__init__(prod.chain(1).dimension, qCode.k, qCode.d, 1, prod)

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name and parameters of the code
        """
        return f"Q (x) C_0 code [[{self.n}, {self.k}, {self.d}]]"


def css_complex_from_mtx(hxPath, hzPath):
    """
    Reads the parity check matrices of a CSS code from MatrixMarket files and builds its chain complex.

    PARAMETERS
        hxPath (Path): file of the X-check matrix Hx
        hzPath (Path): file of the Z-check matrix Hz
    RETURN
        complex (ChainComplex): the chain complex C_2 --Hz^T--> C_1 --Hx--> C_0
    """
    Hx = csr_matrix(mmread(hxPath)).astype(int)
    Hz = csr_matrix(mmread(hzPath)).astype(int)
    Hx.data %= 2
    Hz.data %= 2
    Hx.eliminate_zeros()
    Hz.eliminate_zeros()
    if ((Hx @ Hz.T).data % 2).any():
        raise ValueError("Hx and Hz do not commute, so they do not define a CSS code.")

    # X- and Z-checks enter the chain complex C_2 --Hz^T--> C_1 --Hx--> C_0 symmetrically
    C0, C1, C2 = VectorSpaceF2(Hx.shape[0]), VectorSpaceF2(Hx.shape[1]), VectorSpaceF2(Hz.shape[0])
    return ChainComplex([C0, C1, C2], [VectorSpaceMorphismF2(C1, C0, Hx), VectorSpaceMorphismF2(C2, C1, Hz.transpose().tocsr())])


class QTannerCode(Code):
    """
    A quantum Tanner code of the qtanner-search database (https://aleverrier.github.io/qtanner-search/best_codes/),
    read from the parity check matrices in code/qtanner_data (see qtanner_fetch.py to download more). Its distance
    is the upper bound reported by the database.
    """
    dataDir = Path(__file__).parent / "qtanner_data"

    def __init__(self, codeId=None, track=None, n=None, k=None, d=None, group=None):
        """
        Loads a stored code, selected by codeId or by its properties, e.g. QTannerCode(n=288, k=12). If several
        codes match, the one with the largest distance bound is taken.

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
        complex = css_complex_from_mtx(folder / f"{codeId}__Hx.mtx", folder / f"{codeId}__Hz.mtx")
        self.codeId = codeId
        self.group = info["group"]
        super().__init__(complex.chain(1).dimension, int(info["k"]), int(info["d_ub"]), 1, complex)

    # lookup in the local copy of the database
    @classmethod
    def available(cls, track=None, **filters):
        """
        Lists the codes stored locally, optionally filtered.

        PARAMETERS
            track (str): only codes of this local code of the database
            filters: only codes whose index column (n, k, d_ub, group) equals the given value
        RETURN
            codes (list[dict]): one dict per code with the keys code_id, track, group, n, k, d_ub
        """
        with open(cls.dataDir / "index.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        return [r for r in rows
                if (track is None or r["track"] == str(track))
                and all(r[key] == str(value) for key, value in filters.items())]

    @classmethod
    def _lookup(cls, codeId, track, **filters):
        """
        The stored code matching codeId and the given filters with the largest distance bound.

        PARAMETERS
            codeId (str | None): identifier of the code in the database
            track (str | None): local code of the database
            filters: index columns to match, None values are ignored
        RETURN
            info (dict): the index row of the code, see available
        """
        filters = {key: value for key, value in filters.items() if value is not None}
        if codeId is not None:
            filters["code_id"] = codeId
        if not filters:
            raise ValueError("Specify codeId or some of n, k, d, group.")
        matches = cls.available(track, **filters)
        if not matches:
            raise ValueError(f"No stored qTanner code matches {filters}, see QTannerCode.available.")
        return max(matches, key=lambda r: int(r["d_ub"]))

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name, parameters and group of the code
        """
        return f"qTanner code [[{self.n}, {self.k}, <={self.d}]] ({self.group})"


class LiftedProductCode(Code):
    """
    A lifted product code of Raveendran et al., "Finite rate QLDPC-GKP coding scheme that surpasses the CSS Hamming
    bound" (Quantum 6, 767 (2022)), Tables 1 and 2, read from the parity check matrices in code/liftedproduct_data.
    Its distance is the upper bound reported in the paper.
    """
    dataDir = Path(__file__).parent / "liftedproduct_data"

    # circulant size L -> (family, file index, k, distance upper bound)
    table = {
        7: ("04", 1, 19, 10),
        9: ("04", 2, 21, 12),
        17: ("04", 3, 29, 18),
        19: ("04", 4, 31, 20),
        16: ("118", 1, 80, 12),
        21: ("118", 2, 100, 16),
        30: ("118", 3, 136, 20),
    }

    def __init__(self, L):
        """
        Loads the stored code of circulant size L.

        PARAMETERS
            L (int): circulant (lift) size, 7, 9, 17, 19 for the LP04 family and 16, 21, 30 for the LP118 family
        """
        if L not in self.table:
            raise ValueError(f"No stored lifted product code with L = {L}, available: {sorted(self.table)}.")
        family, index, k, d = self.table[L]
        prefix = f"LP_{family}_{index}"
        complex = css_complex_from_mtx(self.dataDir / f"{prefix}_hx.mtx", self.dataDir / f"{prefix}_hz.mtx")
        self.L = L
        self.family = f"LP{family}"
        super().__init__(complex.chain(1).dimension, k, d, 1, complex)

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name, parameters and family of the code
        """
        return f"Lifted product code [[{self.n}, {self.k}, <={self.d}]] ({self.family}, L={self.L})"


class ToricCodeFamily(CodeFamily):
    """
    The square toric codes at several distances.
    """
    def __init__(self, distances):
        """
        Builds the d x d toric code for every distance.

        PARAMETERS
            distances (list[int]): list of distances
        """
        codes = []
        for d in distances:
            codes.append(ToricCode(d, d))
        super().__init__(codes)

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name of the family and the parameters of its codes
        """
        return f"Code family of Toric Code {[[(code.n, code.k, code.d)] for code in self.codes]}"


class ColorCode(Code):
    """
    The 2-dimensional color code with periodic boundary conditions, built over the Laurent ring.
    """
    def __init__(self, xSize: int, ySize: int):
        """
        Builds the chain complex over the Laurent ring and reduces it to vector spaces over F2.

        PARAMETERS
            xSize (int): size of the color code in x direction, must be divisible by 3
            ySize (int): size of the color code in y direction, must be divisible by 3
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

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name of the code
        """
        return f"Color code"


class GrossCode(Code):
    """
    The [[144, 12, 12]] gross code, a bivariate bicycle code built over the Laurent ring.
    """
    def __init__(self):
        """
        Builds the chain complex of A = x^3 + y^2 + y and B = y^3 + x^2 + x over the 12 x 6 Laurent ring.
        """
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

    # representation
    def __repr__(self):
        """
        RETURN
            repr (str): name and parameters of the code
        """
        return f"Gross code [[144, 12, 12]]"
