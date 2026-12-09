import sympy
import numpy as np
from ldpc import mod2
import scipy.sparse as sp

from ..category.laurentring import LaurentRing, LaurentRingMorphism
from ..category.chaincomplex import ChainComplex, ChainMorphism
from ..category.vectorspacef2 import VectorSpaceF2, VectorSpaceMorphismF2
from .grid import Grid
from .homotopy import HomotopySectionRetraction
from ..code.codes import Code
from ..code.quantumcode import ToricCode, ColorCode, GrossCode
from ..code.classiccode import RepetitionCode, HammingCode


# quantum code tensor classical code -> homology of the quantum code tensor classical code
def qcTOc(q: Code, c: Code) -> HomotopySectionRetraction:
    """
    Homotopy section Q (x) C -> H(Q) (x) C, from the canonical retract of Q onto its homology and the identity on C.

    PARAMETERS
        q (Code): quantum code
        c (Code): classical code
    RETURN
        homSec (HomotopySectionRetraction): Q (x) C -> H(Q) (x) C
    """
    qChain = q.complex
    qHom = qChain.sdr()

    cChain = c.complex
    cId = ChainMorphism.identity(cChain)
    cZeroHom = HomotopySectionRetraction.zero(cId, cId)

    homSec = qHom.otimes(cZeroHom)

    return homSec

def fttcTOrep(distance: int, length: int):
    """
    Homotopy section from the toric code tensored with a repetition code to its homology tensored with the
    repetition code, see qcTOc.

    PARAMETERS
        distance (int): distance/lattice size of the toric code
        length (int): length of the repetition code
    RETURN
        homSec (HomotopySectionRetraction): TC (x) Rep -> H(TC) (x) Rep
    """
    tc = ToricCode(distance, distance)
    rep = RepetitionCode(length)

    return qcTOc(tc, rep)


def tchammingTOhamming(distance: int):
    """
    Homotopy section from the toric code tensored with the Hamming code to its homology tensored with the Hamming
    code, see qcTOc.

    PARAMETERS
        distance (int): distance/lattice size of the toric code
    RETURN
        homSec (HomotopySectionRetraction): TC (x) Hamming -> H(TC) (x) Hamming
    """
    tc = ToricCode(distance, distance)
    hamming = HammingCode()

    return qcTOc(tc, hamming)


# quantum code tensor classical code -> quantum code tensor homology of the classical code
def qcTOq(q: Code, c: Code) -> HomotopySectionRetraction:
    """
    Homotopy section Q (x) C -> Q (x) H(C), from the identity on Q and the canonical retract of C onto its homology.

    PARAMETERS
        q (Code): quantum code
        c (Code): classical code
    RETURN
        homSec (HomotopySectionRetraction): Q (x) C -> Q (x) H(C)
    """
    qChain = q.complex
    qId = ChainMorphism.identity(qChain)
    qZeroHom = HomotopySectionRetraction.zero(qId, qId)

    cChain = c.complex
    cHom = cChain.sdr()

    homSec = qZeroHom.otimes(cHom)

    return homSec


def fttcTOtc(distance: int, length: int):
    """
    Homotopy section from the fault complex of the toric code, TC (x) Rep^*, to the toric code, see qcTOq.

    PARAMETERS
        distance (int): distance/lattice size of the toric code
        length (int): length of the repetition code
    RETURN
        homSec (HomotopySectionRetraction): TC (x) Rep^* -> TC (x) H(Rep^*)
    """
    repT = Code.from_complex(RepetitionCode(length).complex.dual(), length)
    tc = ToricCode(distance, distance)

    return qcTOq(tc, repT)


def tchammingdualTOtc(distance: int):
    """
    Homotopy section from the toric code tensored with the dual Hamming code to the toric code, see qcTOq.

    PARAMETERS
        distance (int): distance/lattice size of the toric code
    RETURN
        homSec (HomotopySectionRetraction): TC (x) Hamming^* -> TC (x) H(Hamming^*)
    """
    tc = ToricCode(distance, distance)
    hammingT = Code.from_complex(HammingCode().complex.dual(), HammingCode().d)

    return qcTOq(tc, hammingT)


# triangular and square toric code
def tctriangleTOtcsquare(latticeSize: int):
    """
    Homotopy section from the triangular toric code to the square toric code, from the homological perturbation lemma
    applied to the grid of the triangular toric code with explicit per-position data.

    PARAMETERS
        latticeSize (int): lattice size
    RETURN
        homSec (HomotopySectionRetraction): the perturbed homotopy section
        X (Grid): grid of the triangular toric code
        Y (Grid): grid of the square toric code
    """
    latticeX = latticeSize
    latticeY = latticeX

    R = LaurentRing(2, [latticeX, latticeY], 1)
    R2 = R.oplus(R)
    zero = LaurentRing.zero()
    idR = LaurentRingMorphism.identity(R)
    idR2 = LaurentRingMorphism.identity(R2)
    x, y = sympy.symbols('x y')

    dX032 = LaurentRingMorphism(R2, R, sympy.Matrix([[1, 1]]))
    dX132 = LaurentRingMorphism(R2, R2, sympy.Matrix([[1, y], [1, x]]))
    dX222 = LaurentRingMorphism(R, R, sympy.Matrix([x+y]))
    dX131 = LaurentRingMorphism(R2, R, sympy.Matrix([[1+x, 1+y]]))

    newGridX = {
        (3, 2): [R2, dX032, dX132, 0, 0],
        (2, 2): [R, 0, 0, dX222, 0],
        (3, 1): [R2, 0, dX131, 0, 0],
        (3, 0): [R, 0, 0, 0, 0],
    }
    X = Grid(newGridX)

    dY132 = LaurentRingMorphism(R, R2, sympy.Matrix([[1+y], [1+x]]))
    dY131 = LaurentRingMorphism(R2, R, sympy.Matrix([[1+x, 1+y]])) 

    newGridY = {
        (3, 2): [R, 0, dY132, 0, 0],
        (3, 1): [R2, 0, dY131, 0, 0],
        (3, 0): [R, 0, 0, 0, 0],
    }
    Y = Grid(newGridY)

    p32 = LaurentRingMorphism(R2, R, sympy.Matrix([[1, 0]]))
    p22 = LaurentRingMorphism.zero(R, zero)
    p31 = idR2
    p30 = idR

    i32 = LaurentRingMorphism(R, R2, sympy.Matrix([[1], [1]]))
    i22 = LaurentRingMorphism.zero(zero, R)
    i31 = idR2
    i30 = idR

    h32 = LaurentRingMorphism.zero(R, zero)
    h22 = LaurentRingMorphism(R, R2, sympy.Matrix([[0], [1]]))
    h31 = LaurentRingMorphism.zero(R2, zero)
    h30 = LaurentRingMorphism.zero(R, zero)

    homSecGrid = {
        (3, 2): [p32, i32, h32],
        (2, 2): [p22, i22, h22],
        (3, 1): [p31, i31, h31],
        (3, 0): [p30, i30, h30],
    }

    sdrPert = X.apply_hpl(homSecGrid)
    homSec = sdrPert.perturbedHomotopySection

    return homSec, X, Y


def tcsquareTOtctriangle(latticeSize: int): 
    """
    Homotopy section from the square toric code to the triangular toric code, the reverse of tctriangleTOtcsquare
    with zero homotopy.

    PARAMETERS
        latticeSize (int): lattice size
    RETURN
        homSec (HomotopySectionRetraction): square -> triangular -> square
        X (Grid): grid of the square toric code
        Y (Grid): grid of the triangular toric code
    """
    homRet, Y, X = tctriangleTOtcsquare(latticeSize)

    retraction = homRet.retraction
    h0 = LaurentRingMorphism.zero(retraction.source.chain(0), retraction.source.chain(1))
    h1 = LaurentRingMorphism.zero(retraction.source.chain(1), retraction.source.chain(2))
    homSec = HomotopySectionRetraction(homRet.retraction, homRet.section, [h0, h1])

    return homSec, X, Y


# honeycomb and square toric code
def tchoneyTOtcsquare(latticeSize: int):
    """
    Homotopy section from the honeycomb toric code to the square toric code, from the homological perturbation lemma
    applied to the grid of the honeycomb toric code with explicit per-position data.

    PARAMETERS
        latticeSize (int): lattice size
    RETURN
        homSec (HomotopySectionRetraction): the perturbed homotopy section
        X (Grid): grid of the honeycomb toric code
        Y (Grid): grid of the square toric code
    """
    latticeX = latticeSize
    latticeY = latticeX

    R = LaurentRing(2, [latticeX, latticeY], 1)
    R2 = R.oplus(R)
    zero = LaurentRing.zero()
    idR = LaurentRingMorphism.identity(R)
    idR2 = LaurentRingMorphism.identity(R2)
    x, y = sympy.symbols('x y')

    dX132 = LaurentRingMorphism(R, R2, sympy.Matrix([[1+y], [1+x]]))
    dX131 = LaurentRingMorphism(R2, R2, sympy.Matrix([[1, y], [x, 1]]))
    dX232 = LaurentRingMorphism(R, R, sympy.Matrix([1+x*y]))
    dX040 = LaurentRingMorphism(R, R2, sympy.Matrix([[1], [1]]))

    newGridX = {
        (3, 2): [R, 0, dX132, dX232, 0],
        (3, 1): [R2, 0, dX131, 0, 0],
        (4, 0): [R, dX040, 0, 0, 0],
        (3, 0): [R2, 0, 0, 0, 0],
    }
    X = Grid(newGridX)

    dY132 = LaurentRingMorphism(R, R2, sympy.Matrix([[1+y], [1+x]]))
    dY131 = LaurentRingMorphism(R2, R, sympy.Matrix([[1+x, 1+y]]))

    newGridY = {
        (3, 2): [R, 0, dY132, 0, 0],
        (3, 1): [R2, 0, dY131, 0, 0],
        (3, 0): [R, 0, 0, 0, 0],
    }
    Y = Grid(newGridY)

    p32 = idR
    p31 = idR2
    p40 = LaurentRingMorphism.zero(R, zero)
    p30 = LaurentRingMorphism(R2, R, sympy.Matrix([[1, 1]]))

    i32 = idR
    i31 = idR2
    i40 = LaurentRingMorphism.zero(zero, R)
    i30 = LaurentRingMorphism(R, R2, sympy.Matrix([[1], [0]]))

    h32 = LaurentRingMorphism.zero(R, zero)
    h31 = LaurentRingMorphism.zero(R2, zero)
    h40 = LaurentRingMorphism.zero(R, zero)
    h30 = LaurentRingMorphism(R2, R, sympy.Matrix([[0, 1]]))

    homSecGrid = {
        (3, 2): [p32, i32, h32],
        (3, 1): [p31, i31, h31],
        (4, 0): [p40, i40, h40],
        (3, 0): [p30, i30, h30],
    }

    sdrPert = X.apply_hpl(homSecGrid)
    homSec = sdrPert.perturbedHomotopySection

    return homSec, X, Y


def tcsquareTOtchoney(latticeSize: int):
    """
    Homotopy section from the square toric code to the honeycomb toric code, the reverse of tchoneyTOtcsquare with
    zero homotopy.

    PARAMETERS
        latticeSize (int): lattice size
    RETURN
        homSec (HomotopySectionRetraction): square -> honeycomb -> square
        X (Grid): grid of the square toric code
        Y (Grid): grid of the honeycomb toric code
    """
    homRet, Y, X = tchoneyTOtcsquare(latticeSize)

    retraction = homRet.retraction
    h0 = LaurentRingMorphism.zero(retraction.source.chain(0), retraction.source.chain(1))
    h1 = LaurentRingMorphism.zero(retraction.source.chain(1), retraction.source.chain(2))
    homSec = HomotopySectionRetraction(homRet.retraction, homRet.section, [h0, h1])

    return homSec, X, Y


# color code -> two toric codes
def _cc_tc_ancillar_morphisms(distance: int):
    """
    The chain maps from the color code onto the blue toric code, the green toric code and an ancillar complex, whose
    dimensions add up to the color code in every degree. Shared by ccTOtc, which retracts the ancillar part away, and
    ccTOtcAux, which keeps it.

    PARAMETERS
        distance (int): distance/lattice size of the color code
    RETURN
        ccTOtcBlue (ChainMorphism): cc -> tc_blue
        ccTOtcGreen (ChainMorphism): cc -> tc_green
        ccTOtcAncillar (ChainMorphism): cc -> ancillar
        colorBlockSize (int): xBlocks * ySize, needed by ccTOtc for its homotopy
    """

    # R = F2[x^{+-}, y^{+-}]/(x^l - 1, x^m - 1)
    # R'_l = F2[x^{+-3}, (xy)^{+-1}]:  x^3 has period l/3, (xy) has period m, so dim(R'_l) = l^2/3
    
    assert distance % 3 == 0, "distance is assumed to be dividable by 3"

    unitSize = 3
    xBlocks = distance//unitSize 
    yBlocks = xBlocks
    assert yBlocks % xBlocks == 0, (
        "xBlocks must divide yBlocks: (xy) is only actually periodic with period ySize "
        "(as exponents_xy_to_uv assumes) when x^ySize = 1, i.e. when xSize | ySize."
    )
    xSize = int(unitSize * xBlocks)
    ySize = int(unitSize * yBlocks)
    blockSize = xSize * ySize 
    colorBlockSize = xBlocks * ySize

    x, y = sympy.symbols('x y')

    R = LaurentRing(2, [xSize, ySize], 1)
    R2 = LaurentRing(2, [xSize, ySize], 2)
    Rprime = LaurentRing(2, [xBlocks, ySize], 1)
    Rprime2 = LaurentRing(2, [xBlocks, ySize], 2)
    Rprime3 = LaurentRing(2, [xBlocks, ySize], 3)
    Rprime6 = LaurentRing(2, [xBlocks, ySize], 6)


    def color(a: int, b: int) -> int:
        """
        The color of the monomial x^a y^b.

        PARAMETERS
            a (int): exponent of x
            b (int): exponent of y
        RETURN
            c (int): color, 0 red, 1 green, 2 blue
        """
        return (b - a) % unitSize 

    def exponents_xy_to_uv(a: int, b: int) -> tuple[int, int, int]:
        """
        The color and the exponents of a monomial x^a y^b in the coordinates of R' = F2[x^{+-(3+c)}, (xy)^{+-}].

        PARAMETERS
            a (int): exponent of x
            b (int): exponent of y
        RETURN
            c (int): color, 0 red, 1 green, 2 blue
            p (int): exponent of (x^(3+c))^p
            q (int): exponent of (xy)^q
        """
        c = color(a, b)
        q = b % ySize
        p = ( (a - b + c) // unitSize ) % xBlocks
        return c, p, q

    def exponents_uv_to_xy(c: int, p: int, q: int) -> tuple[int, int]:
        """
        The exponents of x and y of a monomial given by its color and its exponents in R', inverting exponents_xy_to_uv.

        PARAMETERS
            c (int): color
            p (int): u exponent
            q (int): v exponent
        RETURN
            a (int): x exponent
            b (int): y exponent
        """
        return (unitSize * p - c + q) % xSize, q % ySize

    def projection_color() -> np.ndarray:
        """
        The permutation R_l -> R'_l (+) x R'_l (+) x^2 R'_l sorting the monomials by color, for l divisible by 3.

        RETURN
            p (np.ndarray): permutation matrix
        """
        projection = np.zeros((blockSize, blockSize), dtype=np.uint8)
        for a in range(xSize):
            for b in range(ySize):
                c, p, q = exponents_xy_to_uv(a, b)
                projection[c * colorBlockSize + p * ySize + q, a * ySize + b] = 1
        return projection

    def get_monomial_exponents(monom) -> tuple[int, int]:
        """
        The exponents of a sympy monomial x^a y^b.

        PARAMETERS
            monom (sympy.Expr): monomial x^a * y^b
        RETURN
            powers (tuple[int, int]): x exponent, y exponent
        """
        powers = monom.as_powers_dict()
        return int(powers.get(x, 0)), int(powers.get(y, 0))

    def sum_xy_to_uv(expr: sympy.Expr) -> sympy.Expr:
        """
        Rewrites a Laurent polynomial in x, y whose terms all have color 0 as a polynomial in the generators of R', applying
        exponents_xy_to_uv term by term.

        PARAMETERS
            expr (sympy.Expr): Laurent polynomial in the ambient x, y
        RETURN
            native (sympy.Expr): the same polynomial in the x, y of R'
        """
        result = 0
        for term in sympy.Add.make_args(sympy.expand(expr)):
            coeff, monom = term.as_coeff_Mul()
            a, b = get_monomial_exponents(monom)
            c, p, q = exponents_xy_to_uv(a, b)
            if c != 0:
                raise ValueError(f"{term} is not an element of R'_l (color {c}).")
            result += coeff * x**p * y**q
        return result

    def Rprime_module_morphism_vectorspacesf2(matrix: sympy.Matrix, targetColors: list[int], sourceColors: list[int]) -> np.ndarray:
        """
        Expands a matrix of monomials between color blocks into the 0/1 matrix acting on the (color, p, q) coordinates, for
        l divisible by 3.

        PARAMETERS
            matrix (sympy.Matrix): monomials in x, y
            targetColors (list[int]): color of every row
            sourceColors (list[int]): color of every column
        RETURN
            matrix (np.ndarray): the matrix over F2
        """
        rows, cols = matrix.shape
        RprimeMorphism = np.zeros((rows * colorBlockSize, cols * colorBlockSize), dtype=np.uint8)
        for r in range(rows):
            for c in range(cols):
                entry = matrix[r, c]
                if entry == 0:
                    continue
                a, b = get_monomial_exponents(entry)
                for p in range(xBlocks):
                    for q in range(ySize):
                        a0, b0 = exponents_uv_to_xy(sourceColors[c], p, q)
                        a1, b1 = (a0 + a) % xSize, (b0 + b) % ySize
                        targetColor, p1, q1 = exponents_xy_to_uv(a1, b1)
                        if targetColor != targetColors[r]:
                            continue
                        RprimeMorphism[r * colorBlockSize + p1 * ySize + q1, c * colorBlockSize + p * ySize + q] = 1
        return RprimeMorphism

    def rotate_vectorspacef2(aMaps: list[int], bMaps: list[int]):
        """
        The map from R' to the square toric code, substituting x^a = z^p w^q and y^b = z^p w^q.

        PARAMETERS
            aMaps (list[int]): p, q exponents of x
            bMaps (list[int]): p, q exponents of y
        RETURN
            matrix (np.ndarray): the map over F2
        """
        cols = xBlocks * ySize 
        rows = cols

        matrix = np.zeros((rows, cols), dtype=np.uint8)
        for c in range(cols):
            a, b = c // ySize, c % ySize
            p = (a * aMaps[0] + b * bMaps[0]) % xBlocks
            q = (a * aMaps[1] + b * bMaps[1]) % ySize
            matrix[p * ySize + q, c] = 1

        return matrix

    # color code
    dCC2 = LaurentRingMorphism(R, R2, sympy.Matrix([
        [1 + x**-1 + y**-1],
        [x**-1 + y**-1*x**-1 + y**-1]
    ]))
    dCC1 = LaurentRingMorphism(R2, R, sympy.Matrix([
        [1 + x + y, x + y + x*y]
    ]))
    ccLaur = ChainComplex([R, R2, R], [dCC1, dCC2])
    cc = ccLaur.vectorspacesf2()

    # color code, decomposed per-degree into R'_l (+) x R'_l (+) x^2 R'_l
    d2 = sympy.Matrix([
        [1, y**-1, x**-1],
        [x**-1, 1, y**-1],
        [y**-1, x**-1, 1],
        [x**-1*y**-1, y**-1, x**-1],
        [x**-1, x**-1*y**-1, y**-1],
        [y**-1, x**-1, x**-1*y**-1]
    ])
    d1 = sympy.Matrix([
        [1, x, y, x*y, x, y],
        [y, 1, x, y, x*y, x],
        [x, y, 1, x, y, x*y]
    ])
    colors3 = [0, 1, 2]
    colors6 = [0, 1, 2, 0, 1, 2]

    ccColor = ChainComplex([
        Rprime3.vectorspacesf2(), Rprime6.vectorspacesf2(), Rprime3.vectorspacesf2()
    ], [
        VectorSpaceMorphismF2(Rprime6.vectorspacesf2(), Rprime3.vectorspacesf2(),
                               Rprime_module_morphism_vectorspacesf2(d1, sourceColors=[0, 1, 2, 0, 1, 2], targetColors=[0, 1, 2])),
        VectorSpaceMorphismF2(Rprime3.vectorspacesf2(), Rprime6.vectorspacesf2(),
                               Rprime_module_morphism_vectorspacesf2(d2, sourceColors=[0, 1, 2], targetColors=[0, 1, 2, 0, 1, 2])),
    ])

    # projection onto color code as 
    P = projection_color()
    P2 = np.block([[P, np.zeros_like(P)], [np.zeros_like(P), P]])

    # chain morphism from
    ccTOccColor = ChainMorphism(cc, ccColor, [
        VectorSpaceMorphismF2(cc.chain(0), ccColor.chain(0), P),
        VectorSpaceMorphismF2(cc.chain(1), ccColor.chain(1), P2),
        VectorSpaceMorphismF2(cc.chain(2), ccColor.chain(2), P),
    ])

    # deformed blue toric code
    d2TCDefBlue = LaurentRingMorphism(Rprime, Rprime2, sympy.Matrix([
        [sum_xy_to_uv(1 + x**-2 * y)],
        [sum_xy_to_uv(1 + x**-1 * y**2)]
    ]))
    d1TCDefBlue = LaurentRingMorphism(Rprime2, Rprime, sympy.Matrix([
        [sum_xy_to_uv(1 + x**-1 * y**2), sum_xy_to_uv(1 + x**-2 * y)]
    ]))
    tcDefBlue = ChainComplex([Rprime, Rprime2, Rprime], [d1TCDefBlue, d2TCDefBlue]).vectorspacesf2()

    # deformed green toric code
    d2TCDefGreen = LaurentRingMorphism(Rprime, Rprime2, sympy.Matrix([
        [sum_xy_to_uv(1 + x**2 * y**-1)],
        [sum_xy_to_uv(1 + x * y**-2)]
    ]))
    d1TCDefGreen = LaurentRingMorphism(Rprime2, Rprime, sympy.Matrix([
        [sum_xy_to_uv(1 + x * y**-2), sum_xy_to_uv(1 + x**2 * y**-1)]
    ]))
    tcDefGreen = ChainComplex([Rprime, Rprime2, Rprime], [d1TCDefGreen, d2TCDefGreen]).vectorspacesf2()

    # deformed red ancillar system
    d2Ancillar = LaurentRingMorphism(Rprime, Rprime2, sympy.Matrix([
        [1],
        [0]
    ]))
    d1Ancillar = LaurentRingMorphism(Rprime2, Rprime, sympy.Matrix([
        [0, 1]
    ]))
    ancillar = ChainComplex([Rprime, Rprime2, Rprime], [d1Ancillar, d2Ancillar]).vectorspacesf2()

    # color shifts 
    shift2 = sympy.Matrix([
        [1, 0, 0], 
        [0, x**-1 * y, 0], 
        [0, 0, x * y**-1]
    ])
    shift1 = sympy.Matrix([
        [0, 0, 0, 0, x, 0],
        [1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, y], 
        [0, 0, y, 0, 0, 0], 
        [0, 0, 0, x*y, 0, 0], 
        [0, x, 0, 0, 0, 0]
    ])
    shift0 = sympy.Matrix([
        [1, 0, 0], 
        [0, x**-1 * y, 0], 
        [0, 0, x * y**-1]
    ])

    # color projections blue
    p2Blue = sympy.Matrix([
        [0, 0, 1]
    ]) 
    p1Blue = sympy.Matrix([
        [1, 1, 0, 0, 0, 0], 
        [0, 0, 0, 0, 1, 1]
    ])
    p0Blue = sympy.Matrix([
        [1, 1, 0]
    ])

    # color projections green
    p2Green = sympy.Matrix([
        [0, 1, 0]
    ])
    p1Green = sympy.Matrix([
        [0, 0, 0, 1, 1, 0],
        [0, 1, 1, 0, 0, 0]
    ])
    p0Green = sympy.Matrix([
        [1, 0, 1]
    ])

    # color projections red
    p2Red = sympy.Matrix([
        [1, 1, 1]
    ])
    p1Red = sympy.Matrix([
        [1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 1]
    ])
    p0Red = sympy.Matrix([
        [1, 0, 0]
    ])

    # chain morphism
    ccColorTOtcBlue = ChainMorphism(ccColor, tcDefBlue, [
        VectorSpaceMorphismF2(ccColor.chain(0), tcDefBlue.chain(0),
            Rprime_module_morphism_vectorspacesf2(p0Blue@shift0, targetColors=[0], sourceColors=[0, 1, 2])),
        VectorSpaceMorphismF2(ccColor.chain(1), tcDefBlue.chain(1),
            Rprime_module_morphism_vectorspacesf2(p1Blue@shift1, targetColors=[0, 0], sourceColors=[0, 1, 2, 0, 1, 2])),
        VectorSpaceMorphismF2(ccColor.chain(2), tcDefBlue.chain(2),
            Rprime_module_morphism_vectorspacesf2(p2Blue@shift2, targetColors=[0], sourceColors=[0, 1, 2])),
    ])

    ccColorTOtcGreen = ChainMorphism(ccColor, tcDefGreen, [
        VectorSpaceMorphismF2(ccColor.chain(0), tcDefGreen.chain(0),
            Rprime_module_morphism_vectorspacesf2(p0Green@shift0, targetColors=[0], sourceColors=[0, 1, 2])),
        VectorSpaceMorphismF2(ccColor.chain(1), tcDefGreen.chain(1),
            Rprime_module_morphism_vectorspacesf2(p1Green@shift1, targetColors=[0, 0], sourceColors=[0, 1, 2, 0, 1, 2])),
        VectorSpaceMorphismF2(ccColor.chain(2), tcDefGreen.chain(2),
            Rprime_module_morphism_vectorspacesf2(p2Green@shift2, targetColors=[0], sourceColors=[0, 1, 2])),
    ])

    ccColorTOancillar = ChainMorphism(ccColor, ancillar, [
        VectorSpaceMorphismF2(ccColor.chain(0), ancillar.chain(0),
            Rprime_module_morphism_vectorspacesf2(p0Red@shift0, targetColors=[0], sourceColors=[0, 1, 2])),
        VectorSpaceMorphismF2(ccColor.chain(1), ancillar.chain(1),
            Rprime_module_morphism_vectorspacesf2(p1Red@shift1, targetColors=[0, 0], sourceColors=[0, 1, 2, 0, 1, 2])),
        VectorSpaceMorphismF2(ccColor.chain(2), ancillar.chain(2),
            Rprime_module_morphism_vectorspacesf2(p2Red@shift2, targetColors=[0], sourceColors=[0, 1, 2])),
    ])

    ccTOtcBlue = ccColorTOtcBlue.times(ccTOccColor)
    ccTOtcGreen = ccColorTOtcGreen.times(ccTOccColor)
    ccTOtcAncillar = ccColorTOancillar.times(ccTOccColor)

    return ccTOtcBlue, ccTOtcGreen, ccTOtcAncillar, colorBlockSize


def ccTOtc(distance: int):
    """
    Homotopy section from the color code to two copies of the toric code (blue and green), retracting the ancillar part
    of _cc_tc_ancillar_morphisms away.

    PARAMETERS
        distance (int): distance/lattice size of the color code
    RETURN
        ccTOtcHom (HomotopySectionRetraction): homotopy section cc -> tc (+) tc -> cc
        ccTOtcBlue (ChainMorphism): cc -> tc_blue
        ccTOtcGreen (ChainMorphism): cc -> tc_green
    """
    ccTOtcBlue, ccTOtcGreen, ccTOtcAncillar, colorBlockSize = _cc_tc_ancillar_morphisms(distance)

    ccTOtc = ChainMorphism(
        ccTOtcBlue.source, ccTOtcBlue.target.oplus(ccTOtcGreen.target),
        [
            VectorSpaceMorphismF2(
                ccTOtcBlue.source.chain(0),
                ccTOtcBlue.target.chain(0).oplus(ccTOtcGreen.target.chain(0)),
                sp.vstack([
                    ccTOtcBlue.morphism(0).morphism,
                    ccTOtcGreen.morphism(0).morphism
                ], format="csr")
            ),
            VectorSpaceMorphismF2(
                ccTOtcBlue.source.chain(1),
                ccTOtcBlue.target.chain(1).oplus(ccTOtcGreen.target.chain(1)),
                sp.vstack([
                    ccTOtcBlue.morphism(1).morphism,
                    ccTOtcGreen.morphism(1).morphism
                ], format="csr")
            ),
            VectorSpaceMorphismF2(
                ccTOtcBlue.source.chain(2),
                ccTOtcBlue.target.chain(2).oplus(ccTOtcGreen.target.chain(2)),
                sp.vstack([
                    ccTOtcBlue.morphism(2).morphism,
                    ccTOtcGreen.morphism(2).morphism
                ], format="csr")
            )
        ]
    )

    def split_inverse(degree):
        """
        Inverts the stacked blue, green and ancillar maps in a degree, which is square, and splits the inverse into its
        columns per summand.

        PARAMETERS
            degree (int): the degree
        RETURN
            blue, green, ancillar (csr_matrix): the columns of the inverse belonging to each summand
        """
        blueDim = ccTOtcBlue.target.chain(degree).dimension
        greenDim = ccTOtcGreen.target.chain(degree).dimension
        stacked = sp.vstack((
            ccTOtcBlue.morphism(degree).morphism,
            ccTOtcGreen.morphism(degree).morphism,
            ccTOtcAncillar.morphism(degree).morphism
        ), format="csr")
        inv = mod2.inverse(stacked)
        return inv[:, :blueDim], inv[:, blueDim:blueDim + greenDim], inv[:, blueDim + greenDim:]

    tcTOcc0Blue, tcTOcc0Green, tcTOcc0ancillar = split_inverse(0)
    tcTOcc1Blue, tcTOcc1Green, tcTOcc1ancillar = split_inverse(1)
    tcTOcc2Blue, tcTOcc2Green, tcTOcc2ancillar = split_inverse(2)

    tcTOcc = ChainMorphism(
        ccTOtcBlue.target.oplus(ccTOtcGreen.target),
        ccTOtcBlue.source,
        [
            VectorSpaceMorphismF2(
                ccTOtcBlue.target.chain(0).oplus(ccTOtcGreen.target.chain(0)),
                ccTOtcBlue.source.chain(0),
                np.hstack((tcTOcc0Blue, tcTOcc0Green))
            ),
            VectorSpaceMorphismF2(
                ccTOtcBlue.target.chain(1).oplus(ccTOtcGreen.target.chain(1)),
                ccTOtcBlue.source.chain(1),
                np.hstack((tcTOcc1Blue, tcTOcc1Green))
            ),
            VectorSpaceMorphismF2(
                ccTOtcBlue.target.chain(2).oplus(ccTOtcGreen.target.chain(2)),
                ccTOtcBlue.source.chain(2),
                np.hstack((tcTOcc2Blue, tcTOcc2Green))
            )
        ]
    )

    # splitting maps of the ancillar complex Rprime -[1;0]-> Rprime2 -[0,1]-> Rprime, expanded to
    # act on the full colorBlockSize-fold multiplicity: q embeds as the 2nd component (complement
    # of d2Ancillar's 1st-component embedding), p reads off the 1st component (complement of
    # d1Ancillar's 2nd-component read-off).
    q = np.kron([[0], [1]], np.eye(colorBlockSize, dtype=int))
    p = np.kron([[1, 0]], np.eye(colorBlockSize, dtype=int))

    h0 = VectorSpaceMorphismF2(
        ccTOtcAncillar.source.chain(0),
        ccTOtcAncillar.source.chain(1),
        tcTOcc1ancillar @ q @ ccTOtcAncillar.morphism(0).morphism
    )
    h1 = VectorSpaceMorphismF2(
        ccTOtcAncillar.source.chain(1),
        ccTOtcAncillar.source.chain(2),
        tcTOcc2ancillar @ p @ ccTOtcAncillar.morphism(1).morphism
    )

    ccTOtcHom = HomotopySectionRetraction(ccTOtc, tcTOcc, [h0, h1])

    return ccTOtcHom, ccTOtcBlue, ccTOtcGreen


def ccTOtcAux(distance: int):
    """
    The chain isomorphism cc ~= tc_blue (+) tc_green (+) ancillar in both directions. Unlike ccTOtc, the ancillar part
    is kept, so the stacked map is square and invertible.

    PARAMETERS
        distance (int): distance/lattice size of the color code
    RETURN
        f (ChainMorphism): cc -> tc_blue (+) tc_green (+) ancillar
        fInv (ChainMorphism): tc_blue (+) tc_green (+) ancillar -> cc, the inverse of f
    """
    ccTOtcBlue, ccTOtcGreen, ccTOtcAncillar, _ = _cc_tc_ancillar_morphisms(distance)

    cc = ccTOtcBlue.source
    target = ccTOtcBlue.target.oplus(ccTOtcGreen.target).oplus(ccTOtcAncillar.target)
    length = len(cc.chains)

    fMorphisms = []
    fInvMorphisms = []
    for degree in range(length):
        stacked = sp.vstack((
            ccTOtcBlue.morphism(degree).morphism,
            ccTOtcGreen.morphism(degree).morphism,
            ccTOtcAncillar.morphism(degree).morphism
        ), format="csr")
        inv = mod2.inverse(stacked)
        fMorphisms.append(VectorSpaceMorphismF2(cc.chain(degree), target.chain(degree), stacked))
        fInvMorphisms.append(VectorSpaceMorphismF2(target.chain(degree), cc.chain(degree), inv))

    f = ChainMorphism(cc, target, fMorphisms)
    fInv = ChainMorphism(target, cc, fInvMorphisms)

    return f, fInv


# fault complex for stability experiment of the color code -> fault complexes of two toric codes
def ftccTOfttc(distance: int):
    """
    Homotopy section from the fault complex of the color code to the fault complexes of two toric codes, the tensor
    product of ccTOtc with the identity on the repetition code.

    PARAMETERS
        distance (int): lattice size of the color code/toric code, half the length of the repetition code
    RETURN
        homSec (HomotopySectionRetraction): homotopy section between the fault complexes
        ftccTOfttcBlue (ChainMorphism): projection onto the first toric code fault complex
        ftccTOfttcGreen (ChainMorphism): projection onto the second toric code fault complex
    """
    rep = RepetitionCode(2 * distance).complex
    repId = ChainMorphism.identity(rep)
    repHom = HomotopySectionRetraction.zero(repId, repId)

    ccTOtcHomSec, ccTOtcBlue, ccTOtcGreen = ccTOtc(distance)

    homSec = ccTOtcHomSec.otimes(repHom)
    ftccTOfttcBlue = ccTOtcBlue.otimes(repId)
    ftccTOfttcGreen = ccTOtcGreen.otimes(repId)

    return homSec, ftccTOfttcBlue, ftccTOfttcGreen


# fault complex for a memory experiment of the color code -> fault complexes of two toric codes
def memftccTOfttc(distance: int, length: int = None):
    """
    Homotopy section from the fault complex for a memory experiment of the color code to the fault 
    complexes of two toric codes, the tensor product of ccTOtc with the identity on the dual repetition code.

    PARAMETERS
        distance (int): lattice size of the color code/toric code
        length (int): length of the repetition code, defaults to distance
    RETURN
        homSec (HomotopySectionRetraction): homotopy section between the fault complexes
        ftccTOfttcBlue (ChainMorphism): projection onto the first toric code fault complex
        ftccTOfttcGreen (ChainMorphism): projection onto the second toric code fault complex
    """
    if length is None:
        length = distance
    rep = RepetitionCode(length).complex
    repTId = ChainMorphism.identity(rep).dual()
    repTHom = HomotopySectionRetraction.zero(repTId, repTId)

    ccTOtcHomSec, ccTOtcBlue, ccTOtcGreen = ccTOtc(distance)

    homSec = ccTOtcHomSec.otimes(repTHom)
    memftccTOfttcBlue = ccTOtcBlue.otimes(repTId)
    memftccTOfttcGreen = ccTOtcGreen.otimes(repTId)

    return homSec, memftccTOfttcBlue, memftccTOfttcGreen


# mapping cones as grids
def build_mapping_cone_grid(f: ChainMorphism):
    """
    Embeds the mapping cone of f into a grid of height 3.

    PARAMETERS
        f (ChainMorphism): chain map from an auxiliary system
    RETURN
        X (Grid): grid of the mapping cone
    """
    A = f.source
    Q = f.target

    grid = {
        (2, 3): [Q.chain(2), 0, Q.differential(1), 0, 0], 
        (2, 2): [Q.chain(1), 0, Q.differential(0), 0, 0], 
        (2, 1): [Q.chain(0), 0, 0, 0, 0], 
        (3, 2): [A.chain(1), f.morphism(1), A.differential(0), 0, 0], 
        (3, 1): [A.chain(0), f.morphism(0), 0, 0, 0]
    }

    if len(Q.chains) == 4 and Q.chain(0).dimension == 0:
        grid = {
            (2, 3): [Q.chain(3), 0, Q.differential(2), 0, 0],
            (2, 2): [Q.chain(2), 0, Q.differential(1), 0, 0],
            (2, 1): [Q.chain(1), 0, Q.differential(0), 0, 0],
            (2, 0): [Q.chain(0), 0, 0, 0, 0],
            (3, 2): [A.chain(2), f.morphism(2), A.differential(1), 0, 0], 
            (3, 1): [A.chain(1), f.morphism(1), A.differential(0), 0, 0], 
            (3, 0): [A.chain(0), f.morphism(0), 0, 0, 0], 
        }

    return Grid(grid)


# Ide's homological measurement of the toric code
def hom_measurement(q: ChainComplex, logOp: np.ndarray = None) -> ChainMorphism:
    """
    The attaching chain map of Ide's homological measurement of a logical operator L, from the auxiliary system A to Q.

    PARAMETERS
        q (ChainComplex): quantum code complex
        logOp (np.ndarray | None): representative of the logical operator, shape (dim(q.chain(1)),), the first basis
            vector of homology_inclusion(1) if None
    RETURN
        f (ChainMorphism): A -> Q
    """
    pcm = q.differential(0).morphism.toarray()

    if logOp is None:
        logOp = q.homology_inclusion(1).morphism.transpose().toarray()[0]
    dimA1 = len(np.nonzero(logOp)[0])
    suppLogOp = np.nonzero(logOp)[0]

    imageLogOp = pcm @ logOp
    assert not (imageLogOp % 2).any(), "logOp must commute with all checks (even overlaps)"
    dimA0 = len(np.nonzero(imageLogOp)[0])
    suppImageLogOp = np.nonzero(imageLogOp)[0]

    A0 = VectorSpaceF2(dimA0)
    A1 = VectorSpaceF2(dimA1)
    pcmRes = pcm[np.ix_(suppImageLogOp, suppLogOp)]

    A = ChainComplex([A0, A1], [VectorSpaceMorphismF2(A1, A0, pcmRes)])

    f0 = VectorSpaceMorphismF2(A0, q.chain(0), np.eye(q.chain(0).dimension)[:, suppImageLogOp])
    f1 = VectorSpaceMorphismF2(A1, q.chain(1), np.eye(q.chain(1).dimension)[:, suppLogOp])
    f = ChainMorphism(A, q, [f0, f1])

    return f


def hom_measurement_gauged(q: ChainComplex, logOp: np.ndarray = None) -> ChainMorphism:
    """
    The attaching chain map of Williamoon's protocol to measure logical operator L, from the auxiliary system A to Q.

    PARAMETERS
        q (ChainComplex): quantum code complex
        logOp (np.ndarray | None): representative of the logical operator, shape (dim(q.chain(1)),), the first basis
            vector of homology_inclusion(1) if None
    RETURN
        f (ChainMorphism): A -> Q
    """
    pcm = q.differential(0).morphism.toarray()

    if logOp is None:
        logOp = q.homology_inclusion(1).morphism.transpose().toarray()[0]
    dimA1 = len(np.nonzero(logOp)[0])
    suppLogOp = np.nonzero(logOp)[0]

    imageLogOp = pcm @ logOp
    assert not (imageLogOp % 2).any(), "logOp must commute with all checks (even overlaps)"
    dimA0 = len(np.nonzero(imageLogOp)[0])
    suppImageLogOp = np.nonzero(imageLogOp)[0]
    pcmRes = pcm[np.ix_(suppImageLogOp, suppLogOp)]
    flux = mod2.kernel(pcmRes.transpose()).toarray()
    dimAm1 = flux.shape[0]

    A0 = VectorSpaceF2(dimA0)
    A1 = VectorSpaceF2(dimA1)
    Am1 = VectorSpaceF2(dimAm1)

    A = ChainComplex([Am1, A0, A1], [VectorSpaceMorphismF2(A0, Am1, flux), VectorSpaceMorphismF2(A1, A0, pcmRes)])
    qShifted = q.shift(1)

    fm1 = VectorSpaceMorphismF2.zero(source=Am1)
    f0 = VectorSpaceMorphismF2(A0, q.chain(0), np.eye(q.chain(0).dimension)[:, suppImageLogOp])
    f1 = VectorSpaceMorphismF2(A1, q.chain(1), np.eye(q.chain(1).dimension)[:, suppLogOp])
    f = ChainMorphism(A, qShifted, [fm1, f0, f1])

    return f


def mcTOcoker(distance: int):
    """
    Homotopy section from the mapping cone of the measurement of a toric code logical to its cokernel.

    PARAMETERS
        distance (int): distance of the toric code
    RETURN
        homSec (HomotopySectionRetraction): mapping cone -> cokernel
        X (Grid): grid of the mapping cone
    """
    tc = ToricCode(distance, distance).complex
    f = hom_measurement(tc)

    assert mod2.kernel(f.morphism(0).morphism).shape[0] == 0 and mod2.kernel(f.morphism(1).morphism).shape[0] == 0, "f is assumed to be injective"

    X = build_mapping_cone_grid(f)
    
    sdrPert = X.apply_hpl()
    homSec = sdrPert.perturbedHomotopySection 

    return homSec, X


# Ide's homological measurement of the color code and the gross code
def color_logical_horizontal(xSize: int, ySize: int):
    """
    The irreducible X-type logical X(L, R) of the color code winding around the x-direction, with L = sum_n x^(3n)
    (1 + x^2) and R = sum_n x^(3n) (1 + x), of weight 4 xSize / 3.

    PARAMETERS
        xSize (int): size of the color code in x-direction, divisible by 3
        ySize (int): size of the color code in y-direction, divisible by 3
    RETURN
        logOp (np.ndarray): shape (2 * xSize * ySize,), monomial x^a y^b has index a * ySize + b
    """
    assert xSize % 3 == 0, "xSize not a multiple of 3."
    assert ySize % 3 == 0, "ySize not a multiple of 3."

    xN = xSize // 3

    x, y = sympy.symbols('x y')

    l = 1 + x**2
    r = 1 + x

    L = sympy.Integer(0)
    R = sympy.Integer(0)
    for n in range(xN):
        L += x**(3*n) * l
        R += x**(3*n) * r

    def poly_to_vectorspacef2(poly) -> np.ndarray:
        """
        The coefficient vector of a polynomial in x, y over F2, with x^a y^b at index a * ySize + b.

        PARAMETERS
            poly (sympy.Expr): the polynomial
        RETURN
            vec (np.ndarray): shape (xSize * ySize,)
        """
        vec = np.zeros(xSize * ySize, dtype=np.uint8)
        for term in sympy.Add.make_args(sympy.expand(poly)):
            coeff, monom = term.as_coeff_Mul()
            powers = monom.as_powers_dict()
            a = int(powers.get(x, 0)) % xSize
            b = int(powers.get(y, 0)) % ySize
            vec[a * ySize + b] ^= int(coeff) % 2
        return vec

    return np.concatenate([poly_to_vectorspacef2(L), poly_to_vectorspacef2(R)])


def ccConeTOccCoker(distance: int): 
    """
    Homotopy section from the mapping cone of the measurement of a color code logical, cone(f: A -> cc), to the cokernel
    coker(f: A -> cc). 

    PARAMETERS
        distance (int): distance of the color code
    RETURNS
        homSec (HomotopySectionRetraction): cone(f) -> coker(f)
        X (Grid): grid of the mapping cone
    """
    cc = ColorCode(distance, distance).complex
    logOp = color_logical_horizontal(distance, distance)
    f = hom_measurement(cc, logOp)

    assert mod2.kernel(f.morphism(0).morphism).shape[0] == 0 and mod2.kernel(f.morphism(1).morphism).shape[0] == 0, "f is assumed to be injective"
    
    X = build_mapping_cone_grid(f)
    
    sdrPert = X.apply_hpl()
    homSec = sdrPert.perturbedHomotopySection 

    return homSec, X


def ccConeTOtcNoAuxCone(distance: int):
    """
    Homotopy section from the mapping cone of the measurement of a color code logical, cone(f: A -> cc), to the mapping
    cone on the two toric codes, cone(g f: A -> tc (+) tc), with g from ccTOtc.

    PARAMETERS
        distance (int): distance of the color code
    RETURN
        homSec (HomotopySectionRetraction): cone(f) -> cone(g f) -> cone(f)
        f (ChainMorphism): A -> cc, the measurement
        g (ChainMorphism): cc -> tc (+) tc
    """
    # read in data
    homSecCCtoTC, _, _ = ccTOtc(distance)
    cc = homSecCCtoTC.section.source
    tc = homSecCCtoTC.section.target
    g = homSecCCtoTC.section
    gPrime = homSecCCtoTC.retraction
    homotopy = homSecCCtoTC.homotopy

    def homotopyAt(k):
        """
        The homotopy of ccTOtc in degree k, zero outside its degrees.

        PARAMETERS
            k (int): degree
        RETURN
            h (VectorSpaceMorphismF2): cc_k -> cc_{k+1}
        """
        if 0 <= k < len(homotopy):
            return homotopy[k]
        return VectorSpaceMorphismF2.zero(cc.chain(k), cc.chain(k + 1))

    logOp = color_logical_horizontal(distance, distance)
    f = hom_measurement(cc, logOp)
    A = f.source
    gf = g.times(f)

    # cone(f) and cone(g.f): cone(h)_i = h.target_i (+) h.source_{i-1}
    coneF = f.cone()
    coneGF = gf.cone()
    length = max(len(coneF.chains), len(coneGF.chains))

    # section = u = [[g, 0], [0, id_A]]: cone(f) -> cone(g.f)
    sectionList = [
        VectorSpaceMorphismF2._block_morphism(
            [cc.chain(i), A.chain(i - 1)], [tc.chain(i), A.chain(i - 1)],
            {(0, 0): g.morphism(i), (1, 1): VectorSpaceMorphismF2.identity(A.chain(i - 1))},
        )
        for i in range(length)
    ]
    section = ChainMorphism(coneF, coneGF, sectionList)

    # retraction = w.v = [[g', h.f], [0, id_A]]: cone(g.f) -> cone(f) 
    retractionList = [
        VectorSpaceMorphismF2._block_morphism(
            [tc.chain(i), A.chain(i - 1)], [cc.chain(i), A.chain(i - 1)],
            {
                (0, 0): gPrime.morphism(i),
                (0, 1): homotopyAt(i - 1).times(f.morphism(i - 1)),
                (1, 1): VectorSpaceMorphismF2.identity(A.chain(i - 1)),
            },
        )
        for i in range(length)
    ]
    retraction = ChainMorphism(coneGF, coneF, retractionList)

    # Homotopy = H = [[h, 0], [0, 0]]: cone(f) -> cone(f)[1], witnessing cone(f) ~ cone(g.f)
    Homotopy = [
        VectorSpaceMorphismF2._block_morphism(
            [cc.chain(i), A.chain(i - 1)], [cc.chain(i + 1), A.chain(i)],
            {(0, 0): homotopyAt(i)},
        )
        for i in range(len(coneF.chains) - 1)
    ]

    homSec = HomotopySectionRetraction(section, retraction, Homotopy)

    return homSec, f, g


def ccConeTOtcNoAuxCoker(distance: int):
    """
    Homotopy section from the mapping cone of the measurement of a color code logical, cone(f: A -> cc), to the cokernel
    of g f: A -> tc (+) tc. Composes ccConeTOtcNoAuxCone, cone(f) -> cone(g f), with the homological perturbation lemma
    on the grid of cone(g f), cone(g f) -> coker(g f).

    PARAMETERS
        distance (int): distance of the color code
    RETURN
        homSec (HomotopySectionRetraction): cone(A -> cc) -> coker(A -> cc -> tc (+) tc)
        X (Grid): grid of the mapping cone of g f
    """
    # cone(f) -> cone(g.f)
    coneHomSec, f, g = ccConeTOtcNoAuxCone(distance)
    gf = g.times(f)

    assert mod2.kernel(gf.morphism(0).morphism).shape[0] == 0 and mod2.kernel(gf.morphism(1).morphism).shape[0] == 0, "g.f is assumed to be injective"

    # cone(g.f) -> coker(g.f)
    X = build_mapping_cone_grid(gf)
    sdrPert = X.apply_hpl()
    cokerHomSec = sdrPert.perturbedHomotopySection

    homSec = coneHomSec.compose(cokerHomSec)

    return homSec, X


def ccConeTOtcAuxCone(distance: int):
    """
    Homotopy section from the mapping cone of the measurement of a color code logical, cone(f: A -> cc), to the mapping
    cone on the two toric codes and the ancillar complex, cone(g f: A -> tc (+) tc (+) aux), with g from ccTOtcAux.
    Since g is an isomorphism, so is [[g, 0], [0, id_A]], and the homotopy is zero.

    PARAMETERS
        distance (int): distance of the color code
    RETURN
        homSec (HomotopySectionRetraction): cone(f) -> cone(g f) -> cone(f) with zero homotopy
        f (ChainMorphism): A -> cc, the measurement
        g (ChainMorphism): cc -> tc (+) tc (+) aux
    """
    # read in data
    g, gInv = ccTOtcAux(distance)
    cc = g.source
    tc = g.target

    logOp = color_logical_horizontal(distance, distance)
    f = hom_measurement(cc, logOp)
    A = f.source
    gf = g.times(f)

    # cone(f) and cone(g.f): cone(h)_i = h.target_i (+) h.source_{i-1}
    coneF = f.cone()
    coneGF = gf.cone()
    length = max(len(coneF.chains), len(coneGF.chains))

    # section = [[g, 0], [0, id_A]]: cone(f) -> cone(g.f)
    sectionList = [
        VectorSpaceMorphismF2._block_morphism(
            [cc.chain(i), A.chain(i - 1)], [tc.chain(i), A.chain(i - 1)],
            {(0, 0): g.morphism(i), (1, 1): VectorSpaceMorphismF2.identity(A.chain(i - 1))},
        )
        for i in range(length)
    ]
    section = ChainMorphism(coneF, coneGF, sectionList)

    # retraction = [[g^-1, 0], [0, id_A]]: cone(g.f) -> cone(f), a chain map since g^-1 . g.f = f
    retractionList = [
        VectorSpaceMorphismF2._block_morphism(
            [tc.chain(i), A.chain(i - 1)], [cc.chain(i), A.chain(i - 1)],
            {(0, 0): gInv.morphism(i), (1, 1): VectorSpaceMorphismF2.identity(A.chain(i - 1))},
        )
        for i in range(length)
    ]
    retraction = ChainMorphism(coneGF, coneF, retractionList)

    # retraction . section = id_cone(f) exactly, so the homotopy is zero
    homSec = HomotopySectionRetraction.zero(section, retraction)

    return homSec, f, g


def ccConeTOtcAuxCoker(distance: int): 
    """
    Homotopy section from the mapping cone of the measurement of a color code logical, cone(f: A -> cc), to the cokernel
    of g f: A -> tc (+) tc (+) aux. Composes ccConeTOtcAuxCone, cone(f) -> cone(g f), with the homological perturbation
    lemma on the grid of cone(g f), cone(g f) -> coker(g f).

    PARAMETERS
        distance (int): distance of the color code
    RETURN
        homSec (HomotopySectionRetraction): cone(A -> cc) -> coker(A -> cc -> tc (+) tc (+) aux)
        X (Grid): grid of the mapping cone of g f
    """
    # cone(f) -> cone(g.f)
    coneHomSec, f, g = ccConeTOtcAuxCone(distance)
    gf = g.times(f)

    assert mod2.kernel(gf.morphism(0).morphism).shape[0] == 0 and mod2.kernel(gf.morphism(1).morphism).shape[0] == 0, "g.f is assumed to be injective"

    # cone(g.f) -> coker(g.f)
    X = build_mapping_cone_grid(gf)
    sdrPert = X.apply_hpl()
    cokerHomSec = sdrPert.perturbedHomotopySection

    homSec = coneHomSec.compose(cokerHomSec)

    return homSec, X


def gross_logical_gh() -> np.ndarray:
    """
    The X-type logical X(g, h) of the gross code in the conventions of GrossCode().complex, with x^a y^b at index
    a * ySize + b. The exponents are negated, since pcm = d_0 multiplies by [B(x^-1, y^-1) | A(x^-1, y^-1)].

    RETURN
        logOp (np.ndarray): shape (2 * xSize * ySize,), commutes with every check of the gross code
    """
    xSize = 12
    ySize = 6
    x, y = sympy.symbols('x y')
    g = x + x**2 * y + (1+x) * y**2 + x**2 * y**3 + y**4
    h = 1 + (1+x) * y + y**2 + (1+x) * y**3

    def poly_to_vectorspacef2(poly) -> np.ndarray:
        """
        The coefficient vector of a polynomial in x, y over F2, with x^a y^b at index a * ySize + b.

        PARAMETERS
            poly (sympy.Expr): the polynomial
        RETURN
            vec (np.ndarray): shape (xSize * ySize,)
        """
        vec = np.zeros(xSize * ySize, dtype=np.uint8)
        for term in sympy.Add.make_args(sympy.expand(poly)):
            coeff, monom = term.as_coeff_Mul()
            powers = monom.as_powers_dict()
            a = (-int(powers.get(x, 0))) % xSize
            b = (-int(powers.get(y, 0))) % ySize
            vec[a * ySize + b] ^= int(coeff) % 2
        return vec

    return np.concatenate([poly_to_vectorspacef2(g), poly_to_vectorspacef2(h)])


def grossmcTOcoker():
    """
    Homotopy section from the mapping cone of the measurement of the gross code logical X(g, h) to its cokernel.

    RETURN
        homSec (HomotopySectionRetraction): mapping cone -> cokernel
        X (Grid): grid of the mapping cone
    """
    gross = GrossCode()
    logOp = gross_logical_gh()
    f = hom_measurement_gauged(gross.complex, logOp)

    assert mod2.kernel(f.morphism(1).morphism).shape[0] == 0 and mod2.kernel(f.morphism(2).morphism).shape[0] == 0, "f is assumed to be injective"

    X = build_mapping_cone_grid(f)
    
    sdrPert = X.apply_hpl()
    homSec = sdrPert.perturbedHomotopySection 

    return homSec, X
