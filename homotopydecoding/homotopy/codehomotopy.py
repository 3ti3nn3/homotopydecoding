import sympy
import numpy as np
from ldpc import mod2
import scipy.sparse as sp

from ..category.laurentring import *
from ..category.chaincomplex import *
from ..category.vectorspacef2 import *
from .grid import *
from .homotopy import *
from ..code.codes import Code
from ..code.quantumcode import ToricCode, ColorCode, GrossCode
from ..code.classiccode import RepititionCode, HammingCode


# quantum tensor classsical code to classical
def qcTOc(q: Code, c: Code) -> HomotopySectionRetraction:
    """
    PARRAMETERS
        q (Code): quantum code
        c (Code): classical code
    RETURNS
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
    PARAMETERS
        distance (int): distance/lattice size of the toric code and half the length of the repetition code
        length (int): length of the repetition code
    RETURNS
        homSec (HomotopySectionRetraction): homotopy section data between the fault complex of the toric code
            repetition code
    """
    tc = ToricCode(distance, distance)
    rep = RepititionCode(length)

    return qcTOc(tc, rep)


def tchammingTOhamming(distance: int):
    """
    PARAMETERS
        distance (int): distance/lattice size of the toric code
    RETURN
        homSec (HomotopySectionRetration): homotopy section retraction from toric code tensor hamming code to hamming code
    """
    tc = ToricCode(distance, distance)
    hamming = HammingCode()

    return qcTOc(tc, hamming)


# quantum tensor classical code to quantum code
def qcTOq(q: Code, c: Code) -> HomotopySectionRetraction:
    """
    PARAMETERS
        q (Code): quantum code
        c (Code): classical code
    RETURNS
        homSec (HomotopySectionRetraction): homotopy section Q (x) C -> Q (x) H(C)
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
    PARAMETERS
        distance (int): distance/lattice size of the toric code
        length (int): length of the repetition code
    RETURNS
        homSec (HomotopySectionRetraction): homotopy section data between the fault complex of the 
            toric code and the toric code
    """
    repT = Code.from_complex(RepititionCode(length).complex.dual(), length)
    tc = ToricCode(distance, distance)

    return qcTOq(tc, repT)


def tchammingdualTOtc(distance: int):
    """
    PARAMETERS
        distance (int): distance/lattice size of the toric code
    RETURNS
        homSec (HomotopySectionRetraction): homotopy section from the toric code tensored the hamming code to the toric code
    """
    tc = ToricCode(distance, distance)
    hammingT = Code.from_complex(HammingCode().complex.dual(), HammingCode().distance)

    return qcTOq(tc, hammingT)


# triangle and square toric code
def tctriangleTOtcsquare(latticeSize: int):
    """
    PARAEMETERS
        latticeSize (int): lattice size
    RETURNS
        homSec (HomtopySectionRetraction): perturbed homotopy section data 
            from triangula toric code to squared toric code
        X (Grid): grid of the triangular toric code
        Y (Grid): grid of the squared toric code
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


def tcsquareTOtctriangle(latticSize: int): 
    """
    PARAEMETERS
        latticeSize (int): lattice size
    RETURNS
        homSec (HomotopySectionRetraction): perturbed special deformation retract, special deformation 
            retract between squared toric code and squared toric code
        X (Grid): grid of the squared toric code
        Y (Grid): grid of the triangular toric code
    """
    homRet, Y, X = tctriangleTOtcsquare(latticSize)

    retraction = homRet.retraction
    h0 = LaurentRingMorphism.zero(retraction.source.chain(0), retraction.source.chain(1))
    h1 = LaurentRingMorphism.zero(retraction.source.chain(1), retraction.source.chain(2))
    homSec = HomotopySectionRetraction(homRet.retraction, homRet.section, [h0, h1])

    return homSec, X, Y


# honeycomb and square toric cod
def tchoneyTOtcsquare(latticeSize: int):
    """
    PARAEMETERS
        latticeSize (int): lattice size
    RETURNS
        homSec (HomotopySectionRetraction): homotopy section betwee the honeycomb toric code 
            and the square toric code 
        X (Grid): honeycomb toric code grid 
        Y (Grid): square toric code grid 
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
    PARAMETERS
        latticeSize (int): lattice size
    RETURNS
        homSec (HomotopySectionRetraction): homotopy section between the square toric code
            and the honeycomb toric code
        X (Grid): gird of the square toric code
        Y (Grid): grid of the honeycomb toric code
    """
    homRet, Y, X = tchoneyTOtcsquare(latticeSize)

    retraction = homRet.retraction
    h0 = LaurentRingMorphism.zero(retraction.source.chain(0), retraction.source.chain(1))
    h1 = LaurentRingMorphism.zero(retraction.source.chain(1), retraction.source.chain(2))
    homSec = HomotopySectionRetraction(homRet.retraction, homRet.section, [h0, h1])

    return homSec, X, Y


# color code to toric code
def _cc_tc_ancillar_morphisms(distance: int):
    """
    Shared construction behind ccTOtc()/ccTOtcAux(): builds the three chain morphisms that the
    color code's per-degree dimension splits into, dim(cc) == dim(tc_blue) + dim(tc_green) +
    dim(ancillar) in every degree (ccTOtc() retracts the ancillar summand away as contractible
    clutter; ccTOtcAux() keeps it and exposes the resulting isomorphism directly).

    PARAMETERS
        distance (int): distance/lattice size of the color code
    RETURNS
        ccTOtcBlue (ChainMorphism): cc -> tc_blue
        ccTOtcGreen (ChainMorphism): cc -> tc_green
        ccTOtcAncillar (ChainMorphism): cc -> ancillar
        colorBlockSize (int): xBlocks * ySize, needed by ccTOtc() to build its homotopy witness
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
        Determines the color of a monomial with exponents a and b. 

        PARAMETERS
            a (int): exponent of x
            b (int): exponent of y
        RETURNS
            c (int): color
                0: red
                1: green
                2: blue
        """
        return (b - a) % unitSize 

    def exponents_xy_to_uv(a: int, b: int) -> tuple[int, int, int]:
        """
        Calculates the exponent of the new coordinates in R'=F_2[x^{+-(3+c)}, (xy)^{+-}] based on the coordinates of a monomial. 

        PARAEMTERS
            a (int): exponent of x
            b (int): exponent of y
        RETURNS
            c (int): color 
                0: red 
                1: green
                2: blue
            p (int): exponent of (x^(3+c))^p
            q (int): exponent of (xy)^q
        """
        c = color(a, b)
        q = b % ySize
        p = ( (a - b + c) // unitSize ) % xBlocks
        return c, p, q

    def exponents_uv_to_xy(c: int, p: int, q: int) -> tuple[int, int]:
        """
        Computes the x and y exponent given p and q exponentes of colored subring. 

        PARAMETERS
            c (int): color
            p (int): u exponent
            q (int): v exponent
        RETURNS
            a (int): x exponent
            b (int): y exponent
        """
        return (unitSize * p - c + q) % xSize, q % ySize

    def projection_color() -> np.ndarray:
        """
        Permutation R_l -> R'_l (+) x R'_l (+) x^2 R'_l, valid for any l divisible by 3.

        RETURNS
            p (np.ndarry): projection matrix 
        """
        projection = np.zeros((blockSize, blockSize), dtype=np.uint8)
        for a in range(xSize):
            for b in range(ySize):
                c, p, q = exponents_xy_to_uv(a, b)
                projection[c * colorBlockSize + p * ySize + q, a * ySize + b] = 1
        return projection

    def get_monomial_exponents(monom) -> tuple[int, int]:
        """
        Returns the exponents of a monomial sympy expression.

        PARAEMTERS
            monomial (sympy.expression): monomial x^a * y^b
        RETURNS
            powers (tuple(int, int)): x-exponent, y-exponent
        """
        powers = monom.as_powers_dict()
        return int(powers.get(x, 0)), int(powers.get(y, 0))

    def sum_xy_to_uv(expr: sympy.Expr) -> sympy.Expr:
        """
        Rewrites a Laurent polynomial in the ambient x, y (every term must land in color 0, i.e.
        be a genuine element of R'_l) as the same polynomial in Rprime's own x, y, which stand
        for the x^unitSize and (xy) generators respectively. Applies exponents_xy_to_uv term by
        term, since that function only handles a single monomial's exponents at a time.

        PARAMETERS
            expr (sympy.Expr): Laurent polynomial in the ambient x, y
        RETURNS
            native (sympy.Expr): the same polynomial in Rprime's native x, y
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
        Expands a matrix of monomials in x, y (each entry routing between the color blocks named
        by targetColors/sourceColors) into the corresponding dense 0/1 matrix acting on the
        block-coordinate (color, p, q) vector space, valid for any l divisible by 3.

        PARAMETERS
            matrix (sympy.Matrix): 
            targetColor list(int): list of the target colors, shape(rows)
            sourceColor list(int): list of the source colors, shape(cols)
        RETURNS
            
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
        Computes the mapping from R' to the square toric code.

        PARAMETERS
            a list(int): p, q exponents of the new coordinates, x^a = z^p * w^q
            b list(int): p, q exponents of the new coordinates, y^b = z^p * w^q
        RETURNS
            matrix np.ndarray: F2-vector spaces 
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
    PARAMETERS
        distance (int): distance/lattice size of the color code
    RETURNS
        ccTOtcHom (HomotopySectionRetraction): homotopy section cc -> tc -> cc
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
        Stacks the Blue/Green/ancillar encoding maps at a given degree into one map into the
        combined target, inverts it (it's square: dim(cc) == dim(Blue)+dim(Green)+dim(ancillar)),
        and splits the columns of that inverse back into per-summand blocks - the summands live
        along the columns of the inverse (not the rows: inverting swaps source and target).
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
    Computes the genuine chain isomorphism cc ~= tc_blue (+) tc_green (+) ancillar - unlike
    ccTOtc(), which retracts the ancillar summand away as contractible clutter and only returns
    a homotopy equivalence cc -> tc_blue (+) tc_green, this keeps the ancillar piece and returns
    both directions of the actual isomorphism (dim(cc) == dim(tc_blue) + dim(tc_green) +
    dim(ancillar) in every degree, so the stacked encoding map is square and invertible).

    PARAMETERS
        distance (int): distance/lattice size of the color code
    RETURNS
        f (ChainMorphism): cc -> tc_blue (+) tc_green (+) ancillar
        fInv (ChainMorphism): tc_blue (+) tc_green (+) ancillar -> cc, f's two-sided inverse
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


# fault complex color code to faul complex toric code
def ftccTOfttc(distance: int):
    """
    PARAMETERS 
        distance (int): lattice size of the color code/toric code, half the length of the repetition code
    RETURNS
        homSec (HomotopySectionRetraction): homotopy section between the color code fault complex and the 
            two toric code faul complex
        ftccTOfttcBlue (ChainMorphism): projection of the color code fault complex to the first toric code fault complex 
        ftccTOfttcGreen (ChainMorphism): projection of the color code fault complex to the second toric code fault complex 
    """
    rep = RepititionCode(2 * distance).complex
    repId = ChainMorphism.identity(rep)
    repHom = HomotopySectionRetraction.zero(repId, repId)

    ccTOtcHomSec, ccTOtcBlue, ccTOtcGreen = ccTOtc(distance)

    homSec = ccTOtcHomSec.otimes(repHom)
    ftccTOfttcBlue = ccTOtcBlue.otimes(repId)
    ftccTOfttcGreen = ccTOtcGreen.otimes(repId)

    return homSec, ftccTOfttcBlue, ftccTOfttcGreen


# mapping cone homotopies
def build_mapping_cone_grid(f: ChainMorphism):
    """
    Embeds the mapping cone into the height-3 mapping cone. 

    PARAMETERS
        f (ChainMorphism): chain morphism from an auxilliary system 
    RETURNS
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

    return Grid(grid)


# Ide's homological measurement of the toric code
def hom_measurement(q: ChainComplex, logOp: np.ndarray = None) -> ChainMorphism:
    """
    Computes the attaching morphism of the measurment of a logical operator.

    PAREMETERS
        q (ChainComplex): quantum code complex
        logOp (np.ndarray, optional): explicit representative of the logical operator, shape
            (dim(q.chain(1)),). Defaults to q's own canonical H_1 basis vector (via
            homology_inclusion(1)) when not given.
    RETURNS
        f (ChainMorphism): f: A -> Q where A is the auxiliary system build for a logical operator L in Q_1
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

def mcTOcoker(distance: int):
    """
    PARAMETERS
        distance (int): distance of the repetition code
    RETURNS
        homSec (HomotopySectionRetraction): homotopy section data between the the mapping cone and the cokernel 
        X (Grid): grid of the mapping cone
    """
    tc = ToricCode(distance, distance).complex
    f = hom_measurement(tc)

    assert mod2.kernel(f.morphism(0).morphism).shape[0] == 0 and mod2.kernel(f.morphism(1).morphism).shape[0] == 0, "f is assumed to be injective"

    X = build_mapping_cone_grid(f)
    
    sdrPert = X.apply_hpl()
    homSec = sdrPert.perturbedHomotopySection 

    return homSec, X


def color_logical_horizontal(xSize: int, ySize: int):
    """
    PARAMETERS
        xSize (int): size of the color code in x-direction, dividable by 3
        ySize (int): size of the color code in y-direction, dividable by 3
    RETURNS
        logOp (np.ndarray): irreducible X-type logical X(L, R) winding around the x-direction,
            with L = sum_n x^(3n) (1 + x^2) and R = sum_n x^(3n) (1 + x); shape (2 * xSize * ySize,),
            weight 4 * xSize / 3, monomial x^a y^b has index a * ySize + b (Kronecker order)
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
        vec = np.zeros(xSize * ySize, dtype=np.uint8)
        for term in sympy.Add.make_args(sympy.expand(poly)):
            coeff, monom = term.as_coeff_Mul()
            powers = monom.as_powers_dict()
            a = int(powers.get(x, 0)) % xSize
            b = int(powers.get(y, 0)) % ySize
            vec[a * ySize + b] ^= int(coeff) % 2
        return vec

    return np.concatenate([poly_to_vectorspacef2(L), poly_to_vectorspacef2(R)])


# Ide's homologiccal measurement of the color code
def ccmcTOtcmc(distance: int):
    """
    Translates the cone describing the measurement of a logical operator of the color code to a 
    cone on the toric code.

    PARAMETER
        distance (int): distance size of the color code
    RETURN 
        homSec (HomotopySectionRetraction): cone(A_log -> cc) ~ cone(A -> cc -> tc (+) tc)
    """
    # read in data
    homSecCCtoTC, _, _ = ccTOtc(distance)
    cc = homSecCCtoTC.section.source
    tc = homSecCCtoTC.section.target
    g = homSecCCtoTC.section
    gPrime = homSecCCtoTC.retraction
    homotopy = homSecCCtoTC.homotopy

    def homotopyAt(k):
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


def ccmcTOtccoker(distance: int):
    """
    Translates the cone describing the measurement of a logical operator of the color code to a 
    cokernel of the toric code.

    PARAMETER
        distance (int): distance size of the color code
    RETURN 
        homSec (HomotopySectionRetraction): homotopy section between the mapping cone of
            A -> cc -> tc (+) tc and its cokernel
        X (Grid): grid of the mapping cone
    """
    # read in data
    homSecCCtoTC, _, _ = ccTOtc(distance)
    cc = homSecCCtoTC.section.source
    g = homSecCCtoTC.section

    logOp = color_logical_horizontal(distance, distance)
    f = hom_measurement(cc, logOp)
    gf = g.times(f)

    assert mod2.kernel(gf.morphism(0).morphism).shape[0] == 0 and mod2.kernel(gf.morphism(1).morphism).shape[0] == 0, "g.f is assumed to be injective"

    X = build_mapping_cone_grid(gf)

    sdrPert = X.apply_hpl()
    homSec = sdrPert.perturbedHomotopySection 

    return homSec, X


def gross_logical_gh() -> np.ndarray:
    """
    Explicit representative of the X-type logical X(g, h) of the Gross code, encoded in the
    conventions of GrossCode().complex: monomial x^a y^b has index a * ySize + b (Kronecker order
    x (x) y), and exponents are negated because pcm = d_0 is the transpose of the shift-matrix
    blocks, i.e. it acts as multiplication by [B(x^-1, y^-1) | A(x^-1, y^-1)].

    RETURNS
        logOp (np.ndarray): shape (2 * xSize * ySize,), commutes with every check of the Gross code
    """
    xSize = 12
    ySize = 6
    x, y = sympy.symbols('x y')
    g = x + x**2 * y + (1+x) * y**2 + x**2 * y**3 + y**4
    h = 1 + (1+x) * y + y**2 + (1+x) * y**3

    def poly_to_vectorspacef2(poly) -> np.ndarray:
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
    RETURNS
        homSec (HomotopySectionRetraction): homotopy section data between the the mapping cone and the cokernel 
        X (Grid): grid of the mapping cone
    """
    gross = GrossCode()
    logOp = gross_logical_gh()
    f = hom_measurement(gross.complex, logOp)

    assert mod2.kernel(f.morphism(0).morphism).shape[0] == 0 and mod2.kernel(f.morphism(1).morphism).shape[0] == 0, "f is assumed to be injective"

    X = build_mapping_cone_grid(f)
    
    sdrPert = X.apply_hpl()
    homSec = sdrPert.perturbedHomotopySection 

    return homSec, X