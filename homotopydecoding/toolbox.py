import re
import numpy as np
import sympy
from ldpc import mod2
from scipy.sparse import csr_matrix
from sympy.physics.quantum import TensorProduct
from sympy.physics.quantum.tensorproduct import tensor_product_simp

# tokens of a polynomial string in x, y, used by _parse_monomial_terms
_MONOMIAL_TOKEN_RE = re.compile(r"\*\*|\^|\d+|[A-Za-z]|[+\-*/(){}]")


# linear algebra over F2 with numpy and scipy matrices
def matmul_mod2(a, b):
    """
    Matrix product (a @ b) % 2, computed in float64 since numpy only uses BLAS for float dtypes. float64 is exact up to
    2^53, so the dot products of 0/1 entries cannot overflow, unlike uint8.

    PARAMETERS
        a (np.ndarray): left operand
        b (np.ndarray): right operand
    RETURN
        product (np.ndarray): (a @ b) % 2, dtype uint8
    """
    product = np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)
    return (product.astype(np.int64) % 2).astype(np.uint8)


def mod2_sparse(mat):
    """
    Reduces the entries of a sparse matrix mod 2 and drops the resulting explicit zeros.

    PARAMETERS
        mat (scipy.sparse matrix): matrix to reduce
    RETURN
        reduced (csr_matrix): mat mod 2 without explicit zeros
    """
    mat = mat.tocsr().copy()
    mat.data %= 2
    mat.eliminate_zeros()
    return mat


def mod2_solve_particular(D, B):
    """
    A particular solution X of D @ X = B (mod 2), from the left inverse of a maximal set of independent columns of D
    (mod2.pivot_rows + mod2.inverse, since ldpc has no general solver). Raises a ValueError if B is not in the column
    span of D.

    PARAMETERS
        D (scipy.sparse matrix): (m, n) coefficient matrix
        B (scipy.sparse matrix): (m, k) right-hand side
    RETURN
        X (csr_matrix): (n, k) particular solution
    """
    D = mod2_sparse(csr_matrix(D, dtype=int))
    B = mod2_sparse(csr_matrix(B, dtype=int))
    columns = mod2.pivot_rows(D.transpose().tocsr())
    L = mod2.inverse(D[:, columns])
    X = csr_matrix((D.shape[1], B.shape[1]), dtype=int).tolil()
    X[columns, :] = (L @ B.toarray()) % 2
    X = mod2_sparse(X.tocsr())
    if mod2_sparse(D @ X - B).nnz != 0:
        raise ValueError("mod2_solve_particular(): B is not in the column span of D; no solution exists.")
    return X


def block_matrix(blocks, shape, dtype=np.uint8):
    """
    Assembles a matrix from a nested list of blocks like np.block, but returns a zero matrix directly if shape has a
    zero dimension, which np.block rejects.

    PARAMETERS
        blocks (list[list[np.ndarray]]): nested list of matrix blocks
        shape (tuple[int, int]): shape (rows, cols) of the assembled matrix
        dtype: dtype of the zero matrix if shape has a zero dimension
    RETURN
        result (np.ndarray): the assembled matrix
    """
    if shape[0] == 0 or shape[1] == 0:
        return np.zeros(shape, dtype=dtype)
    return np.block(blocks)


def bitmask(indices):
    """
    Packs bit indices into a single int, bit i is set iff i is in indices.

    PARAMETERS
        indices (iterable[int]): the set bits
    RETURN
        mask (int): the packed bits
    """
    mask = 0
    for i in indices:
        mask |= 1 << int(i)
    return mask


# sympy expressions and matrices: reduction mod 2, Kronecker products and tensor product simplification
def mod2_sympy_expr(expr):
    """
    Reduces the rational coefficients of a sympy expression mod 2, term by term.

    PARAMETERS
        expr (sympy.Expr): expression to reduce
    RETURN
        reduced (sympy.Expr): expr with every coefficient taken mod 2
    """
    result = sympy.Integer(0)
    for term in sympy.Add.make_args(sympy.expand(expr)):
        coeff, rest = term.as_coeff_Mul()
        if not coeff.is_Rational:
            result += term
            continue
        reducedCoeff = int(coeff) % 2
        if reducedCoeff:
            result += reducedCoeff * rest
    return result


def mod2_sympy_matrix(mat):
    """
    Reduces every entry of a sympy matrix mod 2, see mod2_sympy_expr.

    PARAMETERS
        mat (sympy.Matrix): matrix to reduce
    RETURN
        reduced (sympy.Matrix): mat with every coefficient taken mod 2
    """
    return mat.applyfunc(mod2_sympy_expr)


def kron_sympy_matrix(A, B):
    """
    Kronecker product of two sympy matrices, which sympy.Matrix does not provide.

    PARAMETERS
        A (sympy.Matrix): left operand
        B (sympy.Matrix): right operand
    RETURN
        result (sympy.Matrix): kron(A, B), shape (A.rows*B.rows, A.cols*B.cols)
    """
    if A.rows == 0 or A.cols == 0 or B.rows == 0 or B.cols == 0:
        return sympy.zeros(A.rows * B.rows, A.cols * B.cols)
    rows = [sympy.Matrix.hstack(*[A[i, j] * B for j in range(A.cols)]) for i in range(A.rows)]
    return sympy.Matrix.vstack(*rows)


def simplify_tensor_entry(expr):
    """
    Canonical form of a matrix entry of a MatrixMorphism: expanded, and every product of TensorProducts collapsed by
    tensor_product_simp, e.g. (f (x) g) * (f' (x) g') -> (f . f') (x) (g . g'). Terms that are no such product are
    left untouched.

    PARAMETERS
        expr (sympy.Expr): the entry
    RETURN
        simplified (sympy.Expr): the canonical form
    """
    expanded = sympy.expand(expr)
    terms = expanded.args if isinstance(expanded, sympy.Add) else (expanded,)
    simplified = []
    for term in terms:
        if term.has(TensorProduct) and isinstance(term, sympy.Mul):
            try:
                term = tensor_product_simp(term)
            except TypeError:
                pass
        simplified.append(term)
    return sympy.Add(*simplified)


def simplify_tensor_matrix(matrix: sympy.Matrix) -> sympy.Matrix:
    """
    Applies simplify_tensor_entry to every entry of a matrix.

    PARAMETERS
        matrix (sympy.Matrix): the matrix
    RETURN
        simplified (sympy.Matrix): the matrix with canonical entries
    """
    return matrix.applyfunc(simplify_tensor_entry)


# matrices of the Laurent ring F2[x]/(x^n - 1): shifts, folds and polynomials evaluated as matrices
def shift_matrix(n):
    """
    Cyclic shift matrix on F2^n, i.e. multiplication by x in F2[x]/(x^n - 1): shift[j, k] = 1 iff j == (k + 1) mod n.

    PARAMETERS
        n (int): lattice size
    RETURN
        shift (np.ndarray): shape (n, n)
    """
    return np.roll(np.eye(n, dtype=np.uint8), 1, axis=0)


def fold_matrix(n, m):
    """
    Matrix of the surjection F2[x]/(x^n - 1) -> F2[x]/(x^m - 1) for m | n, folding index k onto k mod m. It
    intertwines the shifts: shift_matrix(m) @ fold_matrix(n, m) == fold_matrix(n, m) @ shift_matrix(n).

    PARAMETERS
        n (int): source lattice size
        m (int): target lattice size, must divide n
    RETURN
        fold (np.ndarray): shape (m, n)
    """
    if n % m != 0:
        raise ValueError(f"m={m} must divide n={n}.")
    cols = np.arange(n)
    fold = np.zeros((m, n), dtype=np.uint8)
    fold[cols % m, cols] = 1
    return fold


def _parse_monomial_terms(expr):
    """
    Parses an expanded sum of monomials in x, y (e.g. "x^2+xy^3", "1+2*x*y^2", "x^-1+y^{-2}") into one tuple per term.
    Exponents follow ^ or **, optionally negative or in braces, a bare number is the coefficient, and parentheses are
    not supported.

    PARAMETERS
        expr (str): polynomial expression in x, y
    RETURN
        terms (list[tuple[int, int, int, int]]): (sign, coefficient, xExponent, yExponent) per term
    """
    tokens = _MONOMIAL_TOKEN_RE.findall(expr.replace(" ", ""))

    terms = []
    sign, coefficient, xExp, yExp, active = 1, 1, 0, 0, False

    def flush():
        """
        Appends the current term to terms if it has any factor.
        """
        if active:
            terms.append((sign, coefficient, xExp, yExp))

    def parse_exponent(i):
        """
        Parses the exponent right after tokens[i] ('^' or '**').

        PARAMETERS
            i (int): index of the '^' or '**' token
        RETURN
            value (int), nextIndex (int): the exponent and the index of the token after it
        """
        i += 1
        braced = tokens[i] == "{"
        if braced:
            i += 1
        expSign = -1 if tokens[i] == "-" else 1
        if tokens[i] in ("-", "+"):
            i += 1
        value = expSign * int(tokens[i])
        i += 1
        if braced:
            assert tokens[i] == "}", f"Unmatched '{{' in exponent of {expr!r}."
            i += 1
        return value, i

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "+":
            flush()
            sign, coefficient, xExp, yExp, active = 1, 1, 0, 0, False
        elif tok == "-":
            if active:
                flush()
                sign, coefficient, xExp, yExp, active = 1, 1, 0, 0, False
            sign = -sign
        elif tok == "*":
            pass
        elif tok in ("x", "y"):
            exp = 1
            if i + 1 < len(tokens) and tokens[i + 1] in ("^", "**"):
                exp, nextI = parse_exponent(i + 1)
                i = nextI - 1
            if tok == "x":
                xExp += exp
            else:
                yExp += exp
            active = True
        elif tok.isdigit():
            coefficient *= int(tok)
            active = True
        else:
            raise ValueError(f"Unsupported token {tok!r} in monomial expression {expr!r}")
        i += 1
    flush()

    return terms


def monomial_expr_to_matrix_expr(expr, sX, sY):
    """
    Evaluates a polynomial string in x, y as a matrix, with x -> sX and y -> sY acting on different tensor factors,
    e.g. "x^2+xy^3" -> kron(sX@sX, id) + kron(sX, sY@sY@sY). Negative exponents are reduced mod the size of the matrix
    (x^-1 == x^(lx-1)), and an empty string gives the zero matrix.

    PARAMETERS
        expr (str): expanded polynomial in x, y, see _parse_monomial_terms
        sX (np.ndarray): matrix substituted for x
        sY (np.ndarray): matrix substituted for y
    RETURN
        result (np.ndarray): the evaluated matrix
    """
    result = None
    for sign, coefficient, xExp, yExp in _parse_monomial_terms(expr):
        xPart = np.linalg.matrix_power(sX, xExp % sX.shape[0])
        yPart = np.linalg.matrix_power(sY, yExp % sY.shape[0])
        term = sign * coefficient * np.kron(xPart, yPart)
        result = term if result is None else result + term
    if result is None:
        result = np.zeros((sX.shape[0] * sY.shape[0], sX.shape[0] * sY.shape[0]), dtype=np.result_type(sX, sY))
    return result


def _sympy_monomial_to_matrix(term, variables, shiftMatrices):
    """
    Evaluates a single sympy monomial as the Kronecker product of the powers of the shift matrices, in the order of
    variables. Negative exponents are reduced mod the size of the shift matrix.

    PARAMETERS
        term (sympy.Expr): a single monomial
        variables (list[sympy.Symbol]): variables substituted, in Kronecker order
        shiftMatrices (list[np.ndarray]): shift matrix per variable, same order as variables
    RETURN
        coefficient (int): the coefficient of the monomial mod 2
        block (np.ndarray): the evaluated Kronecker product
    """
    coeff, rest = term.as_coeff_Mul()
    powers = rest.as_powers_dict()
    block = None
    for var, shift in zip(variables, shiftMatrices):
        exponent = int(powers.get(var, 0))
        factor = np.linalg.matrix_power(shift, exponent % shift.shape[0])
        block = factor if block is None else np.kron(block, factor)
    if block is None:
        block = np.array([[1]], dtype=np.uint8)
    return int(coeff) % 2, block


def sympy_expr_to_matrix_expr(expr, variables, shiftMatrices):
    """
    Evaluates a Laurent polynomial in any number of variables as a matrix over F2, substituting each variable by its
    shift matrix. The sympy analogue of monomial_expr_to_matrix_expr.

    PARAMETERS
        expr (sympy.Expr): Laurent polynomial
        variables (list[sympy.Symbol]): variables substituted, in Kronecker order
        shiftMatrices (list[np.ndarray]): shift matrix per variable, same order as variables
    RETURN
        result (np.ndarray): the evaluated matrix, mod 2
    """
    latticeSize = 1
    for shift in shiftMatrices:
        latticeSize *= shift.shape[0]
    result = np.zeros((latticeSize, latticeSize), dtype=np.uint8)
    for term in sympy.Add.make_args(sympy.expand(expr)):
        coeff, block = _sympy_monomial_to_matrix(term, variables, shiftMatrices)
        if coeff:
            result = (result + coeff * block) % 2
    return result


# consistency checks of the homotopy perturbation lemma
def assert_hpl_consistent(X, sdrPert):
    """
    Asserts that reducing a grid to vector spaces over F2 commutes with applying the homotopy perturbation lemma, i.e.
    that X.vectorspacesf2().apply_hpl() agrees with sdrPert = X.apply_hpl().

    PARAMETERS
        X (Grid): grid over the Laurent ring category
        sdrPert (SpecialDeformationRetract): X.apply_hpl()
    """
    XVec = X.vectorspacesf2()
    XVecSdr = XVec.apply_hpl()
    assert XVecSdr.projection.source.compare(sdrPert.projection.source.vectorspacesf2()), "X complex does not agree."
    assert XVecSdr.projection.target.compare(sdrPert.projection.target.vectorspacesf2()), "Y complex does not agree."
    assert XVecSdr.inclusion.compare(sdrPert.inclusion.vectorspacesf2()), "Inclusion do not agree."
    assert XVecSdr.pProjection.source.compare(sdrPert.pProjection.source.vectorspacesf2()), "Perturbed X complex does not agree."
    assert XVecSdr.pProjection.target.compare(sdrPert.pProjection.target.vectorspacesf2()), "Perturbed Y complex does not agree."
    assert XVecSdr.pInclusion.compare(sdrPert.pInclusion.vectorspacesf2()), "Perturbed inclusions do not agree."
