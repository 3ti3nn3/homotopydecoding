import re
import numpy as np
import sympy
from ldpc import mod2
from scipy.sparse import csr_matrix

_MONOMIAL_TOKEN_RE = re.compile(r"\*\*|\^|\d+|[A-Za-z]|[+\-*/(){}]")


def matmul_mod2(a, b):
	"""
	Matrix product (a @ b) % 2, computed via float64 rather than numpy's default integer dtype.
	NumPy dispatches float32/float64 matmul to BLAS but falls back to a slow generic loop for
	integer dtypes, so on the large dense matrices produced by chain complex/homotopy tensor
	products this is an order of magnitude faster. float64 (not uint8) is used for the
	accumulation itself: entries of a, b are 0/1, but a dot-product sum can run up to the shared
	dimension (hundreds for these matrices), which overflows uint8/int8 silently - float64 stays
	exact up to 2^53, far beyond that. Only the final, already-mod-2-reduced result is cast down
	to uint8, since at that point every entry really is 0 or 1.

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
	Reduces a sparse matrix's entries mod 2, dropping the resulting explicit zeros.

	PARAMETERS
		mat (scipy.sparse matrix): matrix to reduce
	RETURN
		reduced (scipy.sparse matrix): mat mod 2, in canonical (zero-free) csr form
	"""
	mat = mat.tocsr().copy()
	mat.data %= 2
	mat.eliminate_zeros()
	return mat


def mod2_solve_particular(D, B):
	"""
	Particular solution X to D @ X = B (mod 2), assuming B's columns lie in D's column span.

	ldpc.mod2 has no generic Dx=b solver for the rank-deficient/non-square case (only inverse(),
	which needs full column rank), so this is assembled from mod2.pivot_rows + mod2.inverse, the
	same idiom already used by algorithms.py's MatrixInversion and _induced_subcomplex_with_maps:
	mod2.pivot_rows(D.T) picks an independent set of D's columns (pivot_rows returns row indices
	of whatever it's given, and row_basis's own pcm[pivot_rows(pcm), :] confirms that), giving a
	full-column-rank D_S = D[:, columns] that mod2.inverse can left-invert (L @ D_S == I). Then
	X[columns, :] = L @ B satisfies D_S @ X[columns,:] == B whenever B = D_S @ y for some y,
	since L @ B = L @ D_S @ y = y.

	PARAMETERS
		D (scipy.sparse matrix): (m, n) coefficient matrix
		B (scipy.sparse matrix): (m, k) right-hand side
	RETURN
		X (scipy.sparse matrix): (n, k) particular solution
	RAISES
		ValueError: if D @ X != B, i.e. B is not in the column span of D and no solution exists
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


def mod2_sympy_expr(expr):
	"""
	Reduces a sympy expression's integer coefficients mod 2, term by term.

	PARAMETERS
		expr (sympy.Expr): expression to reduce
	RETURN
		reduced (sympy.Expr): expr with every term's coefficient taken mod 2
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
	Reduces every entry of a sympy matrix mod 2 (see mod2_sympy_expr).

	PARAMETERS
		mat (sympy.Matrix): matrix to reduce
	RETURN
		reduced (sympy.Matrix): mat with every entry's coefficients taken mod 2
	"""
	return mat.applyfunc(mod2_sympy_expr)


def kron_sympy_matrix(A, B):
	"""
	Kronecker product of two sympy matrices; sympy.Matrix has no built-in kron.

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


def _parse_monomial_terms(expr):
	"""
	Parses a sum of monomials in x, y (e.g. "x^2+xy^3", "1+x+y+2*x*y^2", "x^-1+y^{-2}") into a
	list of (sign, coefficient, xExponent, yExponent) tuples, one per term. Within a term, x/y
	factors may repeat and carry an optional (possibly negative) exponent via ^ or **, written
	either bare (x^-1) or brace-wrapped (x^{-1}); a bare numeric factor is treated as the term's
	coefficient. + and - separate terms. Parentheses are not supported: monomials are assumed to
	already be given fully expanded, as is standard for these polynomials.

	PARAMETERS
		expr (str): polynomial expression in x, y
	RETURN
		terms (list[tuple[int, int, int, int]]): (sign, coefficient, xExponent, yExponent) per term
	"""
	tokens = _MONOMIAL_TOKEN_RE.findall(expr.replace(" ", ""))

	terms = []
	sign, coefficient, xExp, yExp, active = 1, 1, 0, 0, False

	def flush():
		if active:
			terms.append((sign, coefficient, xExp, yExp))

	def parse_exponent(i):
		"""Parses the exponent right after tokens[i] ('^' or '**'), returns (value, nextIndex)."""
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


def shift_matrix(n):
	"""
	Cyclic shift matrix on F_2^n representing multiplication by x in R = F_2[x]/(x^n - 1):
	shift[j, k] = 1 iff j == (k + 1) mod n.

	PARAMETERS
		n (int): lattice size
	RETURN
		shift (np.ndarray): shape (n, n)
	"""
	return np.roll(np.eye(n, dtype=np.uint8), 1, axis=0)


def fold_matrix(n, m):
	"""
	Quotient/covering matrix folding F_2^n onto F_2^m by index mod m, representing the natural
	surjection R = F_2[x]/(x^n - 1) -> F_2[x]/(x^m - 1) (valid since m | n implies x^m - 1
	divides x^n - 1): fold[j, k] = 1 iff j == k mod m. Intertwines the two rings' shift
	matrices: shift_matrix(m) @ fold_matrix(n, m) == fold_matrix(n, m) @ shift_matrix(n).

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


def block_matrix(blocks, shape, dtype=np.uint8):
	"""
	Assembles a matrix from a 2D nested list of blocks, like np.block, but also handles the
	degenerate cases np.block itself rejects (raises "List at arrays[...] cannot be empty"):
	whenever the assembled matrix would have zero rows or zero columns, there's nothing to
	assemble regardless of the block structure (even a well-formed grid of blocks that each
	individually have zero rows/columns trips np.block up), so it's built directly instead.
	Since the caller always knows the final shape up front, checking that directly - rather
	than inspecting the block list's own structure - covers every degenerate case uniformly.

	PARAMETERS
		blocks (list[list[np.ndarray]]): nested list of matrix blocks
		shape (tuple[int, int]): the assembled matrix's shape (rows, cols), known by the caller
		dtype: dtype to use when shape has a zero dimension (blocks is ignored in that case)
	RETURN
		result (np.ndarray)
	"""
	if shape[0] == 0 or shape[1] == 0:
		return np.zeros(shape, dtype=dtype)
	return np.block(blocks)


def monomial_expr_to_matrix_expr(expr, sX, sY):
	"""
	Evaluates a sum of monomials in x and y as a matrix expression. x and y act on different
	tensor factors (sX has shape (lx, lx), sY has shape (ly, ly)), so within a single monomial,
	combining an x-power with a y-power is a Kronecker/tensor product, not a matrix product;
	repeated powers of the *same* variable (x^a * x^b, etc.) stay ordinary matrix powers within
	that variable's own space, since x^a * x^b = x^(a+b) is composition on the x-space alone.

	e.g. "x^2+xy^3" evaluates to kron(sX@sX, sY^0) + kron(sX, sY@sY@sY). Negative exponents
	(e.g. "x^-1") are reduced mod the ring's period before being applied, since x^-1 == x^(lx-1)
	in R = F_2[x]/(x^lx - 1) (lx = sX.shape[0]); this avoids ever computing a matrix inverse. An
	empty string is the zero polynomial and evaluates to the zero matrix.

	PARAMETERS
		expr (str): polynomial expression in x, y using +, -, *, ^/**, with optional numeric
			coefficients and negative exponents; parentheses are not supported (monomials are
			assumed already expanded); an empty string means the zero polynomial
		sX (np.ndarray): matrix substituted for x
		sY (np.ndarray): matrix substituted for y
	RETURN
		result (np.ndarray): the evaluated matrix expression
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
	Evaluates one sympy monomial (already isolated from a sum) as (coefficient, matrix),
	substituting each variable with its shift matrix and combining via Kronecker product, in the
	order given by variables. Negative exponents are reduced mod the shift matrix's own period
	first (x**-1 == x**(l-1) in F_2[x]/(x^l-1)), avoiding ever computing a matrix inverse.

	PARAMETERS
		term (sympy.Expr): a single monomial term
		variables (list[sympy.Symbol]): variables substituted, in Kronecker order
		shiftMatrices (list[np.ndarray]): shift matrix per variable, same order as variables
	RETURN
		coefficient (int): the monomial's coefficient mod 2
		block (np.ndarray): the evaluated Kronecker-product block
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
	Evaluates a Laurent polynomial sympy expression as a matrix over F_2, substituting each
	variable with its shift matrix. The sympy analogue of monomial_expr_to_matrix_expr, which
	only parses strings over the fixed pair x, y; this takes an arbitrary number of variables.

	PARAMETERS
		expr (sympy.Expr): Laurent polynomial expression
		variables (list[sympy.Symbol]): variables substituted, in Kronecker order
		shiftMatrices (list[np.ndarray]): shift matrix per variable, same order as variables
	RETURN
		result (np.ndarray): the evaluated matrix expression, mod 2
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
