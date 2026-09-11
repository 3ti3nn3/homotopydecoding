from __future__ import annotations
from ..category.category import *
from ..category.chaincomplex import ChainComplex, ChainMorphism, _block_morphism, _fold_oplus
from .homotopy import HomotopySectionRetraction, SpecialDeformationRetract
from .perturbation import Perturbation
from ..category.laurentring import LaurentRingMorphism
from ..category.symbols import SymbolicObject, SymbolicMorphism, MatrixMorphism
from ..category.vectorspacef2 import VectorSpaceF2, VectorSpaceMorphismF2

_ROWS_DESC = (3, 2, 1, 0)


class Grid():
	"""
	Class to represent the complex data of a height-4 mapping cone, i.e. x and y have support in
		y = 3: 4, 3, 2, 1, 0
		y = 2: 5, 4, 3, 2, 1
		y = 1: 6, 5, 4, 3, 2
		y = 0: 7, 6, 5, 4, 3

	PARAMETERS
		grid (dict{tuple(int, int): list[Object, Morphism, Morphism, Morphism, Morphism]})
			X_{x,y}
			d0 = d^0_{x,y}: X_{x,y} -> X_{x-1,y}
			d1 = d^1_{x,y}: X_{x,y} -> X_{x,y-1}
			d2 = d^2_{x,y}: X_{x,y} -> X_{x+1,y-2}
			d3 = d^3_{x,y}: X_{x,y} -> X_{x+2,y-3}
	"""
	def __init__(self, grid: dict):
		self.grid = dict(grid)
		self._resolve_zero_maps()
		self._check_structure()

	@classmethod
	def zero(cls) -> Grid:
		"""
		Initializes a zero grid, i.e. an empty dictionary.
		"""
		return cls({})

	def _resolve_zero_maps(self):
		"""
		Replaces any d0/d1/d2/d3 given as the literal 0 (a shorthand for "no map here") with the
		correctly-shaped zero morphism source -> target for that position - source is the entry's
		own object, target is whatever object sits at that d-index's target position (zero-padded
		via _object_at if that position is itself missing from the grid).
		"""
		if not self.grid:
			return
		morphismCls = self._morphism_class()
		for key, entry in self.grid.items():
			obj, d0, d1, d2, d3 = entry
			targets = self.d_indices(key)
			resolved = []
			for name, d, target in zip(("d0", "d1", "d2", "d3"), (d0, d1, d2, d3), targets):
				if isinstance(d, Morphism):
					resolved.append(d)
				elif d == 0:
					resolved.append(morphismCls.zero(obj, self._object_at(target)))
				else:
					raise ValueError(f"{name} at {key} must be a Morphism or the literal 0, got {d!r}.")
			self.grid[key] = [obj] + resolved

	def _object_class(self):
		if not self.grid:
			raise ValueError("Cannot infer the object type: this grid has no entries.")
		return type(next(iter(self.grid.values()))[0])

	def _morphism_class(self):
		"""
		Scans every d0/d1/d2/d3 across the whole grid for the first actual Morphism instance,
		rather than just the first entry's d0 - during _resolve_zero_maps() that particular slot
		may still be an unresolved literal 0.
		"""
		for entry in self.grid.values():
			for d in entry[1:]:
				if isinstance(d, Morphism):
					return type(d)
		# Every d0/d1/d2/d3 in the whole grid is the literal 0 (or an already-resolved zero
		# morphism), so no Morphism instance could be found above - fall back on the entries'
		# object type instead, for the categories where that alone pins down the morphism type
		# unambiguously (mirrors the analogous VectorSpaceF2 fallback in
		# ChainComplex._morphism_class).
		for entry in self.grid.values():
			if isinstance(entry[0], VectorSpaceF2):
				return VectorSpaceMorphismF2
			if isinstance(entry[0], SymbolicObject):
				return SymbolicMorphism
		raise ValueError("Cannot infer the morphism type: this grid has no non-zero morphisms.")

	def _object_at(self, key: tuple) -> Object:
		"""
		Object X_key, treating any key missing from the grid as the implicit zero object.
		"""
		if key in self.grid:
			return self.grid[key][0]
		return self._object_class().zero()

	def _morphism_at(self, key: tuple, index: int) -> Morphism:
		"""
		d{index} at key (index in {0,1,2,3}), treating a missing key as the implicit zero morphism
		between the (zero-padded) objects at key and its d{index}-target.
		"""
		if key in self.grid:
			return self.grid[key][1 + index]
		target = self.d_indices(key)[index]
		return self._morphism_class().zero(self._object_at(key), self._object_at(target))

	def _row_bounds(self, row: int):
		"""
		(min x, max x) of the entries stored in the grid for the given row, or None if the row is empty.
		"""
		xs = [x for (x, y) in self.grid if y == row]
		return (min(xs), max(xs)) if xs else None

	def _col_bounds(self, col: int):
		"""
		(min y, max y) of the entries stored in the grid for the given column, or None if the column is empty.
		"""
		ys = [y for (x, y) in self.grid if x == col]
		return (min(ys), max(ys)) if ys else None

	def d_indices(self, index: tuple) -> tuple:
		"""
		Computes for a given index = (x,y), i.e. for given position on the grid the target location on the grid of the
		d0, d1, d2, and d3 maps.
		"""
		x, y = index
		return (x - 1, y), (x, y - 1), (x + 1, y - 2), (x + 2, y - 3)

	def add_item(self, key, item):
		"""
		Adds an entry of the grid to the grid. Checks whether there is already an entry.
		"""
		if key in self.grid:
			raise ValueError(f"Grid already has an entry at {key}.")
		self.grid[key] = item

	def get_item(self, key):
		"""
		Returns entry of the grid with key

		RETURNS
			list[Object, Morphism, Morphism, Morphism, Morphism]
		"""
		return self.grid.get(key)

	def delete_item(self, key):
		"""
		Deletes the item corresponding to key if available.
		"""
		return self.grid.pop(key, None)

	def _check_structure(self):
		"""
		Checks whether the morphism source and target of morphisms agree with object in the grid
		data, and whether the composition of two consecutive, horizontal morphisms are zero, and
		raises an error if not.
		"""
		for key, (obj, d0, d1, d2, d3) in self.grid.items():
			targets = self.d_indices(key)
			for name, d, target in zip(("d0", "d1", "d2", "d3"), (d0, d1, d2, d3), targets):
				if not d.source.compare(obj):
					raise ValueError(f"{name} at {key} must have source X_{key}.")
				if not d.target.compare(self._object_at(target)):
					raise ValueError(f"{name} at {key} must have target X_{target}.")

			x, y = key
			previous = (x - 1, y)
			if previous in self.grid and d0.verifiable:
				if not self.grid[previous][1].times(d0).is_zero():
					raise ValueError(f"d0*d0 boundary condition violated at {key}.")

	def rows(self, row: int) -> ChainComplex:
		"""
		Builds the ChainComplex of the rowth row.
			X_y = [X_{x(y),y}, X_{x(y)+1,y}, X_{x(y)+2,y}, X_{x(y)+3,y}, X_{x(y)+4,y}]
			d^{X_y}_y = d^0_{x,y}: X_{x,y} -> X_{x-1,y}
		"""
		bounds = self._row_bounds(row)
		if bounds is None:
			raise ValueError(f"No entries for row {row}.")
		lo, hi = bounds
		chains = [self._object_at((x, row)) for x in range(lo, hi + 1)]
		differentials = [self._morphism_at((x, row), 0) for x in range(lo + 1, hi + 1)]
		return ChainComplex(chains, differentials)

	def columns(self, col: int) -> ChainComplex:
		"""
		Builds the ChainComplex of the colth column.
			X_x = [X_{x,y(x)}, X_{x,y(x)+1}, ..., X_{x,y(x)+n}]
			d^{X_x}_x = d^1_{x,y}: X_{x,y} -> X_{x,y-1}
		"""
		bounds = self._col_bounds(col)
		if bounds is None:
			raise ValueError(f"No entries for column {col}.")
		lo, hi = bounds
		chains = [self._object_at((col, y)) for y in range(lo, hi + 1)]
		differentials = [self._morphism_at((col, y), 1) for y in range(lo + 1, hi + 1)]
		return ChainComplex(chains, differentials)

	def second_layer(self) -> Grid:
		"""
		Builds the grid of the second layer, i.e. the objects are the horizontal homology and the maps are
		those composed bei the injection before and the projection after applying the maps.
			Y_{x,y} = H_x(X_y)
			dY0 = d^0_{x,y}: H_x(X_y) i-> X_{x,y} -> X_{x-1,y} ->> H_{x-1}(X_{y}): 0
			dY1 = d^1_{x,y}: H_x(X_y) i-> X_{x,y} -> X_{x,y-1} ->> H_{x}(X_{y-1})
			dY2 = d^2_{x,y}: H_x(X_y) i-> X_{x,y} -> X_{x+1,y-2} ->> H_{x+1}(X_{y-2})
			dY3 = d^3_{x,y}: H_x(X_y) i-> X_{x,y} -> X_{x+2,y-3} ->> H_{x+2}(X_{y-3})

		dY0 is always the zero map: it's the differential's own induced map on its own homology
		(a cycle's image under d0 is a boundary, hence zero in homology), so it never needs to be
		computed via the inclusion/projection composite the way dY1/dY2/dY3 do.
		"""
		rowsPresent = sorted({y for (_, y) in self.grid})
		rowComplexes = {y: self.rows(y) for y in rowsPresent}
		rowStart = {y: self._row_bounds(y)[0] for y in rowsPresent}
		morphismCls = self._morphism_class()

		def homology_at(x, y):
			if y not in rowComplexes:
				return self._object_class().zero()
			return rowComplexes[y].homology(x - rowStart[y])

		newGrid = {}
		for key in self.grid:
			x, y = key
			Yobj = homology_at(x, y)
			targets = self.d_indices(key)

			dY = []
			for index, (tx, ty) in enumerate(targets):
				targetObj = homology_at(tx, ty)
				if index == 0 or ty not in rowComplexes:
					dY.append(morphismCls.zero(Yobj, targetObj))
					continue
				inclusion = rowComplexes[y].homology_inclusion(x - rowStart[y])
				projection = rowComplexes[ty].homology_projection(tx - rowStart[ty])
				dY.append(projection.times(self._morphism_at(key, index).times(inclusion)))

			newGrid[key] = [Yobj] + dY

		return Grid(newGrid)

	def _total_degrees(self) -> list:
		"""
		Every x+y value present in the grid, sorted ascending - the shared total-degree grading
		under which d0, d1, d2 and d3 all drop the total degree by exactly 1.
		"""
		if not self.grid:
			raise ValueError("Cannot build the total complex of an empty grid.")
		return sorted({x + y for (x, y) in self.grid})

	def _total_space(self, k: int) -> Object:
		"""
		X_k = (+) over the 4 rows (y=3,2,1,0) of the object sitting at total degree k in that row.
		"""
		return _fold_oplus([self._object_at((k - row, row)) for row in _ROWS_DESC])

	def _total_differential(self, k: int, kPrev: int, diagonalOnly: bool) -> Morphism:
		"""
		Block matrix X_k -> X_kPrev (kPrev = k - 1) in the row order (y=3,2,1,0): entry
		(targetRow, sourceCol) is d^{ySource - yTarget} at the source position, present whenever
		0 <= ySource - yTarget <= 3 (i.e. d0 on the diagonal, d1/d2/d3 below it). diagonalOnly
		restricts this to just the d0 (same-row) entries, used for the block-diagonal complex
		special_deformation_retract() is built against before perturbation.
		"""
		morphismCls = self._morphism_class()
		sourceBlocks = [self._object_at((k - row, row)) for row in _ROWS_DESC]
		targetBlocks = [self._object_at((kPrev - row, row)) for row in _ROWS_DESC]

		entries = {}
		for colIndex, ySource in enumerate(_ROWS_DESC):
			for rowIndex, yTarget in enumerate(_ROWS_DESC):
				dIndex = ySource - yTarget
				if dIndex == 0:
					entries[(rowIndex, colIndex)] = self._morphism_at((k - ySource, ySource), 0)
				elif not diagonalOnly and 0 < dIndex <= 3:
					entries[(rowIndex, colIndex)] = self._morphism_at((k - ySource, ySource), dIndex)

		return _block_morphism(morphismCls, sourceBlocks, targetBlocks, entries)

	def _total_complex(self, diagonalOnly: bool) -> ChainComplex:
		totalDegrees = self._total_degrees()
		chains = [self._total_space(k) for k in totalDegrees]
		differentials = []
		for idx in range(1, len(totalDegrees)):
			k, kPrev = totalDegrees[idx], totalDegrees[idx - 1]
			if k - kPrev != 1:
				raise ValueError(f"Grid has a gap in total degree between {kPrev} and {k}.")
			differentials.append(self._total_differential(k, kPrev, diagonalOnly))
		return ChainComplex(chains, differentials)

	def total_complex(self) -> ChainComplex:
		"""
		Builds the total chain complex. The chains are the direct sums of diagonal object and
		the differentials are the d maps of the grid:
			X = [X_0, X_1, X_2, X_3, X_4]
				X_k = X_{k,0} (+) X_{k-1,1} (+) X_{k-2,2} (+) X_{k-3,3}
			d^X_k, in the row order (y=3,2,1,0), is the block matrix with entry
			(targetRow, sourceCol) = d^{ySource - yTarget} whenever 0 <= ySource - yTarget <= 3,
			i.e. d0 on the block diagonal and d1/d2/d3 strictly below it.
		"""
		return self._total_complex(diagonalOnly=False)

	def _assemble_homotopy_section(self, cls, Y, component) -> HomotopySectionRetraction:
		"""
		Shared assembly behind special_deformation_retract()/homotopy_section_from_grid(): both
		build the block-diagonal total complex's homotopy section as the row-by-row block sum of a
		(projection, inclusion, homotopy) triple per grid position - only where that triple comes
		from differs (canonical homology data vs a caller-supplied homSec dict). Constructing cls
		(HomotopySectionRetraction or SpecialDeformationRetract) does the actual validation.

		PARAMETERS
			cls (type): HomotopySectionRetraction or SpecialDeformationRetract
			Y (ChainComplex): block-diagonal total complex of the second layer
			component (Callable[[int, int, str], Morphism]): component(x, y, kind) for
				kind in {"projection", "inclusion", "homotopy"}, the corresponding Morphism at
				grid position (x, y) (zero-padded for missing positions)
		RETURN
			sdrData (HomotopySectionRetraction): built via cls
		"""
		X = self._total_complex(diagonalOnly=True)
		morphismCls = self._morphism_class()

		def block_sum(k, kind):
			pieces = [component(k - row, row, kind) for row in _ROWS_DESC]
			if morphismCls is SymbolicMorphism:
				# MatrixMorphism.diagonal, not the oplus fold below: keeps these row components
				# (each only ever mapping a row to that same row) in the same sympy-matrix
				# representation as the block_morphism-built differentials they get composed
				# with in Perturbation, instead of SymbolicMorphism's own unsimplified oplus form.
				return MatrixMorphism.diagonal(pieces)
			total = pieces[0]
			for piece in pieces[1:]:
				total = total.oplus(piece)
			return total

		totalDegrees = self._total_degrees()
		projectionMorphisms = [block_sum(k, "projection") for k in totalDegrees]
		inclusionMorphisms = [block_sum(k, "inclusion") for k in totalDegrees]
		homotopyMorphisms = [block_sum(k, "homotopy") for k in totalDegrees[:-1]]

		projection = ChainMorphism(X, Y, projectionMorphisms)
		inclusion = ChainMorphism(Y, X, inclusionMorphisms)
		return cls(projection, inclusion, homotopyMorphisms)

	def special_deformation_retract(self) -> SpecialDeformationRetract:
		"""
		Builds the 'canonical' special deformation retract of the block-diagonal complex (the
		total complex restricted to its d0-only, same-row entries) onto the block-diagonal second
		layer (whose own d0 is always zero) - i.e. the product, row by row, of each row's own
		canonical homotopy. apply_hpl() then perturbs this by the off-diagonal d1+d2+d3 part of
		the true total differential to get the retract for the actual total_complex().
			X = block-diagonal complex of the grid
			Y = block-diagonal complex of the second layer grid
			projection = block-diagonal (per row) sum of each row's canonical homology projection
				p_k = p_{k,3} (+) p_{k-1,2} (+) p_{k-2,1} (+) p_{k-3,0}
			inclusion = block-diagonal (per row) sum of each row's canonical homology inclusion
				i_k = i_{k,3} (+) i_{k-1,2} (+) i_{k-2,1} (+) i_{k-3,0}
			homotopy = block-diagonal (per row) sum of each row's canonical contracting homotopy
				h_k = h_{k,3} (+) h_{k-1,2} (+) h_{k-2,1} (+) h_{k-3,0}

		RETURN
			sdrData (SpecialDeformationRetract): (X, Y, projection, inclusion, homotopy)
		"""
		Y = self.second_layer()._total_complex(diagonalOnly=True)
		morphismCls = self._morphism_class()
		objectCls = self._object_class()

		rowComplexes, rowStart, rowHomotopy = {}, {}, {}
		for row in _ROWS_DESC:
			bounds = self._row_bounds(row)
			if bounds is None:
				continue
			rowComplexes[row] = self.rows(row)
			rowStart[row] = bounds[0]
			rowHomotopy[row] = rowComplexes[row].canonical_homotopy()

		def component(x, y, kind):
			if y not in rowComplexes:
				zeroObj = objectCls.zero()
				return morphismCls.zero(zeroObj, zeroObj)
			rowComplex = rowComplexes[y]
			i = x - rowStart[y]
			if kind == "projection":
				return rowComplex.homology_projection(i)
			if kind == "inclusion":
				return rowComplex.homology_inclusion(i)
			homotopyList = rowHomotopy[y]
			if 0 <= i < len(homotopyList):
				return homotopyList[i]
			return morphismCls.zero(rowComplex.chain(i), rowComplex.chain(i + 1))

		return self._assemble_homotopy_section(SpecialDeformationRetract, Y, component)

	def homotopy_section_from_grid(self, homSec: dict[tuple[int, int], list[Morphism]]) -> HomotopySectionRetraction:
		"""
		Gets all the data needed to build homotopy equivalence to the second layer of grid. Checks first that the
		data is a valid homotopy section. For this it build the homotopy section data of the total complex and returns
		this data as a HomotopySectionRetraction object.

		Y's objects are taken directly from homSec's own projection targets (dY0 is always the zero
		map - the diagonalOnly=True second layer never needs anything beyond that, see
		second_layer()) rather than from self.second_layer(), which would require literal homology
		and is unavailable outside VectorSpaceF2; this way the method works for any category.

		PARAMETERS
			homSec (dict[tuple[int, int], list[Morphism]]): dictionary of homotopy section data for each entry in the grid,
				where each entry is a list of three morphisms: (projection, inclusion, homotopy) for that entry.
		RETURNS
			HomotopySectionRetraction: object containing the homotopy section data for the total complex of the grid.
		"""
		morphismCls = self._morphism_class()
		kindIndex = {"projection": 0, "inclusion": 1, "homotopy": 2}

		def entry(x, y):
			if (x, y) not in homSec:
				raise ValueError(f"homSec is missing an entry for grid position {(x, y)}.")
			return homSec[(x, y)]

		def Yobj_at(x, y):
			return entry(x, y)[kindIndex["projection"]].target if (x, y) in self.grid else self._object_class().zero()

		def component(x, y, kind):
			if (x, y) in self.grid:
				return entry(x, y)[kindIndex[kind]]
			# (x, y) itself is off-grid (implicitly zero), but for "homotopy" the target
			# (x+1, y) may still be a real, non-zero entry - use _object_at on both sides
			# (matching ChainComplex.chain()'s own padding) rather than assuming (0, 0).
			Xobj = self._object_at((x, y))
			if kind == "projection":
				return morphismCls.zero(Xobj, Yobj_at(x, y))
			if kind == "inclusion":
				return morphismCls.zero(Yobj_at(x, y), Xobj)
			return morphismCls.zero(Xobj, self._object_at((x + 1, y)))

		totalDegrees = self._total_degrees()
		YpartsByDegree = {k: [Yobj_at(k - row, row) for row in _ROWS_DESC] for k in totalDegrees}
		Ychains = [_fold_oplus(YpartsByDegree[k]) for k in totalDegrees]
		if morphismCls is SymbolicMorphism:
			# MatrixMorphism.zero_blocks (not morphismCls.zero) for the symbolic case: these
			# differentials get .plus()-ed with real MatrixMorphism entries in
			# Perturbation._apply_hpl (d'_Y = d_Y + p*sigma*i), and a plain SymbolicMorphism.zero()
			# on that side of plus() doesn't know how to add a MatrixMorphism - zero_blocks also
			# keeps the fixed 4-row block shape that those MatrixMorphism entries have, which
			# zero(Ychains[i+1], Ychains[i]) couldn't guarantee once folding an oplus with a
			# genuinely zero row has already collapsed that row out of Ychains.
			Ydifferentials = [
				MatrixMorphism.zero_blocks(YpartsByDegree[totalDegrees[i + 1]], YpartsByDegree[totalDegrees[i]])
				for i in range(len(Ychains) - 1)
			]
		else:
			Ydifferentials = [morphismCls.zero(Ychains[i + 1], Ychains[i]) for i in range(len(Ychains) - 1)]
		Y = ChainComplex(Ychains, Ydifferentials)

		return self._assemble_homotopy_section(HomotopySectionRetraction, Y, component)

	def apply_hpl(self, homSec: dict[tuple[int, int], list[Morphism]] = None) -> Perturbation:
		"""
		Builds the perturbed special deformation retract by applying the homological perturbation lemma to
		special deformation retract. Method falls back to the implementation in 'homology.py'.

		The perturbation is exactly the off-diagonal part of the true total differential that the
		block-diagonal special_deformation_retract() left out: delta = d^{total_complex} - d^{block-diagonal}.

		PARAMETERS
			homSec (dict[tuple[int, int], list[Morphism]], optional): if given, per-position
				(projection, inclusion, homotopy) data used to build the starting homotopy section
				via homotopy_section_from_grid(); if None (default), the canonical
				special_deformation_retract() is used instead.
		RETURN
			sdrPert (Perturbation)
		"""
		sdr = self.special_deformation_retract() if homSec is None else self.homotopy_section_from_grid(homSec)
		X0 = sdr.section.source
		fullX = self.total_complex()
		perturbation = [fullX.differential(i).minus(X0.differential(i)) for i in range(len(X0.chains) - 1)]
		return Perturbation(sdr, perturbation)

	def vectorspacesf2(self) -> Grid:
		"""
		Converts a grid built over the LaurentRing category to the corresponding grid over
		VectorSpaceF2, by applying LaurentRing.vectorspacesf2()/LaurentRingMorphism.vectorspacesf2()
		to every object/morphism entry. Only implemented for grids of LaurentRing/LaurentRingMorphism.

		RETURN
			grid (Grid): the same grid, translated into VectorSpaceF2/VectorSpaceMorphismF2
		"""
		if self._morphism_class() is not LaurentRingMorphism:
			raise ValueError(
				f"vectorspacesf2() only implemented for LaurentRingMorphism grids, got {self._morphism_class().__name__}."
			)
		newGrid = {
			key: [entry[0].vectorspacesf2()] + [d.vectorspacesf2() for d in entry[1:]]
			for key, entry in self.grid.items()
		}
		return Grid(newGrid)


def assert_hpl_consistent(X, sdrPert):
	"""
	Asserts that X.vectorspacesf2().apply_hpl() agrees with sdrPert (X.apply_hpl() over the
	Laurent-ring category) -- i.e. that reducing to vector spaces over F2 commutes with applying
	the homotopy perturbation lemma.
	"""
	XVec = X.vectorspacesf2()
	XVecSdr = XVec.apply_hpl()
	assert XVecSdr.projection.source.compare(sdrPert.projection.source.vectorspacesf2()), "X complex does not agree."
	assert XVecSdr.projection.target.compare(sdrPert.projection.target.vectorspacesf2()), "Y complex does not agree."
	assert XVecSdr.inclusion.compare(sdrPert.inclusion.vectorspacesf2()), "Inclusion do not agree."
	assert XVecSdr.pProjection.source.compare(sdrPert.pProjection.source.vectorspacesf2()), "Perturbed X complex does not agree."
	assert XVecSdr.pProjection.target.compare(sdrPert.pProjection.target.vectorspacesf2()), "Perturbed Y complex does not agree."
	assert XVecSdr.pInclusion.compare(sdrPert.pInclusion.vectorspacesf2()), "Perturbed inclusions do not agree."
