from __future__ import annotations
from ..category.category import Morphism, Object
from ..category.chaincomplex import ChainComplex, ChainMorphism
from .homotopy import HomotopySectionRetraction, SpecialDeformationRetract
from .perturbation import Perturbation
from ..category.laurentring import LaurentRingMorphism
from ..category.symbols import SymbolicObject, SymbolicMorphism, MatrixMorphism
from ..category.vectorspacef2 import VectorSpaceF2, VectorSpaceMorphismF2

# rows of a grid, in the order of the blocks of the total complex
_ROWS_DESC = (3, 2, 1, 0)


class Grid():
    """
    Grid of objects X_{x,y} in the rows y = 3, 2, 1, 0 of a height-4 mapping cone, with the maps d0: X_{x,y} -> X_{x-1,y},
    d1: -> X_{x,y-1}, d2: -> X_{x+1,y-2} and d3: -> X_{x+2,y-3}. Its total complex is reduced to the homology of the
    rows by the homological perturbation lemma.
    """
    def __init__(self, grid: dict):
        """
        Stores the entries, replaces maps given as 0 by zero morphisms and checks the structure.

        PARAMETERS
            grid (dict[tuple[int, int], list]): (x, y) -> [X_{x,y}, d0, d1, d2, d3], each map a Morphism or 0
        """
        self.grid = dict(grid)
        self._resolve_zero_maps()
        self._check_structure()

    @classmethod
    def zero(cls) -> Grid:
        """
        RETURN
            zero (Grid): the grid without entries
        """
        return cls({})

    def _resolve_zero_maps(self):
        """
        Replaces every map given as the literal 0 by the zero morphism from its object to the object at its target,
        which is the zero object for missing positions.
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
        """
        RETURN
            objectCls (type): the class of the objects of the grid
        """
        if not self.grid:
            raise ValueError("Cannot infer the object type: this grid has no entries.")
        return type(next(iter(self.grid.values()))[0])

    def _morphism_class(self):
        """
        The class of the first actual Morphism among all maps, since some may still be the literal 0. Falls back to the
        object class for grids of only zero maps over F2 or the symbolic category.

        RETURN
            morphismCls (type): subclass of Morphism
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

    def _check_structure(self):
        """
        Checks that every map goes from its object to the object at its target, and that d0 d0 = 0 if the category can
        verify it. Raises a ValueError otherwise.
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

    # access to the entries
    def d_indices(self, index: tuple) -> tuple:
        """
        The target positions of d0, d1, d2 and d3 at a position.

        PARAMETERS
            index (tuple[int, int]): position (x, y)
        RETURN
            targets (tuple): (x-1, y), (x, y-1), (x+1, y-2), (x+2, y-3)
        """
        x, y = index
        return (x - 1, y), (x, y - 1), (x + 1, y - 2), (x + 2, y - 3)

    def _object_at(self, key: tuple) -> Object:
        """
        PARAMETERS
            key (tuple[int, int]): position (x, y)
        RETURN
            object (Object): X_key, the zero object for missing positions
        """
        if key in self.grid:
            return self.grid[key][0]
        return self._object_class().zero()

    def _morphism_at(self, key: tuple, index: int) -> Morphism:
        """
        PARAMETERS
            key (tuple[int, int]): position (x, y)
            index (int): 0, 1, 2 or 3 for d0, d1, d2, d3
        RETURN
            morphism (Morphism): d{index} at key, the zero morphism for missing positions
        """
        if key in self.grid:
            return self.grid[key][1 + index]
        target = self.d_indices(key)[index]
        return self._morphism_class().zero(self._object_at(key), self._object_at(target))

    def add_item(self, key, item):
        """
        Adds an entry, raises a ValueError if the position is already taken.

        PARAMETERS
            key (tuple[int, int]): position (x, y)
            item (list): [X_{x,y}, d0, d1, d2, d3]
        """
        if key in self.grid:
            raise ValueError(f"Grid already has an entry at {key}.")
        self.grid[key] = item

    def get_item(self, key):
        """
        PARAMETERS
            key (tuple[int, int]): position (x, y)
        RETURN
            item (list | None): [X_{x,y}, d0, d1, d2, d3], None for missing positions
        """
        return self.grid.get(key)

    def delete_item(self, key):
        """
        Deletes the entry at key if there is one.

        PARAMETERS
            key (tuple[int, int]): position (x, y)
        RETURN
            item (list | None): the deleted entry, None for missing positions
        """
        return self.grid.pop(key, None)

    # rows and columns as chain complexes
    def _row_bounds(self, row: int):
        """
        PARAMETERS
            row (int): y
        RETURN
            bounds (tuple[int, int] | None): (min x, max x) of the entries of the row, None if it is empty
        """
        xs = [x for (x, y) in self.grid if y == row]
        return (min(xs), max(xs)) if xs else None

    def rows(self, row: int) -> ChainComplex:
        """
        The chain complex of a row, with the objects X_{x,y} from its smallest x upwards and the maps d0.

        PARAMETERS
            row (int): y
        RETURN
            complex (ChainComplex): the row
        """
        bounds = self._row_bounds(row)
        if bounds is None:
            raise ValueError(f"No entries for row {row}.")
        lo, hi = bounds
        chains = [self._object_at((x, row)) for x in range(lo, hi + 1)]
        differentials = [self._morphism_at((x, row), 0) for x in range(lo + 1, hi + 1)]
        return ChainComplex(chains, differentials)

    def _col_bounds(self, col: int):
        """
        PARAMETERS
            col (int): x
        RETURN
            bounds (tuple[int, int] | None): (min y, max y) of the entries of the column, None if it is empty
        """
        ys = [y for (x, y) in self.grid if x == col]
        return (min(ys), max(ys)) if ys else None

    def columns(self, col: int) -> ChainComplex:
        """
        The chain complex of a column, with the objects X_{x,y} from its smallest y upwards and the maps d1.

        PARAMETERS
            col (int): x
        RETURN
            complex (ChainComplex): the column
        """
        bounds = self._col_bounds(col)
        if bounds is None:
            raise ValueError(f"No entries for column {col}.")
        lo, hi = bounds
        chains = [self._object_at((col, y)) for y in range(lo, hi + 1)]
        differentials = [self._morphism_at((col, y), 1) for y in range(lo + 1, hi + 1)]
        return ChainComplex(chains, differentials)

    # second layer: the homology of the rows
    def second_layer(self) -> Grid:
        """
        The grid of the row homologies Y_{x,y} = H_x(X_y), with maps p . d . i through the homology inclusion i and
        projection p. dY0 is always zero, since d0 maps cycles to boundaries.

        RETURN
            grid (Grid): the second layer
        """
        rowsPresent = sorted({y for (_, y) in self.grid})
        rowComplexes = {y: self.rows(y) for y in rowsPresent}
        rowStart = {y: self._row_bounds(y)[0] for y in rowsPresent}
        morphismCls = self._morphism_class()

        def homology_at(x, y):
            """
            H_x(X_y), the zero object for missing rows.
            """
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

    # total complex
    def _total_degrees(self) -> list:
        """
        RETURN
            degrees (list[int]): every total degree x + y of the grid, ascending
        """
        if not self.grid:
            raise ValueError("Cannot build the total complex of an empty grid.")
        return sorted({x + y for (x, y) in self.grid})

    def _total_space(self, k: int) -> Object:
        """
        PARAMETERS
            k (int): total degree
        RETURN
            chain (Object): X_k = (+)_y X_{k-y,y} over the rows y = 3, 2, 1, 0
        """
        return Object.fold_oplus([self._object_at((k - row, row)) for row in _ROWS_DESC])

    def _total_differential(self, k: int, kPrev: int, diagonalOnly: bool) -> Morphism:
        """
        The block differential X_k -> X_kPrev, with d^{ySource - yTarget} in block (targetRow, sourceRow), i.e. d0 on
        the diagonal and d1, d2, d3 below it.

        PARAMETERS
            k (int): total degree of the source
            kPrev (int): total degree of the target, k - 1
            diagonalOnly (bool): only the d0 blocks, for the unperturbed complex
        RETURN
            differential (Morphism): the block differential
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

        return morphismCls._block_morphism(sourceBlocks, targetBlocks, entries)

    def _total_complex(self, diagonalOnly: bool) -> ChainComplex:
        """
        The total complex, raising a ValueError if the total degrees have a gap.

        PARAMETERS
            diagonalOnly (bool): only the d0 blocks, for the unperturbed complex
        RETURN
            complex (ChainComplex): the total complex
        """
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
        The total complex X_k = X_{k,0} (+) X_{k-1,1} (+) X_{k-2,2} (+) X_{k-3,3} with the full block differential, see
        _total_differential.

        RETURN
            complex (ChainComplex): the total complex
        """
        return self._total_complex(diagonalOnly=False)

    # homotopy sections of the total complex and the homological perturbation lemma
    def _assemble_homotopy_section(self, cls, Y, component) -> HomotopySectionRetraction:
        """
        The homotopy section of the block diagonal total complex onto Y, as row by row block sums of the per-position
        (projection, inclusion, homotopy). Constructing cls validates the result.

        PARAMETERS
            cls (type): HomotopySectionRetraction or SpecialDeformationRetract
            Y (ChainComplex): block diagonal total complex of the second layer
            component (Callable[[int, int, str], Morphism]): component(x, y, kind) for kind "projection", "inclusion"
                or "homotopy" at position (x, y), zero for missing positions
        RETURN
            sdrData (HomotopySectionRetraction): built via cls
        """
        X = self._total_complex(diagonalOnly=True)
        morphismCls = self._morphism_class()

        def block_sum(k, kind):
            """
            The block diagonal sum of the components of all rows in total degree k.
            """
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
        The canonical special deformation retract of the block diagonal (d0 only) total complex onto the block diagonal
        second layer, the row by row sum of the canonical retracts of the rows. apply_hpl perturbs it by d1 + d2 + d3.

        RETURN
            sdrData (SpecialDeformationRetract): (projection, inclusion, homotopy)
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
            rowHomotopy[row] = rowComplexes[row].sdr().homotopy

        def component(x, y, kind):
            """
            The canonical projection, inclusion or homotopy of the row y at position x.
            """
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
        The homotopy section of the block diagonal total complex from given per-position homotopy section data. The
        objects of Y are the targets of the given projections, so unlike special_deformation_retract this works in
        every category.

        PARAMETERS
            homSec (dict[tuple[int, int], list[Morphism]]): (x, y) -> [projection, inclusion, homotopy] for every entry
        RETURN
            homotopySection (HomotopySectionRetraction): the homotopy section of the total complex
        """
        morphismCls = self._morphism_class()
        kindIndex = {"projection": 0, "inclusion": 1, "homotopy": 2}

        def entry(x, y):
            """
            The data of homSec at (x, y), raising a ValueError if it is missing.
            """
            if (x, y) not in homSec:
                raise ValueError(f"homSec is missing an entry for grid position {(x, y)}.")
            return homSec[(x, y)]

        def Yobj_at(x, y):
            """
            The target of the projection at (x, y), the zero object for missing positions.
            """
            return entry(x, y)[kindIndex["projection"]].target if (x, y) in self.grid else self._object_class().zero()

        def component(x, y, kind):
            """
            The given projection, inclusion or homotopy at (x, y), zero for missing positions.
            """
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
        Ychains = [Object.fold_oplus(YpartsByDegree[k]) for k in totalDegrees]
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
        Applies the homological perturbation lemma to the homotopy section of the block diagonal total complex, with the
        perturbation delta = d^{total} - d^{block diagonal}.

        PARAMETERS
            homSec (dict[tuple[int, int], list[Morphism]] | None): per-position (projection, inclusion, homotopy) for
                homotopy_section_from_grid, None for special_deformation_retract
        RETURN
            sdrPert (Perturbation): the perturbed homotopy section
        """
        sdr = self.special_deformation_retract() if homSec is None else self.homotopy_section_from_grid(homSec)
        X0 = sdr.section.source
        fullX = self.total_complex()
        perturbation = [fullX.differential(i).minus(X0.differential(i)) for i in range(len(X0.chains) - 1)]
        return Perturbation(sdr, perturbation)

    # reduction to vector spaces over F2
    def vectorspacesf2(self) -> Grid:
        """
        Converts a grid over the Laurent ring category to vector spaces over F2, entry by entry. Only implemented for
        LaurentRingMorphism grids.

        RETURN
            grid (Grid): the same grid over VectorSpaceF2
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
