from __future__ import annotations


class Object():
    """
    Abstract object of a category, implemented by e.g. VectorSpaceF2, LaurentRing and ChainComplex.
    """
    def __init__(self):
        """
        Not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    @classmethod
    def identity(cls):
        """
        The unit object, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    @classmethod
    def zero(cls):
        """
        The zero object, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    @property
    def object(self) -> Object:
        """
        The underlying data, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    def _check_structure(self):
        """
        Checks the consistency of the data, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    # direct sums
    def oplus(self, other: Object) -> Object:
        """
        Direct sum with other, not implemented in the abstract class.

        PARAMETERS
            other (Object): the second summand
        RETURN
            sum (Object): self (+) other
        """
        raise ValueError("Not implemented.")

    @staticmethod
    def fold_oplus(blocks: list[Object]) -> Object:
        """
        Direct sum of a list of objects, from left to right.

        PARAMETERS
            blocks (list[Object]): the summands, at least one
        RETURN
            sum (Object): blocks[0] (+) blocks[1] (+) ...
        """
        total = blocks[0]
        for block in blocks[1:]:
            total = total.oplus(block)
        return total

    # tensor products
    def otimes(self, other: Object) -> Object:
        """
        Tensor product with other, not implemented in the abstract class.

        PARAMETERS
            other (Object): the second factor
        RETURN
            product (Object): self (x) other
        """
        raise ValueError("Not implemented.")

    @staticmethod
    def fold_otimes(blocks: list[Object]) -> Object:
        """
        Tensor product of a list of objects, from left to right.

        PARAMETERS
            blocks (list[Object]): the factors, at least one
        RETURN
            product (Object): blocks[0] (x) blocks[1] (x) ...
        """
        total = blocks[0]
        for block in blocks[1:]:
            total = total.otimes(block)
        return total

    # comparison and duality
    def is_zero(self) -> bool:
        """
        Whether this is the zero object, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    def compare(self, other: Object) -> bool:
        """
        Whether self and other are equal, not implemented in the abstract class.

        PARAMETERS
            other (Object): the object to compare with
        RETURN
            equal (bool): True if they agree
        """
        raise ValueError("Not implemented.")

    def dual(self) -> Object:
        """
        The dual object, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")


class Morphism():
    """
    Abstract morphism source -> target of a category. The block constructions (injections, projections, block
    morphisms) are built generically from identity, zero, oplus, plus and times.
    """
    # whether equalities of morphisms can be checked, False e.g. for purely symbolic morphisms
    verifiable = True

    def __init__(self, source: Object, target: Object, morphism):
        """
        Not implemented in the abstract class.

        PARAMETERS
            source (Object): the source
            target (Object): the target
            morphism: the underlying data, e.g. a matrix
        """
        raise ValueError("Not implemented.")

    @classmethod
    def identity(cls, sourcetarget: Object) -> Morphism:
        """
        The identity of an object, not implemented in the abstract class.

        PARAMETERS
            sourcetarget (Object): source and target
        RETURN
            identity (Morphism): id
        """
        raise ValueError("Not implemented.")

    @classmethod
    def zero(cls, source=None, target=None) -> Morphism:
        """
        The zero morphism source -> target, not implemented in the abstract class.

        PARAMETERS
            source (Object | None): the source, the zero object if None
            target (Object | None): the target, the zero object if None
        RETURN
            zero (Morphism): 0
        """
        raise ValueError("Not implemented.")

    @property
    def morphism(self):
        """
        The underlying data, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    def _check_structure(self):
        """
        Checks the consistency of the data, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    def kind(self):
        """
        The kind of the morphism, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    # arithmetic
    def plus(self, other: Morphism) -> Morphism:
        """
        Sum with other, not implemented in the abstract class.

        PARAMETERS
            other (Morphism): morphism with the same source and target
        RETURN
            sum (Morphism): self + other
        """
        raise ValueError("Not implemented.")

    def minus(self, other: Morphism) -> Morphism:
        """
        Difference with other, not implemented in the abstract class.

        PARAMETERS
            other (Morphism): morphism with the same source and target
        RETURN
            difference (Morphism): self - other
        """
        raise ValueError("Not implemented.")

    def times(self, other: Morphism) -> Morphism:
        """
        Composition with other, applied first, not implemented in the abstract class.

        PARAMETERS
            other (Morphism): morphism whose target is the source of self
        RETURN
            composition (Morphism): self . other
        """
        raise ValueError("Not implemented.")

    # direct sums and block morphisms
    def oplus(self, other: Morphism) -> Morphism:
        """
        Direct sum with other, not implemented in the abstract class.

        PARAMETERS
            other (Morphism): the second summand
        RETURN
            sum (Morphism): self (+) other
        """
        raise ValueError("Not implemented.")

    @staticmethod
    def fold_oplus(pieces: list[Morphism]) -> Morphism:
        """
        Direct sum of a list of morphisms, from left to right, mirroring Object.fold_oplus.

        PARAMETERS
            pieces (list[Morphism]): the summands, at least one
        RETURN
            sum (Morphism): pieces[0] (+) pieces[1] (+) ...
        """
        total = pieces[0]
        for piece in pieces[1:]:
            total = total.oplus(piece)
        return total

    @classmethod
    def _injections(cls, blocks: list[Object]) -> list[Morphism]:
        """
        The injections iota_i: blocks[i] -> oplus(blocks), built from identity, zero and oplus.

        PARAMETERS
            blocks (list[Object]): the summands
        RETURN
            injections (list[Morphism]): one per summand
        """
        injections = []
        for index in range(len(blocks)):
            pieces = [
                cls.identity(obj) if i == index else cls.zero(target=obj)
                for i, obj in enumerate(blocks)
            ]
            injections.append(cls.fold_oplus(pieces))
        return injections

    @classmethod
    def _projections(cls, blocks: list[Object]) -> list[Morphism]:
        """
        The projections pi_i: oplus(blocks) -> blocks[i], mirroring _injections.

        PARAMETERS
            blocks (list[Object]): the summands
        RETURN
            projections (list[Morphism]): one per summand
        """
        projections = []
        for index in range(len(blocks)):
            pieces = [
                cls.identity(obj) if i == index else cls.zero(source=obj)
                for i, obj in enumerate(blocks)
            ]
            projections.append(cls.fold_oplus(pieces))
        return projections

    @classmethod
    def _block_morphism(cls, sourceBlocks: list[Object], targetBlocks: list[Object], entries: dict) -> Morphism:
        """
        The morphism oplus(sourceBlocks) -> oplus(targetBlocks) with the given blocks, as sum of iota_i . entry . pi_j.

        PARAMETERS
            sourceBlocks (list[Object]): the summands of the source
            targetBlocks (list[Object]): the summands of the target
            entries (dict): {(i, j): sourceBlocks[j] -> targetBlocks[i]}, missing entries are zero
        RETURN
            block (Morphism): the block morphism
        """
        sourceObj = Object.fold_oplus(sourceBlocks)
        targetObj = Object.fold_oplus(targetBlocks)
        injections = cls._injections(targetBlocks)
        projections = cls._projections(sourceBlocks)

        total = cls.zero(sourceObj, targetObj)
        for (i, j), component in entries.items():
            total = total.plus(injections[i].times(component.times(projections[j])))
        return total

    @classmethod
    def oplusblock(cls, morphisms: list[list[Morphism]]) -> Morphism:
        """
        The block morphism (+)_i source_i -> (+)_j target_j of a dense matrix of morphisms. Raises a ValueError if the
        sources of a column or the targets of a row disagree.

        PARAMETERS
            morphisms (list[list[Morphism]]): morphisms[j][i]: source_i -> target_j
        RETURN
            block (Morphism): the block morphism
        """
        numTargets = len(morphisms)
        numSources = len(morphisms[0])

        sources = [morphisms[0][i].source for i in range(numSources)]
        targets = [morphisms[j][0].target for j in range(numTargets)]

        for j in range(numTargets):
            for i in range(numSources):
                entry = morphisms[j][i]
                if not entry.source.compare(sources[i]):
                    raise ValueError(f"morphisms[{j}][{i}].source must match the shared source of column {i}.")
                if not entry.target.compare(targets[j]):
                    raise ValueError(f"morphisms[{j}][{i}].target must match the shared target of row {j}.")

        entries = {(j, i): morphisms[j][i] for j in range(numTargets) for i in range(numSources)}
        return cls._block_morphism(sources, targets, entries)

    @classmethod
    def block(cls, morphisms: list[list[Morphism]]) -> Morphism:
        """
        The block morphism (+)_j source_j -> (+)_i target_i of a matrix of morphisms, where zero blocks can be given
        as the literal 0. Unlike oplusblock, the sources and targets are inferred from the nonzero entries, so every
        row and column needs at least one.

        PARAMETERS
            morphisms (list[list[Morphism]]): morphisms[i][j]: source_j -> target_i, or 0
        RETURN
            block (Morphism): (+)_j source_j -> (+)_i target_i
        """
        numRows = len(morphisms)
        numCols = len(morphisms[0]) if numRows else 0
        if any(len(row) != numCols for row in morphisms):
            raise ValueError("All rows of the block matrix must have the same number of columns.")

        sourceBlocks = [None] * numCols
        targetBlocks = [None] * numRows
        for i, row in enumerate(morphisms):
            for j, entry in enumerate(row):
                if entry == 0:
                    continue
                if sourceBlocks[j] is None:
                    sourceBlocks[j] = entry.source
                elif not sourceBlocks[j].compare(entry.source):
                    raise ValueError(f"Inconsistent source for column {j}: blocks disagree on source_j.")
                if targetBlocks[i] is None:
                    targetBlocks[i] = entry.target
                elif not targetBlocks[i].compare(entry.target):
                    raise ValueError(f"Inconsistent target for row {i}: blocks disagree on target_i.")

        if any(block is None for block in sourceBlocks):
            raise ValueError("Cannot infer source_j for a column that is entirely zero.")
        if any(block is None for block in targetBlocks):
            raise ValueError("Cannot infer target_i for a row that is entirely zero.")

        entries = {
            (i, j): morphisms[i][j]
            for i in range(numRows) for j in range(numCols) if morphisms[i][j] != 0
        }
        return cls._block_morphism(sourceBlocks, targetBlocks, entries)

    # tensor products
    def otimes(self, other: Morphism) -> Morphism:
        """
        Tensor product with other, not implemented in the abstract class.

        PARAMETERS
            other (Morphism): the second factor
        RETURN
            product (Morphism): self (x) other
        """
        raise ValueError("Not implemented.")

    @staticmethod
    def fold_otimes(pieces: list[Morphism]) -> Morphism:
        """
        Tensor product of a list of morphisms, from left to right, mirroring Object.fold_otimes.

        PARAMETERS
            pieces (list[Morphism]): the factors, at least one
        RETURN
            product (Morphism): pieces[0] (x) pieces[1] (x) ...
        """
        total = pieces[0]
        for piece in pieces[1:]:
            total = total.otimes(piece)
        return total

    # comparison
    def compare(self, other: Morphism) -> bool:
        """
        Whether self and other are equal, not implemented in the abstract class.

        PARAMETERS
            other (Morphism): the morphism to compare with
        RETURN
            equal (bool): True if they agree
        """
        raise ValueError("Not implemented.")

    def is_zero(self) -> bool:
        """
        Whether this is the zero morphism, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    def is_empty(self) -> bool:
        """
        Whether source or target is the zero object, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    # kernels, images and their splittings
    def kernel(self) -> Morphism:
        """
        The inclusion of the kernel, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    def image(self) -> Morphism:
        """
        The inclusion of the image, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    def kernel_coimage_split(self) -> tuple[Morphism, Morphism, Morphism, Morphism]:
        """
        The splitting of the source into kernel and coimage, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    def image_cokernel_split(self) -> tuple[Morphism, Morphism, Morphism, Morphism]:
        """
        The splitting of the target into image and cokernel, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")

    # duality
    def dual(self) -> Morphism:
        """
        The dual morphism, not implemented in the abstract class.
        """
        raise ValueError("Not implemented.")
