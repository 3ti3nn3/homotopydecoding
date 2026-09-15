from __future__ import annotations


class Object():
    """
    Class to define an object.
    """
    def __init__(self):
        raise ValueError("Not implemented.")

    @classmethod
    def identity(cls):
        raise ValueError("Not implemented.")

    @classmethod
    def zero(cls):
        raise ValueError("Not implemented.")

    @property
    def object(self) -> Object:
        raise ValueError("Not implemented.")

    def _check_structure(self):
        raise ValueError("Not implemented.")

    def is_zero(self) -> bool:
        raise ValueError("Not implemented.")

    def oplus(self, other: Object) -> Object:
        raise ValueError("Not implemented.")

    @staticmethod
    def fold_oplus(blocks: list[Object]) -> Object:
        total = blocks[0]
        for block in blocks[1:]:
            total = total.oplus(block)
        return total

    def otimes(self, other: Object) -> Object:
        raise ValueError("Not implemented.")

    @staticmethod
    def fold_otimes(blocks: list[Object]) -> Object:
        total = blocks[0]
        for block in blocks[1:]:
            total = total.otimes(block)
        return total

    def compare(self, other: Object) -> bool:
        raise ValueError("Not implemented.")

    def dual(self) -> Object:
        raise ValueError("Not implemented.")


class Morphism():
    """
    Class to define a morphism.
    """
    verifiable = True

    def __init__(self, source: Object, target: Object, morphism):
        raise ValueError("Not implemented.")

    @classmethod
    def identity(cls, sourcetarget: Object) -> Morphism:
        raise ValueError("Not implemented.")

    @classmethod
    def zero(cls, source=None, target=None) -> Morphism:
        raise ValueError("Not implemented.")

    @property
    def morphism(self):
        raise ValueError("Not implemented.")

    def _check_structure(self):
        raise ValueError("Not implemented.")

    def kind(self):
        raise ValueError("Not implemented.")

    def plus(self, other: Morphism) -> Morphism:
        raise ValueError("Not implemented.")

    def minus(self, other: Morphism) -> Morphism:
        raise ValueError("Not implemented.")

    def times(self, other: Morphism) -> Morphism:
        raise ValueError("Not implemented.")

    def oplus(self, other: Morphism) -> Morphism:
        raise ValueError("Not implemented.")

    @staticmethod
    def fold_oplus(pieces: list[Morphism]) -> Morphism:
        """
        Reduces a list of morphisms to their pairwise oplus, mirroring Object.fold_oplus.
        """
        total = pieces[0]
        for piece in pieces[1:]:
            total = total.oplus(piece)
        return total

    def otimes(self, other: Morphism) -> Morphism:
        raise ValueError("Not implemented.")

    @staticmethod
    def fold_otimes(pieces: list[Morphism]) -> Morphism:
        """
        Reduces a list of morphisms to their pairwise otimes, mirroring Object.fold_otimes.
        """
        total = pieces[0]
        for piece in pieces[1:]:
            total = total.otimes(piece)
        return total

    @classmethod
    def _injections(cls, blocks: list[Object]) -> list[Morphism]:
        """
        Injections iota_i: blocks[i] -> oplus(blocks), one per block. Built purely from
        identity/zero/oplus.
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
        Projections pi_i: oplus(blocks) -> blocks[i], the mirror construction of _injections.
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
        Builds oplus(sourceBlocks) -> oplus(targetBlocks) from a sparse {(i, j): Morphism} dict of
        block entries, block (i, j): sourceBlocks[j] -> targetBlocks[i]; missing entries are the
        zero block.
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
        Assembles oplus_i source_i -> oplus_j target_j from a dense matrix of morphisms, block
        (j, i): source_i -> target_j (morphisms[j][i]).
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
        Builds a block morphism from a matrix of blocks: source = (+)_j source_j,
        target = (+)_i target_i, inferring each source_j/target_i from whichever entries in that
        column/row aren't the literal 0 placeholder - unlike oplusblock(), an entirely-zero
        row/column can be skipped without spelling out its shape via cls.zero(...).

        PARAMETERS
            morphisms (list[list[Morphism]]): morphisms[i][j]: source_j -> target_i, or the
                literal 0 for the zero morphism (only skippable if source_j/target_i is
                inferable from another entry in that column/row)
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

    def compare(self, other: Morphism) -> bool:
        raise ValueError("Not implemented.")

    def is_zero(self) -> bool:
        raise ValueError("Not implemented.")

    def is_empty(self) -> bool:
        raise ValueError("Not implemented.")

    def kernel(self) -> Morphism:
        raise ValueError("Not implemented.")

    def image(self) -> Morphism:
        raise ValueError("Not implemented.")

    def kernel_coimage_split(self) -> tuple[Morphism, Morphism, Morphism, Morphism]:
        raise ValueError("Not implemented.")

    def image_cokernel_split(self) -> tuple[Morphism, Morphism, Morphism, Morphism]:
        raise ValueError("Not implemented.")

    def dual(self) -> Morphism:
        raise ValueError("Not implemented.")
