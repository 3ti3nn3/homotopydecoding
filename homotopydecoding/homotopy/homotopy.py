from __future__ import annotations
from ..category.chaincomplex import ChainMorphism
from ..category.category import Object
from ..category.laurentring import LaurentRingMorphism


class HomotopySectionRetraction(Object):
    """
    Homotopy section data A -f-> B -g-> A with homotopy maps h_i: A_i -> A_{i+1} such that g f - id_A = d h + h d.
    """
    def __init__(self, section: ChainMorphism, retraction: ChainMorphism, homotopy: list[Morphism]):
        """
        Stores the data and checks its structure and the homotopy condition.

        PARAMETERS
            section (ChainMorphism): f: A -> B
            retraction (ChainMorphism): g: B -> A
            homotopy (list[Morphism]): h_i: A_i -> A_{i+1}
        """
        self.section = section
        self.retraction = retraction
        self.homotopy = homotopy

        self._check_structure()

    @classmethod
    def zero(cls, section: ChainMorphism, retraction: ChainMorphism) -> HomotopySectionRetraction:
        """
        Homotopy section data with zero homotopy, which requires g f = id_A.

        PARAMETERS
            section (ChainMorphism): f: A -> B
            retraction (ChainMorphism): g: B -> A
        RETURN
            homotopySection (HomotopySectionRetraction): the data with zero homotopy
        """
        source = section.source
        morphismCls = section._morphism_class()
        homotopy = [morphismCls.zero(source.chain(i), source.chain(i + 1)) for i in range(len(source.chains) - 1)]
        return cls(section, retraction, homotopy)

    def _check_structure(self):
        """
        Checks that sources and targets of section, retraction and homotopy fit, and the homotopy condition
        g f - id = d h + h d if the category can verify it. Raises a ValueError otherwise.
        """
        A = self.section.source
        B = self.section.target
        if not self.retraction.source.compare(B):
            raise ValueError(f"Target {B} of section and source {self.retraction.source} of retraction are not equal.")
        if not self.retraction.target.compare(A):
            raise ValueError(f"Source {A} of section and target {self.retraction.target} of retraction are not equal.")

        for i, h in enumerate(self.homotopy):
            if not h.source.compare(A.chain(i)) or not h.target.compare(A.chain(i + 1)):
                raise ValueError(f"homotopy[{i}] must be a morphism A_{i} -> A_{i + 1}.")

        if not self.section._morphism_class().verifiable:
            return

        gf = self.retraction.times(self.section)
        identityA = ChainMorphism.identity(A)
        lhs = gf.minus(identityA)

        for k in range(len(A.chains)):
            rhs = A.differential(k).times(self._homotopy_map(k)).plus(
                self._homotopy_map(k - 1).times(A.differential(k - 1))
            )
            if not lhs.morphism(k).compare(rhs):
                raise ValueError(f"Homotopy condition g*f - id = dh + hd failed at degree {k}.")

    def _homotopy_map(self, i: int) -> Morphism:
        """
        h_i: A_i -> A_{i+1}, the zero map for i outside the given homotopy, so boundary degrees need no special case.

        PARAMETERS
            i (int): degree of the source
        RETURN
            h (Morphism): the homotopy map in that degree
        """
        if 0 <= i < len(self.homotopy):
            return self.homotopy[i]
        source = self.section.source
        morphismCls = type(self.homotopy[0]) if self.homotopy else self.section._morphism_class()
        return morphismCls.zero(source.chain(i), source.chain(i + 1))

    # constructions: composition, tensor product and reduction to vector spaces over F2
    def compose(self, other: HomotopySectionRetraction) -> HomotopySectionRetraction:
        """
        Composition of A -f1-> B -g1-> A (self) with B -f2-> C -g2-> B (other), i.e. A -f2 f1-> C -g1 g2-> A with
        homotopy h1 + g1 h2 f1. Requires other.section.source = self.section.target.

        PARAMETERS
            other (HomotopySectionRetraction): homotopy section data of the target B of self
        RETURN
            composite (HomotopySectionRetraction): A -> C -> A
        """
        if not self.section.target.compare(other.section.source):
            raise ValueError("Target of self and source of other must agree for composition.")
        section = other.section.times(self.section)
        retraction = self.retraction.times(other.retraction)
        homotopy = [
            self._homotopy_map(k).plus(
                self.retraction.morphism(k + 1).times(other._homotopy_map(k)).times(self.section.morphism(k))
            )
            for k in range(len(self.section.source.chains) - 1)
        ]
        return HomotopySectionRetraction(section, retraction, homotopy)

    def otimes(self, other: HomotopySectionRetraction) -> HomotopySectionRetraction:
        """
        Tensor product of two homotopy section data, with the bidiagonal homotopy H = h (x) id + (g f) (x) h'. Since h
        raises the degree, a block (i, j) maps to the two blocks (i+1, j) and (i, j+1).

        PARAMETERS
            other (HomotopySectionRetraction): the second factor
        RETURN
            tensor (HomotopySectionRetraction): the tensor product
        """
        tensorSection = self.section.otimes(other.section)
        tensorRetraction = self.retraction.otimes(other.retraction)
        morphismCls = self.section._morphism_class()

        A = self.section.source
        Aprime = other.section.source
        selfDegree = len(A.chains)
        otherDegree = len(Aprime.chains)
        tensorDegree = selfDegree + otherDegree - 1

        gf = self.retraction.times(self.section)

        def blocks(k):
            """
            The degrees i of A contributing to total degree k.
            """
            lo, hi = max(0, k - otherDegree + 1), min(selfDegree - 1, k)
            return list(range(lo, hi + 1)) if lo <= hi else []

        tensorHomotopy = []
        for k in range(tensorDegree - 1):
            colBlocks, rowBlocks = blocks(k), blocks(k + 1)
            sourceBlocks = [A.chain(i).otimes(Aprime.chain(k - i)) for i in colBlocks]
            targetBlocks = [A.chain(i).otimes(Aprime.chain(k + 1 - i)) for i in rowBlocks]

            entries = {}
            for colIndex, i in enumerate(colBlocks):
                j = k - i
                if (i + 1) in rowBlocks:                                   # h_i (x) id_{A'_j}
                    rowIndex = rowBlocks.index(i + 1)
                    idAj = morphismCls.identity(Aprime.chain(j))
                    entries[(rowIndex, colIndex)] = self._homotopy_map(i).otimes(idAj)
                if i in rowBlocks:                                          # (g*f)_i (x) h'_j
                    rowIndex = rowBlocks.index(i)
                    entry = gf.morphism(i).otimes(other._homotopy_map(j))
                    if (rowIndex, colIndex) in entries:
                        entries[(rowIndex, colIndex)] = entries[(rowIndex, colIndex)].plus(entry)
                    else:
                        entries[(rowIndex, colIndex)] = entry

            tensorHomotopy.append(morphismCls._block_morphism(sourceBlocks, targetBlocks, entries))

        return HomotopySectionRetraction(tensorSection, tensorRetraction, tensorHomotopy)

    def vectorspacesf2(self) -> HomotopySectionRetraction:
        """
        Converts homotopy section data over the Laurent ring category to vector spaces over F2, map by map. Only
        implemented for LaurentRingMorphism data.

        RETURN
            homotopySection (HomotopySectionRetraction): the same data over VectorSpaceF2
        """
        if self.section._morphism_class() is not LaurentRingMorphism:
            raise ValueError(
                f"vectorspacesf2() only implemented for LaurentRingMorphism homotopy data, got {self.section._morphism_class().__name__}."
            )
        newSection = self.section.vectorspacesf2()
        newRetraction = self.retraction.vectorspacesf2()
        newHomotopy = [h.vectorspacesf2() for h in self.homotopy]
        return HomotopySectionRetraction(newSection, newRetraction, newHomotopy)


class SpecialDeformationRetract(HomotopySectionRetraction):
    """
    Special deformation retract X -p-> Y -i-> X with homotopy h on X, satisfying p i = id_Y, h i = 0, p h = 0 and h h = 0.
    """
    def __init__(self, projection: ChainMorphism, inclusion: ChainMorphism, homotopy: list[Morphism]):
        """
        Stores the data and checks the conditions of a special deformation retract.

        PARAMETERS
            projection (ChainMorphism): p: X -> Y
            inclusion (ChainMorphism): i: Y -> X
            homotopy (list[Morphism]): h_i: X_i -> X_{i+1}
        """
        super().__init__(projection, inclusion, homotopy)

    def _check_structure(self):
        """
        Checks the conditions of HomotopySectionRetraction and p i = id_Y, h i = 0, p h = 0, h h = 0. Raises a ValueError
        otherwise.
        """
        super()._check_structure()
        if not self.section._morphism_class().verifiable:
            return

        projection = self.section
        inclusion = self.retraction
        homotopy = self.homotopy
        identityY = ChainMorphism.identity(projection.target)

        # 1. pi = id_Y
        if not projection.times(inclusion).compare(identityY):
            raise ValueError("Condition 1. pi = id_Y is not satisfied.")

        # 2. hi = 0
        if any(not h.times(i).is_zero() for h, i in zip(homotopy, inclusion.morphisms[:-1])):
            raise ValueError("Condition 2. hi = 0 is not satisfied.")

        # 3. ph = 0
        if any(not p.times(h).is_zero() for p, h in zip(projection.morphisms[1:], homotopy)):
            raise ValueError("Condition 3. ph = 0 is not satisfied.")

        # 4. hh = 0
        if any(not h2.times(h1).is_zero() for h1, h2 in zip(homotopy[:-1], homotopy[1:])):
            raise ValueError("Condition 4. hh = 0 is not satisfied.")

    @property
    def projection(self):
        """
        RETURN
            projection (ChainMorphism): p, stored as section
        """
        return self.section

    @property
    def inclusion(self):
        """
        RETURN
            inclusion (ChainMorphism): i, stored as retraction
        """
        return self.retraction


class HomotopyEquivalence(Object):
    """
    Homotopy equivalence A -f-> B -g-> A, i.e. homotopy section data (f, g, h_A) and (g, f, h_B).
    """
    def __init__(self, morphismF, morphismG, homotopyA, homotopyB):
        """
        Builds and checks both homotopy section data.

        PARAMETERS
            morphismF (ChainMorphism): f: A -> B
            morphismG (ChainMorphism): g: B -> A
            homotopyA (list[Morphism]): homotopy of g f ~ id_A
            homotopyB (list[Morphism]): homotopy of f g ~ id_B
        """
        self.section = HomotopySectionRetraction(morphismF, morphismG, homotopyA)
        self.retraction = HomotopySectionRetraction(morphismG, morphismF, homotopyB)

    @property
    def morphismAB(self):
        """
        RETURN
            f (ChainMorphism): A -> B
        """
        return self.section.section

    @property
    def morphismBA(self):
        """
        RETURN
            g (ChainMorphism): B -> A
        """
        return self.section.retraction

    @property
    def homotopyA(self):
        """
        RETURN
            homotopy (list[Morphism]): homotopy of g f ~ id_A
        """
        return self.section.homotopy

    @property
    def homotopyB(self):
        """
        RETURN
            homotopy (list[Morphism]): homotopy of f g ~ id_B
        """
        return self.retraction.homotopy

    # constructions: tensor product and reduction to vector spaces over F2
    def otimes(self, other: HomotopyEquivalence) -> HomotopyEquivalence:
        """
        Tensor product of two homotopy equivalences, from the tensor products of both homotopy section data.

        PARAMETERS
            other (HomotopyEquivalence): the second factor
        RETURN
            tensor (HomotopyEquivalence): the tensor product
        """
        tensorSection = self.section.otimes(other.section)
        tensorRetraction = self.retraction.otimes(other.retraction)
        return HomotopyEquivalence(
            tensorSection.section, tensorSection.retraction,
            tensorSection.homotopy, tensorRetraction.homotopy,
        )

    def vectorspacesf2(self) -> HomotopyEquivalence:
        """
        Converts a homotopy equivalence over the Laurent ring category to vector spaces over F2. Only implemented for
        LaurentRingMorphism data.

        RETURN
            equivalence (HomotopyEquivalence): the same data over VectorSpaceF2
        """
        newSection = self.section.vectorspacesf2()
        newRetraction = self.retraction.vectorspacesf2()
        return HomotopyEquivalence(
            newSection.section, newSection.retraction,
            newSection.homotopy, newRetraction.homotopy,
        )
