from __future__ import annotations
from ..category.chaincomplex import ChainMorphism, _block_morphism
from ..category.category import *
from ..category.laurentring import LaurentRingMorphism


class HomotopySectionRetraction(Object):
	"""
	Class to define a homotopy section/retraction data.

	PARAMETERS
		section (ChainMorphism): f: A -> B
		retraction (ChainMorphism): g: B -> A
		homotopy (list[Morphism]): homotopy maps, shape (len(A), dim(A_{i+1}), dim(A_{i})),
			h_{i}: A_{i} -> A_{i+1}
	"""
	def __init__(self, section: ChainMorphism, retraction: ChainMorphism, homotopy: list[Morphism]):
		self.section = section
		self.retraction = retraction
		self.homotopy = homotopy

		self._check_structure()

	@classmethod
	def zero(cls, section: ChainMorphism, retraction: ChainMorphism) -> HomotopySectionRetraction:
		"""
		Builds a HomotopySectionRetraction with an all-zero homotopy. It requires thus f*g = id and g*f = id.

		PARAMETERS
			section (ChainMorphism):
			retraction (ChainMorphism):
		RERSULTS
			(HomotopySectionRetraction): all-zero homotopy
		"""
		source = section.source
		morphismCls = section._morphism_class()
		homotopy = [morphismCls.zero(source.chain(i), source.chain(i + 1)) for i in range(len(source.chains) - 1)]
		return cls(section, retraction, homotopy)

	def _homotopy_map(self, i: int) -> Morphism:
		"""
		h_i: A_i -> A_{i+1}, treating any i outside [0, len(homotopy)) as the implicit zero map of
		the correct shape - lets the homotopy condition be checked/composed uniformly at the
		boundary degrees without special-casing them.
		"""
		if 0 <= i < len(self.homotopy):
			return self.homotopy[i]
		source = self.section.source
		morphismCls = type(self.homotopy[0]) if self.homotopy else self.section._morphism_class()
		return morphismCls.zero(source.chain(i), source.chain(i + 1))

	def _check_structure(self):
		"""
		Checks that the source and target of section and retraction agree, that the homotopy map as the expected shapes
		and that the homotopy condition is fulfilled.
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

	def otimes(self, other: HomotopySectionRetraction) -> HomotopySectionRetraction:
		"""
		Tensor product of two homotopy section/retraction data, using the standard bidiagonal
		tensor trick H = h (x) id_{A'} + (g*f) (x) h' - a bidiagonal, not block-diagonal,
		construction, since h is a degree +1 map: a block at total degree k spreads over the two
		different total-degree-(k+1) target blocks (i+1, j) and (i, j+1).

		PARAMETERS
			other (HomotopySectionRetraction): other
		RETURNS
			tensor (HomotopySectionRetraction): tensor product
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

			tensorHomotopy.append(_block_morphism(morphismCls, sourceBlocks, targetBlocks, entries))

		return HomotopySectionRetraction(tensorSection, tensorRetraction, tensorHomotopy)

	def vectorspacesf2(self) -> HomotopySectionRetraction:
		"""
		Converts a homotopy section/retraction built over the LaurentRing category to the
		corresponding data over VectorSpaceF2, by applying ChainMorphism.vectorspacesf2() to
		section/retraction and LaurentRingMorphism.vectorspacesf2() to every homotopy map. Only
		implemented for LaurentRingMorphism section/retraction.

		RETURN
			(HomotopySectionRetraction): the same data, translated into VectorSpaceF2/VectorSpaceMorphismF2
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
	Class to define Special deformation retract.

	PARAMETERS
		inclusion (ChainMorphism): i: Y -> X
		projection (ChainMorphism): p: X -> Y
		homotopy (list[Morphism]): h_{i}: X_{i} -> X_{i+1}, shape (len(X), dim(X_{i+1}), dim(X_{i}))
	"""
	def __init__(self, projection: ChainMorphism, inclusion: ChainMorphism, homotopy: list[Morphism]):
		super().__init__(projection, inclusion, homotopy)

	def _check_structure(self):
		"""
		Checks the five conditions on a spceial deformation retract.

			1. pi = id_Y
			2. hi = 0
			3. ph = 0
			4. hh = 0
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
		return self.section

	@property
	def inclusion(self):
		return self.retraction


class HomotopyEquivalence(Object):
	"""
	Class to define a homotopy equivalence data.

	PARAMETERS
		section (HomotopySectionRetraction): homotopy section data, (f: A -> B, g: B -> A, h_A)
		retraction (HomotopySectionRetration): homotopy retraction data, (g: B -> A, f: A -> B, h_B)
	"""
	def __init__(self, morphismF, morphismG, homotopyA, homotopyB):
		self.section = HomotopySectionRetraction(morphismF, morphismG, homotopyA)
		self.retraction = HomotopySectionRetraction(morphismG, morphismF, homotopyB)

	def otimes(self, other: HomotopyEquivalence) -> HomotopyEquivalence:
		"""
		Tensor product of the homotopy, i.e. given homotopy g*f ~ id_A, f*g ~ id_C and g'*f' ~ id_B, f'*g' ~ id_D, compute
		(g*f) (x) (g'*f') id_{A (x) B}, (f*g) (x) (f'*g') id_{C (x) D}.

		PARAMETERS
			other (HomotopyEquivalence): other homotopy equivalence data to tensor with
		RETURNS
			tensor (HomotopyEquivalence): homotopy equivalence data for the tensor product
		"""
		tensorSection = self.section.otimes(other.section)
		tensorRetraction = self.retraction.otimes(other.retraction)
		return HomotopyEquivalence(
			tensorSection.section, tensorSection.retraction,
			tensorSection.homotopy, tensorRetraction.homotopy,
		)

	def vectorspacesf2(self) -> HomotopyEquivalence:
		"""
		Converts a homotopy equivalence built over the LaurentRing category to the corresponding
		data over VectorSpaceF2, by calling HomotopySectionRetraction.vectorspacesf2() on section
		and retraction. Only implemented for LaurentRingMorphism section/retraction.

		RETURN
			(HomotopyEquivalence): the same data, translated into VectorSpaceF2/VectorSpaceMorphismF2
		"""
		newSection = self.section.vectorspacesf2()
		newRetraction = self.retraction.vectorspacesf2()
		return HomotopyEquivalence(
			newSection.section, newSection.retraction,
			newSection.homotopy, newRetraction.homotopy,
		)

	@property
	def morphismAB(self):
		return self.section.section

	@property
	def morphismBA(self):
		return self.section.retraction

	@property
	def homotopyA(self):
		return self.section.homotopy

	@property
	def homotopyB(self):
		return self.retraction.homotopy
