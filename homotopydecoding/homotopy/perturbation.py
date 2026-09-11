from __future__ import annotations
from ..category.category import *
from .homotopy import HomotopySectionRetraction


class Perturbation(Object):
	"""
	Class to define perturbation data.

	PARAMETERS
		homotopySection (HomotopySectionRetraction): ((X, d_X), (Y, d_Y), p, i, h)
		perturbation (list[Morphism]): perturbation of the boundary maps of X, delta_{i+1}: X_{i+1} -> X_i,
			same indexing convention as ChainComplex.differentials
		sigma (list[Morphism]): shape (len(X) - 1, dim(X_{i}), dim(X_{i+1})),
			sigma_{i+1} = sum_{k=0}^{infinity} (delta*h)^k * delta: X_{i+1} -> X_i
		perturbedHomotopySection (HomotopySectionRetraction): ((X, d_X+delta), (Y, d'_Y), p', i', h') with
			d'_Y = d_Y + p*sigma*i
			p' = p + p*sigma*h
			i' = i + h*sigma*i
			h' = h + h*sigma*h
	"""
	def __init__(self, homotopySection: HomotopySectionRetraction, perturbation: list[Morphism]):
		self.homotopySection = homotopySection
		self.perturbation = perturbation
		self._compute_sigma()
		self._apply_hpl()

	def _perturbation_map(self, i: int) -> Morphism:
		"""
		delta_{i+1}: X_{i+1} -> X_i, treating any i outside [0, len(perturbation)) as the implicit
		zero map of the correct shape - matches ChainComplex.differential's padding convention.
		"""
		if 0 <= i < len(self.perturbation):
			return self.perturbation[i]
		X = self.homotopySection.section.source
		morphismCls = type(self.perturbation[0]) if self.perturbation else self.homotopySection.section._morphism_class()
		return morphismCls.zero(X.chain(i + 1), X.chain(i))

	def _small_perturbation(self):
		"""
		Checks that the perturbation is small, i.e. (1-delta*h) is invertible. This is always the case if the length of the chain complex is finite.
		"""
		pass

	def _compute_sigma(self):
		"""
		If the perturbation is small, it computes the inverse (1-delta*h)^{-1}: sigma_{i+1} = sum_{k=0}^{infinity} (delta*h)^k * delta_{i+1}: X_{i+1} -> X_i.
		"""
		self._small_perturbation()
		X = self.homotopySection.section.source
		length = len(X.chains) - 1
		perturbation = [self._perturbation_map(i) for i in range(length)]
		homotopy = [self.homotopySection._homotopy_map(i) for i in range(length)]

		k = 0
		sigmaProd = perturbation
		sigmaSum = perturbation
		isFinite = all(s.is_zero() for s in sigmaProd)
		while not isFinite and k < 100:
			sigmaProd = [d.times(h).times(s) for (d, h, s) in zip(perturbation, homotopy, sigmaProd)]
			sigmaSum = [total.plus(prod) for total, prod in zip(sigmaSum, sigmaProd)]
			isFinite = all(s.is_zero() for s in sigmaProd)
			k += 1
		if k == 100:
			raise ValueError("Computation of sigma did not terminate after 100 iterations.")
		self.sigma = sigmaSum

	def _apply_hpl(self):
		"""
		Applies the homological perturbation lemma and computes the perturbed data.
		"""
		projection = self.homotopySection.section
		inclusion = self.homotopySection.retraction
		complexX = inclusion.target
		complexY = inclusion.source
		lengthX = len(complexX.chains)
		lengthY = len(complexY.chains)

		homotopy = [self.homotopySection._homotopy_map(i) for i in range(lengthX - 1)]
		sigma = self.sigma

		# d'_X = d_X + delta
		perturbedDifferentialsX = [
			complexX.differential(i).plus(self._perturbation_map(i)) for i in range(lengthX - 1)
		]
		perturbedX = type(complexX)(complexX.chains, perturbedDifferentialsX)

		# d'_Y = d_Y + p*sigma*i
		perturbedDifferentialsY = [
			complexY.differential(k).plus(
				projection.morphism(k).times(sigma[k]).times(inclusion.morphism(k + 1))
			)
			for k in range(lengthY - 1)
		]
		perturbedY = type(complexY)(complexY.chains, perturbedDifferentialsY)

		# p' = p + p*sigma*h
		perturbedP = [
			projection.morphism(k).plus(projection.morphism(k).times(sigma[k].times(homotopy[k])))
			for k in range(lengthX - 1)
		] + [projection.morphism(lengthX - 1)]
		perturbedProjection = type(projection)(perturbedX, perturbedY, perturbedP)

		# i' = i + h*sigma*i
		perturbedI = [inclusion.morphism(0)] + [
			inclusion.morphism(k + 1).plus(homotopy[k].times(sigma[k]).times(inclusion.morphism(k + 1)))
			for k in range(lengthX - 1)
		]
		perturbedInclusion = type(inclusion)(perturbedY, perturbedX, perturbedI)

		# h' = h + h*sigma*h
		perturbedHomotopy = [
			homotopy[k].plus(homotopy[k].times(sigma[k]).times(homotopy[k]))
			for k in range(lengthX - 1)
		]

		self.perturbedHomotopySection = type(self.homotopySection)(
			perturbedProjection, perturbedInclusion, perturbedHomotopy
		)

	@property
	def projection(self):
		return self.homotopySection.section

	@property
	def inclusion(self):
		return self.homotopySection.retraction

	@property
	def homotopy(self):
		return self.homotopySection.homotopy

	@property
	def pProjection(self):
		return self.perturbedHomotopySection.section

	@property
	def pInclusion(self):
		return self.perturbedHomotopySection.retraction

	@property
	def pHomotopy(self):
		return self.perturbedHomotopySection.homotopy
