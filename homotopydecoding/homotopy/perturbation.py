from __future__ import annotations
from ..category.category import Object
from .homotopy import HomotopySectionRetraction


class Perturbation(Object):
    """
    Perturbation data of a homotopy section ((X, d_X), (Y, d_Y), p, i, h) by delta, and the perturbed homotopy section
    ((X, d_X + delta), (Y, d_Y + p sigma i), p + p sigma h, i + h sigma i, h + h sigma h) of the homological
    perturbation lemma, with sigma = sum_k (delta h)^k delta.
    """
    def __init__(self, homotopySection: HomotopySectionRetraction, perturbation: list[Morphism]):
        """
        Computes sigma and the perturbed homotopy section.

        PARAMETERS
            homotopySection (HomotopySectionRetraction): ((X, d_X), (Y, d_Y), p, i, h)
            perturbation (list[Morphism]): delta_{i+1}: X_{i+1} -> X_i, indexed as ChainComplex.differentials
        """
        self.homotopySection = homotopySection
        self.perturbation = perturbation
        self._compute_sigma()
        self._apply_hpl()

    @property
    def projection(self):
        """
        RETURN
            projection (ChainMorphism): p of the unperturbed homotopy section
        """
        return self.homotopySection.section

    @property
    def inclusion(self):
        """
        RETURN
            inclusion (ChainMorphism): i of the unperturbed homotopy section
        """
        return self.homotopySection.retraction

    @property
    def homotopy(self):
        """
        RETURN
            homotopy (list[Morphism]): h of the unperturbed homotopy section
        """
        return self.homotopySection.homotopy

    @property
    def pProjection(self):
        """
        RETURN
            projection (ChainMorphism): p' of the perturbed homotopy section
        """
        return self.perturbedHomotopySection.section

    @property
    def pInclusion(self):
        """
        RETURN
            inclusion (ChainMorphism): i' of the perturbed homotopy section
        """
        return self.perturbedHomotopySection.retraction

    @property
    def pHomotopy(self):
        """
        RETURN
            homotopy (list[Morphism]): h' of the perturbed homotopy section
        """
        return self.perturbedHomotopySection.homotopy

    # homological perturbation lemma
    def _perturbation_map(self, i: int) -> Morphism:
        """
        delta_{i+1}: X_{i+1} -> X_i, the zero map for i outside the given perturbation, as ChainComplex.differential.

        PARAMETERS
            i (int): degree of the target
        RETURN
            delta (Morphism): the perturbation in that degree
        """
        if 0 <= i < len(self.perturbation):
            return self.perturbation[i]
        X = self.homotopySection.section.source
        morphismCls = type(self.perturbation[0]) if self.perturbation else self.homotopySection.section._morphism_class()
        return morphismCls.zero(X.chain(i + 1), X.chain(i))

    def _small_perturbation(self):
        """
        Placeholder for checking that 1 - delta h is invertible, which always holds for chain complexes of finite length.
        """
        pass

    def _compute_sigma(self):
        """
        Computes sigma_{i+1} = sum_k (delta h)^k delta_{i+1}: X_{i+1} -> X_i, stopping once the terms vanish. Raises a
        ValueError if they do not vanish within 100 iterations.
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
        Applies the homological perturbation lemma, storing the perturbed homotopy section in perturbedHomotopySection.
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
