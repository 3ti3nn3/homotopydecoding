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

    def otimes(self, other: Object) -> Object:
        raise ValueError("Not implemented.")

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

    def otimes(self, other: Morphism) -> Morphism:
        raise ValueError("Not implemented.")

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

    def cokernel(self) -> Morphism:
        raise ValueError("Not implemented.")

    def coimage(self) -> Morphism:
        raise ValueError("Not implemented.")

    def dual(self) -> Morphism:
        raise ValueError("Not implemented.")
