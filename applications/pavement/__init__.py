"""Thermal stresses in an asphalt pavement over daily cycles (see
model.Pavement); python -m applications.pavement: the table of the last
day; python -m applications.pavement.study: local and global
sensitivities of the night tension."""

from applications.pavement.model import Pavement

__all__ = ["Pavement"]
