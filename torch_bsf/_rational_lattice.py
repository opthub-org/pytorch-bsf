"""Compute exact cardinal energies for small assembled lattices."""

from collections.abc import Sequence
from fractions import Fraction
from math import comb, factorial, prod

from torch_bsf._kernels.combinatorics import SimploidIndex, _indices
from torch_bsf.core import BezierSpace, Cell

_RATIONAL_LATTICE_CONTROLS = 32
_RATIONAL_LATTICE_TERMS = 1 << 17


def _rational_lattice_within_limits(space: BezierSpace, weights: Sequence[float]) -> bool:
    if space.n_controls > _RATIONAL_LATTICE_CONTROLS:
        return False
    terms = 0
    for cell, weight in zip(space.cells, weights, strict=True):
        width = max(1, cell.width)
        columns = len(cell.controls)
        rows = prod(comb(degree - 1, dimension) for dimension, degree in zip(cell.dimensions, cell.degree, strict=True))
        terms += rows * columns * width
        if weight:
            terms += columns**2 * width
    return terms <= _RATIONAL_LATTICE_TERMS


def _factor_value(index: tuple[int, ...], node: tuple[int, ...], degree: int) -> Fraction:
    coefficient = factorial(degree) // prod(factorial(k) for k in index)
    return Fraction(coefficient * prod(u**k for u, k in zip(node, index, strict=True)), degree**degree)


def _evaluation_rows(cell: Cell, size: int) -> list[list[Fraction]]:
    indices = _indices(cell.dimensions, cell.degree)
    rows = []
    for node in indices:
        if any(not coordinate for factor in node for coordinate in factor):
            continue
        row = [Fraction(0)] * size
        for control, index in zip(cell.controls, indices, strict=True):
            row[control] += prod(_factor_value(a, v, d) for a, v, d in zip(index, node, cell.degree, strict=True))
        rows.append(row)
    return rows


def _gram_numerator(left: SimploidIndex, right: SimploidIndex) -> int:
    return prod(comb(a + b, a) for af, bf in zip(left, right, strict=True) for a, b in zip(af, bf, strict=True))


def _add_chart_gram(gram: list[list[Fraction]], cell: Cell, weight: Fraction) -> None:
    scale = weight / prod(
        comb(2 * degree, degree) * comb(2 * degree + dim, dim)
        for degree, dim in zip(cell.degree, cell.dimensions, strict=True)
    )
    entries = tuple(zip(cell.controls, _indices(cell.dimensions, cell.degree), strict=True))
    for row, left in entries:
        for column, right in entries:
            gram[row][column] += scale * _gram_numerator(left, right)


def _lattice_inverse(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    size = len(matrix)
    augmented = [row + [Fraction(i == j) for j in range(size)] for i, row in enumerate(matrix)]
    for column in range(size):
        pivot = next((row for row in range(column, size) if augmented[row][column]), None)
        if pivot is None:
            raise ValueError("exact lattice allocation requires an invertible lattice design.")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        scale = augmented[column][column]
        current = augmented[column] = [value / scale for value in augmented[column]]
        for row, values in enumerate(augmented):
            if row != column and values[column]:
                multiplier = values[column]
                augmented[row] = [value - multiplier * top for value, top in zip(values, current, strict=True)]
    return [row[size:] for row in augmented]


def _assembled_rational_lattice_energies(
    space: BezierSpace, sampled_cells: Sequence[int], probabilities: Sequence[Fraction]
) -> list[Fraction]:
    """Return exact energies in the same order as the active interior lattice nodes."""
    size = space.n_controls
    matrix = [row for cid in sampled_cells for row in _evaluation_rows(space.cells[cid], size)]
    if len(matrix) != size:
        raise ValueError("exact lattice allocation requires one lattice node per global control.")
    inverse = _lattice_inverse(matrix)
    gram = [[Fraction(0)] * size for _ in range(size)]
    for cell, weight in zip(space.cells, probabilities, strict=True):
        if weight:
            _add_chart_gram(gram, cell, weight)
    energies = []
    for cardinal in zip(*inverse, strict=True):
        image = [sum((entry * value for entry, value in zip(row, cardinal, strict=True)), Fraction(0)) for row in gram]
        energies.append(sum((a * b for a, b in zip(cardinal, image, strict=True)), Fraction(0)))
    return energies
