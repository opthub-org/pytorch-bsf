"""Replay variance-weighted jitter on two glued cubic PyTorch-BSF triangles."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from torch_bsf import BezierSpace, Points, SimploidalSet
from torch_bsf.optimization import gram_matrix

Array = NDArray[np.float64]


def _geometry() -> tuple[Callable[[int, Array], Array], Array, list[tuple[int, Array]], Array]:
    domain = SimploidalSet()
    triangles = domain.add_simplex(2), domain.add_simplex(2)
    domain.identify(triangles[0].face(0, 2), triangles[1].face(0, 2))
    space = BezierSpace.on_set(domain, degree=3)
    # List the shared-edge sites once, through the first triangle.
    centers = [
        (index, np.array([i, j, 3 - i - j], dtype=np.float64) / 3)
        for index in range(2)
        for i in range(4)
        for j in range(4 - i)
        if index == 0 or i + j < 3
    ]

    def basis(triangle: int, barycentric: Array) -> Array:
        points = Points.from_cells(space, [(triangles[triangle], barycentric)])
        return space.basis(points).to_dense().numpy()

    reference = Points.from_cells(space, [(triangles[t], center[None, :]) for t, center in centers])
    inverse = np.linalg.inv(space.basis(reference).to_dense().numpy())
    assert space.n_controls == len(centers) == 16
    return basis, gram_matrix(space).numpy(), centers, inverse


def _radii(dimensions: NDArray[np.int64], coefficients: Array, epsilon: float) -> Array:
    half = dimensions / 2

    def squares(multiplier: float) -> Array:
        return (half * coefficients / multiplier) ** (1 / (half + 1))

    low, high = 1.0, 1.0
    while np.sum(squares(low)) < epsilon**2:
        low /= 2
    while np.sum(squares(high)) > epsilon**2:
        high *= 2
    for _ in range(60):
        mid = float(np.sqrt(low * high))
        if np.sum(squares(mid)) > epsilon**2:
            low = mid
        else:
            high = mid
    return np.sqrt(squares(high))


def _proposals(
    rng: np.random.Generator,
    centers: list[tuple[int, Array]],
    cardinal: Callable[[int, int, Array], Array],
    trials: int,
) -> tuple[list[Array], list[Array], NDArray[np.int64], Array]:
    euclidean = np.eye(3)
    disk_axes = np.vstack(([1, -1, 0], [1, 1, -2])) / np.sqrt(np.array([2, 6]))[:, None]
    proposals, distances, dimensions, coefficients = [], [], [], []
    for i, (triangle, center) in enumerate(centers):
        support = np.flatnonzero(center)
        dimension = len(support) - 1
        if not dimension:
            proposals.append(cardinal(i, triangle, center[None, :]))
            continue
        if dimension == 1:
            axes = (euclidean[support[0]] - euclidean[support[1]])[None, :] / np.sqrt(2)
            offsets = rng.uniform(-0.1, 0.1, size=(trials, 1))
        else:
            axes = disk_axes
            angle = rng.uniform(0, 2 * np.pi, size=trials)
            radius = 0.1 * np.sqrt(rng.uniform(0, 1, size=trials))
            offsets = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
        cardinal_rows = cardinal(i, triangle, center + offsets @ axes)
        proposals.append(cardinal_rows)
        distances.append(np.linalg.norm(cardinal_rows - np.eye(len(centers))[i], axis=-1))
        step = 1e-5
        derivative = (cardinal(i, triangle, center + step * axes) - cardinal(i, triangle, center - step * axes)) / (2 * step)
        coefficients.append(np.sqrt(np.linalg.det(derivative @ derivative.T)) * 0.1**dimension)
        dimensions.append(dimension)
    return proposals, distances, np.array(dimensions), np.array(coefficients)


def main() -> None:
    basis, gram, centers, inverse = _geometry()
    root_variance = np.sqrt(np.linspace(0.7, 1.8, len(centers)))
    reference_gram = (inverse * root_variance).T @ gram @ (inverse * root_variance)
    reference_risk = np.trace(reference_gram)
    rng = np.random.default_rng(20261217)

    def cardinal(site: int, triangle: int, barycentric: Array) -> Array:
        return (basis(triangle, barycentric) @ inverse) * (root_variance / root_variance[site])

    trials = 80_000
    proposals, distances, dimensions, coefficients = _proposals(rng, centers, cardinal, trials)
    assert np.count_nonzero(dimensions == 1) == 10
    assert np.count_nonzero(dimensions == 2) == 2
    limit = np.sum(np.sqrt(coefficients[dimensions == 2])) ** 2
    print(f"seed=20261217 proposals_per_site={trials} reference_risk={reference_risk:.8g}")
    print("epsilon mean_edge_radius mean_triangle_radius scaled_cost ellipsoid_cost max_risk_ratio")
    for epsilon in (0.4, 0.25, 0.15):
        radii = _radii(dimensions, coefficients, epsilon)
        bounds = iter(zip(distances, radii, strict=True))
        cost = 0.0
        rows = []
        for offered in proposals:
            if len(offered) == 1:
                rows.append(np.repeat(offered, 256, axis=0))
                continue
            distance, radius = next(bounds)
            accepted = offered[distance <= radius]
            assert len(accepted)
            cost += trials / len(accepted)
            rows.append(accepted[rng.integers(len(accepted), size=256)])
        inverse_relative = np.linalg.inv(np.stack(rows, axis=1))
        risk = np.einsum("ij,...ik,...jk->...", reference_gram, inverse_relative, inverse_relative) / reference_risk
        assert np.all(risk >= (1 + epsilon) ** -2)
        assert np.all(risk <= (1 - epsilon) ** -2)
        ellipsoid_cost = epsilon**2 * np.sum(coefficients / radii**dimensions)
        print(
            f"{epsilon:.5g} {radii[dimensions == 1].mean():.7g} "
            f"{radii[dimensions == 2].mean():.7g} {epsilon**2 * cost:.7g} {ellipsoid_cost:.7g} {risk.max():.7g}"
        )
    epsilon = 1e-6
    radii = _radii(dimensions, coefficients, epsilon)
    scaled = epsilon**2 * np.sum(coefficients / radii**dimensions)
    assert abs(scaled / limit - 1) < 0.01
    print(f"limiting_scaled_cost={limit:.7g} ellipsoid_cost_at_{epsilon:g}={scaled:.7g}")


if __name__ == "__main__":
    main()
