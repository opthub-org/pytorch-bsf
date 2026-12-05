"""Replay the optimal interval designs that match uniform boundary transfer."""

from math import isclose

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix

DTYPE = torch.float64


def _sites_and_masses(degree: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Orthonormal Jacobi recurrence for alpha = beta = 1 on [-1, 1].
    k = torch.arange(1, degree, dtype=DTYPE)
    off_diagonal = (k * (k + 2) / ((2 * k + 1) * (2 * k + 3))).sqrt()
    jacobi = torch.diag(off_diagonal, diagonal=1) + torch.diag(off_diagonal, diagonal=-1)
    nodes, modes = torch.linalg.eigh(jacobi)
    sites = (nodes + 1) / 2
    masses = modes[0].square() / (sites * (1 - sites))
    return sites, masses / masses.sum()


def main() -> None:
    print("degree sites interior_risk_coefficient whitened_transfer_discrepancy")
    for degree in range(2, 11):
        space = BezierSpace.simplex(dimension=1, degree=degree)
        interior = [space.control_index((degree - i, i)) for i in range(1, degree)]
        endpoints = [space.control_index((degree, 0)), space.control_index((0, degree))]
        sites, masses = _sites_and_masses(degree)
        basis = space.basis(torch.stack((1 - sites, sites), dim=1)).to_dense()
        gram = gram_matrix(space)
        proper_gram = gram[interior][:, interior]
        root = torch.linalg.cholesky(proper_gram)
        proper = torch.linalg.solve_triangular(root, basis[:, interior].T, upper=False).T
        weighted = proper.T * masses
        information = weighted @ proper
        transfer = torch.linalg.solve(information, weighted @ basis[:, endpoints])
        uniform = torch.linalg.solve_triangular(root, gram[interior][:, endpoints], upper=False)
        torch.testing.assert_close(transfer, uniform, atol=1e-11, rtol=1e-10)
        coefficient = torch.linalg.inv(information).trace().item()
        expected = (degree - 1) * (1 - 2 / ((degree + 1) * (degree + 2)))
        assert isclose(coefficient, expected, rel_tol=1e-10)
        print(degree, len(sites), f"{coefficient:.9f}", f"{torch.linalg.norm(transfer - uniform).item():.3g}")


if __name__ == "__main__":
    main()
