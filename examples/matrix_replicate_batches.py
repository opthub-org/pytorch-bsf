"""Check minimax replicate batches with uncertain, nonproportional covariances."""

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def _batch_covariances(counts: tuple[int, ...], shared: torch.Tensor, within: torch.Tensor) -> torch.Tensor:
    depths = torch.tensor(counts, dtype=within.dtype)
    return shared + depths.reciprocal()[:, None, None] * within


def _fit(covariances: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    precisions = torch.linalg.inv(covariances)
    covariance = torch.linalg.inv(precisions.sum(dim=0))
    return covariance, covariance @ precisions


def _weighted_risks(vertices: torch.Tensor, weights: torch.Tensor, gram: torch.Tensor) -> torch.Tensor:
    covariances = (weights @ vertices @ weights.mT).sum(dim=1)
    return (gram @ covariances).diagonal(dim1=-2, dim2=-1).sum(dim=-1)


def _minimax_weights(vertices: torch.Tensor, gram: torch.Tensor) -> tuple[float, torch.Tensor]:
    left, right = vertices
    _, weights = _fit(right)
    risks = _weighted_risks(vertices, weights, gram)
    if risks[0] <= risks[1]:
        return risks[1].item(), weights
    _, weights = _fit(left)
    risks = _weighted_risks(vertices, weights, gram)
    if risks[0] >= risks[1]:
        return risks[0].item(), weights
    low, high = 0.0, 1.0
    for _ in range(40):
        mix = (low + high) / 2
        _, weights = _fit(mix * left + (1 - mix) * right)
        risks = _weighted_risks(vertices, weights, gram)
        if risks[0] > risks[1]:
            low = mix
        else:
            high = mix
    return risks.max().item(), weights


def main() -> None:
    space = BezierSpace.simplex(1, degree=2)
    sites = torch.tensor(((1, 0), (0.5, 0.5), (0, 1)), dtype=torch.float64)
    basis = space.basis(sites).to_dense()
    prediction_gram = gram_matrix(space)
    inverse = torch.linalg.inv(basis)
    gram = inverse.T @ prediction_gram @ inverse

    shared = sites.new_tensor((((0, 0, 0), (0, 2, 0), (0, 0, 1)), ((2, -1, 0), (-1, 1, 0), (0, 0, 0))))
    within = sites.new_tensor((((3, 1, 0), (1, 1, 0), (0, 0, 2)), ((1, 0, 0), (0, 4, 1), (0, 1, 3))))
    budget, opening, price = 23, 3, 2
    candidates = []
    for groups in range(1, budget // (opening + price) + 1):
        depth, larger = divmod((budget - groups * opening) // price, groups)
        candidates.append((depth,) * (groups - larger) + (depth + 1,) * larger)

    def oracle(shared_noise: torch.Tensor, reading_noise: torch.Tensor) -> torch.Tensor:
        risks = []
        for counts in candidates:
            covariances = _batch_covariances(counts, shared_noise, reading_noise)
            blocks = torch.block_diag(*covariances.unbind())
            design = basis.repeat(len(counts), 1)
            information = design.T @ torch.linalg.solve(blocks, design)
            risks.append(torch.linalg.solve(information, prediction_gram).trace())
        return torch.stack(risks).min()

    benchmarks = [oracle(s, v) for s, v in zip(shared, within, strict=True)]
    results = []
    for counts in candidates:
        vertices = torch.stack(
            [_batch_covariances(counts, s, v) / benchmark for s, v, benchmark in zip(shared, within, benchmarks, strict=True)]
        )
        upper, weights = _minimax_weights(vertices, gram)
        results.append((upper, counts, weights))
    upper, counts, weights = min(results, key=lambda result: result[0])
    torch.testing.assert_close(weights.sum(dim=0), torch.eye(3, dtype=weights.dtype))
    print(f"depths={counts} worst_relative_risk={upper:.9g}")
    print("vertex_mixture relative_risk")
    observed = []
    for step in range(9):
        mix = step / 8
        shared_noise = torch.lerp(shared[0], shared[1], mix)
        reading_noise = torch.lerp(within[0], within[1], mix)
        covariances = _batch_covariances(counts, shared_noise, reading_noise)
        actual_cov = (weights @ covariances @ weights.mT).sum(dim=0)
        prediction_cov = inverse @ actual_cov @ inverse.T
        ratio = (prediction_gram @ prediction_cov).trace() / oracle(shared_noise, reading_noise)
        assert ratio.item() <= upper + 1e-12
        observed.append(ratio)
        print(f"{mix} {ratio:.9g}")
    assert abs(torch.stack(observed).max().item() - upper) < 1e-12


if __name__ == "__main__":
    main()
