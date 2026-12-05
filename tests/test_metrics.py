import torch

from toneheist import metrics


def test_retrieval_perfect_and_reversed():
    labels = ["a", "b", "c"]
    sim = torch.eye(3)
    r = metrics.retrieval(sim, labels, labels)
    assert r["top1"] == 1.0 and r["mrr"] == 1.0 and r["ranks"] == [1, 1, 1]

    # true item always ranked last
    sim = 1 - torch.eye(3)
    r = metrics.retrieval(sim, labels, labels, ks=(1, 3))
    assert r["top1"] == 0.0 and r["top3"] == 1.0
    assert r["ranks"] == [3, 3, 3]


def test_group_accuracy():
    sim = torch.tensor([[0.1, 0.9, 0.0], [0.9, 0.1, 0.0], [0.0, 0.0, 1.0]])
    groups = ["clean", "clean", "high"]
    # rows 0/1 pick the wrong capture but the right gain class
    assert metrics.group_accuracy(sim, groups, groups) == 1.0


def test_standardize_and_cosine():
    a = torch.randn(4, 8) + 100  # large shared offset dominates raw cosine
    (z,) = metrics.standardize(a)
    assert torch.allclose(z.mean(0), torch.zeros(8), atol=1e-4)
    s = metrics.cosine_matrix(z, z)
    assert torch.allclose(s.diag(), torch.ones(4), atol=1e-5)
