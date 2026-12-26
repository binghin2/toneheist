import numpy as np

from toneheist import metrics


def test_retrieval_perfect_and_reversed():
    labels = ["a", "b", "c"]
    r = metrics.retrieval(np.eye(3), labels, labels)
    assert r["top1"] == 1.0 and r["mrr"] == 1.0 and r["ranks"] == [1, 1, 1]
    r = metrics.retrieval(1 - np.eye(3), labels, labels, ks=(1, 3))  # true item ranked last
    assert r["top1"] == 0.0 and r["top3"] == 1.0 and r["ranks"] == [3, 3, 3]


def test_group_accuracy():
    sim = np.array([[0.1, 0.9, 0.0], [0.9, 0.1, 0.0], [0.0, 0.0, 1.0]])
    groups = ["clean", "clean", "high"]  # rows 0/1: wrong capture, right gain class
    assert metrics.group_accuracy(sim, groups, groups) == 1.0


def test_standardize_and_cosine():
    z = metrics.standardize(np.random.default_rng(0).normal(100, 1, (4, 8)))
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-9)
    np.testing.assert_allclose(np.diag(metrics.cosine_matrix(z, z)), 1)
