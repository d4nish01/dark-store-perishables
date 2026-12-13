"""set_seed must make runs repeatable: same seed -> same draws."""

import random

import numpy as np

from src.seed import set_seed


def test_same_seed_same_numpy_sequence():
    set_seed(123)
    first = np.random.rand(10)
    set_seed(123)
    second = np.random.rand(10)
    np.testing.assert_array_equal(first, second)


def test_same_seed_same_python_random():
    set_seed(7)
    first = [random.random() for _ in range(5)]
    set_seed(7)
    second = [random.random() for _ in range(5)]
    assert first == second


def test_different_seeds_differ():
    set_seed(1)
    a = np.random.rand(10)
    set_seed(2)
    b = np.random.rand(10)
    assert not np.array_equal(a, b)
