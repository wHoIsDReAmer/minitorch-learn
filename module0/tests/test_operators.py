"""Module 0 - Operators 테스트"""

import math

import pytest

from module0.operators import (
    add,
    eq,
    exp,
    id,
    inv,
    inv_back,
    is_close,
    log,
    log_back,
    lt,
    max,
    mul,
    neg,
    relu,
    relu_back,
    sigmoid,
)


class TestOperators:
    def test_mul(self):
        assert mul(2.0, 3.0) == 6.0
        assert mul(0.0, 5.0) == 0.0
        assert mul(-1.0, 3.0) == -3.0

    def test_id(self):
        assert id(5.0) == 5.0
        assert id(-3.14) == -3.14

    def test_add(self):
        assert add(2.0, 3.0) == 5.0
        assert add(-1.0, 1.0) == 0.0

    def test_neg(self):
        assert neg(5.0) == -5.0
        assert neg(-3.0) == 3.0

    def test_lt(self):
        assert lt(1.0, 2.0) == 1.0
        assert lt(2.0, 1.0) == 0.0
        assert lt(1.0, 1.0) == 0.0

    def test_eq(self):
        assert eq(1.0, 1.0) == 1.0
        assert eq(1.0, 2.0) == 0.0

    def test_max(self):
        assert max(1.0, 2.0) == 2.0
        assert max(3.0, -1.0) == 3.0

    def test_is_close(self):
        assert is_close(1.0, 1.005) == 1.0
        assert is_close(1.0, 2.0) == 0.0

    def test_sigmoid(self):
        assert is_close(sigmoid(0.0), 0.5)
        assert sigmoid(100.0) > 0.99
        assert sigmoid(-100.0) < 0.01

    def test_relu(self):
        assert relu(5.0) == 5.0
        assert relu(-5.0) == 0.0
        assert relu(0.0) == 0.0

    def test_log(self):
        assert is_close(log(1.0), 0.0)
        assert is_close(log(math.e), 1.0)

    def test_exp(self):
        assert is_close(exp(0.0), 1.0)
        assert is_close(exp(1.0), math.e)

    def test_log_back(self):
        assert is_close(log_back(2.0, 1.0), 0.5)

    def test_inv(self):
        assert is_close(inv(2.0), 0.5)
        assert is_close(inv(4.0), 0.25)

    def test_inv_back(self):
        assert is_close(inv_back(2.0, 1.0), -0.25)

    def test_relu_back(self):
        assert relu_back(5.0, 1.0) == 1.0
        assert relu_back(-5.0, 1.0) == 0.0
        assert relu_back(0.0, 1.0) == 0.0
