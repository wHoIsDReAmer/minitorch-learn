"""Module 1 - Scalar Autodiff 테스트"""

import math

import pytest

from module1.scalar import Scalar, topological_sort


class TestScalarForward:
    def test_add(self):
        a = Scalar(2.0)
        b = Scalar(3.0)
        c = a + b
        assert c.data == 5.0

    def test_mul(self):
        a = Scalar(2.0)
        b = Scalar(3.0)
        c = a * b
        assert c.data == 6.0

    def test_neg(self):
        a = Scalar(5.0)
        b = -a
        assert b.data == -5.0

    def test_sub(self):
        a = Scalar(5.0)
        b = Scalar(3.0)
        c = a - b
        assert c.data == 2.0

    def test_relu(self):
        assert Scalar(5.0).relu().data == 5.0
        assert Scalar(-5.0).relu().data == 0.0

    def test_sigmoid(self):
        s = Scalar(0.0).sigmoid()
        assert abs(s.data - 0.5) < 1e-6


class TestScalarBackward:
    def test_add_backward(self):
        a = Scalar(2.0)
        b = Scalar(3.0)
        c = a + b
        c.backward()
        assert a.derivative == 1.0
        assert b.derivative == 1.0

    def test_mul_backward(self):
        a = Scalar(2.0)
        b = Scalar(3.0)
        c = a * b
        c.backward()
        assert a.derivative == 3.0  # dc/da = b
        assert b.derivative == 2.0  # dc/db = a

    def test_chain_rule(self):
        """f(x) = (x + 1) * x  =>  f'(x) = 2x + 1"""
        x = Scalar(3.0)
        one = Scalar(1.0)
        f = (x + one) * x
        f.backward()
        assert x.derivative == 7.0  # 2*3 + 1

    def test_relu_backward(self):
        x = Scalar(5.0)
        y = x.relu()
        y.backward()
        assert x.derivative == 1.0

        x2 = Scalar(-5.0)
        y2 = x2.relu()
        y2.backward()
        assert x2.derivative == 0.0


class TestTopologicalSort:
    def test_simple(self):
        a = Scalar(1.0)
        b = Scalar(2.0)
        c = a + b
        order = topological_sort(c)
        assert c in order
        assert order.index(a) < order.index(c)
        assert order.index(b) < order.index(c)
