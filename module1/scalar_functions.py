"""
Module 1: Autodiff - Scalar Functions

각 수학 연산의 forward/backward를 정의합니다.
forward: 값을 계산
backward: chain rule에 따라 gradient를 계산

TODO: 각 Function의 forward/backward를 구현하세요.
"""

from __future__ import annotations

import math
from typing import Any


class Context:
    """backward에서 필요한 값을 저장하는 컨텍스트"""

    def __init__(self):
        self._saved_values: tuple = ()

    def save_for_backward(self, *values: Any) -> None:
        self._saved_values = values

    @property
    def saved_values(self) -> tuple:
        return self._saved_values


class ScalarFunction:
    """스칼라 연산의 기본 클래스"""

    @staticmethod
    def forward(ctx: Context, *args: float) -> float:
        raise NotImplementedError

    @staticmethod
    def backward(ctx: Context, d_output: float) -> tuple[float, ...]:
        raise NotImplementedError


class Add(ScalarFunction):
    @staticmethod
    def forward(ctx: Context, a: float, b: float) -> float:
        raise NotImplementedError("TODO")

    @staticmethod
    def backward(ctx: Context, d_output: float) -> tuple[float, float]:
        """d(a+b)/da = 1, d(a+b)/db = 1"""
        raise NotImplementedError("TODO")


class Mul(ScalarFunction):
    @staticmethod
    def forward(ctx: Context, a: float, b: float) -> float:
        raise NotImplementedError("TODO")

    @staticmethod
    def backward(ctx: Context, d_output: float) -> tuple[float, float]:
        """d(a*b)/da = b, d(a*b)/db = a"""
        raise NotImplementedError("TODO")


class Neg(ScalarFunction):
    @staticmethod
    def forward(ctx: Context, a: float) -> float:
        raise NotImplementedError("TODO")

    @staticmethod
    def backward(ctx: Context, d_output: float) -> tuple[float]:
        raise NotImplementedError("TODO")


class Inv(ScalarFunction):
    @staticmethod
    def forward(ctx: Context, a: float) -> float:
        raise NotImplementedError("TODO")

    @staticmethod
    def backward(ctx: Context, d_output: float) -> tuple[float]:
        """d(1/a)/da = -1/a^2"""
        raise NotImplementedError("TODO")


class Log(ScalarFunction):
    @staticmethod
    def forward(ctx: Context, a: float) -> float:
        raise NotImplementedError("TODO")

    @staticmethod
    def backward(ctx: Context, d_output: float) -> tuple[float]:
        """d(log(a))/da = 1/a"""
        raise NotImplementedError("TODO")


class Exp(ScalarFunction):
    @staticmethod
    def forward(ctx: Context, a: float) -> float:
        raise NotImplementedError("TODO")

    @staticmethod
    def backward(ctx: Context, d_output: float) -> tuple[float]:
        """d(exp(a))/da = exp(a)"""
        raise NotImplementedError("TODO")


class Sigmoid(ScalarFunction):
    @staticmethod
    def forward(ctx: Context, a: float) -> float:
        raise NotImplementedError("TODO")

    @staticmethod
    def backward(ctx: Context, d_output: float) -> tuple[float]:
        """d(sigmoid(a))/da = sigmoid(a) * (1 - sigmoid(a))"""
        raise NotImplementedError("TODO")


class ReLU(ScalarFunction):
    @staticmethod
    def forward(ctx: Context, a: float) -> float:
        raise NotImplementedError("TODO")

    @staticmethod
    def backward(ctx: Context, d_output: float) -> tuple[float]:
        """d(relu(a))/da = 1 if a > 0 else 0"""
        raise NotImplementedError("TODO")
