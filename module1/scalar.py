"""
Module 1: Autodiff - Scalar

스칼라 값에 대한 자동 미분을 구현합니다.
계산 그래프를 구성하고, forward/backward를 통해 gradient를 계산합니다.

핵심 개념:
- ScalarFunction: forward()와 backward()를 가진 연산 노드
- Scalar: 값 + gradient + 계산 이력을 가진 변수
- chain rule: backward pass에서 gradient를 전파하는 핵심 원리

TODO: 각 클래스/함수를 구현하세요.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass
class ScalarHistory:
    """Scalar의 계산 이력을 저장"""

    last_fn: type | None = None
    ctx: Any = None
    inputs: Sequence[Scalar] = ()


@dataclass
class Scalar:
    """자동 미분을 지원하는 스칼라 값

    Attributes:
        data: 실제 값
        derivative: 역전파로 계산된 gradient
        history: 이 값이 어떤 연산으로 만들어졌는지 기록
    """

    data: float
    derivative: float = 0.0
    history: ScalarHistory = field(default_factory=ScalarHistory)
    unique_id: int = field(default_factory=lambda: Scalar._id_counter())

    _counter = 0

    @staticmethod
    def _id_counter() -> int:
        Scalar._counter += 1
        return Scalar._counter

    def __add__(self, other: Scalar | float) -> Scalar:
        raise NotImplementedError("TODO")

    def __mul__(self, other: Scalar | float) -> Scalar:
        raise NotImplementedError("TODO")

    def __neg__(self) -> Scalar:
        raise NotImplementedError("TODO")

    def __sub__(self, other: Scalar | float) -> Scalar:
        raise NotImplementedError("TODO")

    def __lt__(self, other: Scalar | float) -> Scalar:
        raise NotImplementedError("TODO")

    def __gt__(self, other: Scalar | float) -> Scalar:
        raise NotImplementedError("TODO")

    def relu(self) -> Scalar:
        raise NotImplementedError("TODO")

    def sigmoid(self) -> Scalar:
        raise NotImplementedError("TODO")

    def log(self) -> Scalar:
        raise NotImplementedError("TODO")

    def exp(self) -> Scalar:
        raise NotImplementedError("TODO")

    def is_leaf(self) -> bool:
        """사용자가 직접 만든 변수인지 (연산 결과가 아닌지)"""
        return self.history.last_fn is None

    def accumulate_derivative(self, val: float) -> None:
        """leaf 변수에 gradient를 누적"""
        assert self.is_leaf(), "derivative는 leaf 변수에만 누적 가능"
        self.derivative += val

    def backward(self, d_output: float = 1.0) -> None:
        """역전파: 이 값에서 시작해서 모든 leaf 변수의 gradient를 계산

        TODO: topological sort + chain rule 구현
        """
        raise NotImplementedError("TODO")


def topological_sort(variable: Scalar) -> list[Scalar]:
    """계산 그래프를 위상 정렬하여 역전파 순서를 결정

    TODO: DFS 기반 위상 정렬 구현
    """
    raise NotImplementedError("TODO")
