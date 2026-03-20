"""
Module 0: Fundamentals - Higher Order Functions

고차 함수(map, reduce, zipWith)를 구현합니다.
리스트 연산의 기초이며, 이후 텐서 연산의 개념적 토대가 됩니다.

TODO: 각 함수를 구현하세요.
"""

from typing import Callable, Iterable


def map(fn: Callable[[float], float]) -> Callable[[list[float]], list[float]]:
    """리스트의 각 원소에 fn을 적용하는 함수를 반환"""
    raise NotImplementedError("TODO")


def negList(ls: list[float]) -> list[float]:
    """리스트의 모든 원소를 부정 (map + neg 활용)"""
    raise NotImplementedError("TODO")


def zipWith(
    fn: Callable[[float, float], float],
) -> Callable[[list[float], list[float]], list[float]]:
    """두 리스트의 대응하는 원소에 fn을 적용하는 함수를 반환"""
    raise NotImplementedError("TODO")


def addLists(ls1: list[float], ls2: list[float]) -> list[float]:
    """두 리스트의 원소별 덧셈 (zipWith + add 활용)"""
    raise NotImplementedError("TODO")


def reduce(
    fn: Callable[[float, float], float], start: float
) -> Callable[[list[float]], float]:
    """리스트를 하나의 값으로 축약하는 함수를 반환"""
    raise NotImplementedError("TODO")


def sum(ls: list[float]) -> float:
    """리스트 합계 (reduce + add 활용)"""
    raise NotImplementedError("TODO")


def prod(ls: list[float]) -> float:
    """리스트 곱 (reduce + mul 활용)"""
    raise NotImplementedError("TODO")
