"""
Module 2: Tensors - Tensor Operations

텐서에 대한 map, zip, reduce 연산을 구현합니다.
Module 0의 고차함수 개념을 다차원 텐서로 확장합니다.

핵심 개념:
- map: 텐서의 각 원소에 단항 함수 적용
- zip: 두 텐서의 대응 원소에 이항 함수 적용 (broadcasting 포함)
- reduce: 특정 차원을 따라 축약

TODO: 각 함수를 구현하세요.
"""

from __future__ import annotations

from typing import Callable

from module2.tensor_data import TensorData


def tensor_map(fn: Callable[[float], float]) -> Callable[[TensorData], TensorData]:
    """단항 함수를 텐서 전체에 적용하는 함수를 반환

    예: tensor_map(lambda x: x * 2)(tensor)
    """
    raise NotImplementedError("TODO")


def tensor_zip(
    fn: Callable[[float, float], float],
) -> Callable[[TensorData, TensorData], TensorData]:
    """이항 함수를 두 텐서에 원소별로 적용하는 함수를 반환

    broadcasting을 지원해야 합니다.
    """
    raise NotImplementedError("TODO")


def tensor_reduce(
    fn: Callable[[float, float], float],
) -> Callable[[TensorData, int], TensorData]:
    """특정 차원을 따라 축약하는 함수를 반환

    예: tensor_reduce(add)(tensor, dim=1) → dim=1을 합산
    """
    raise NotImplementedError("TODO")
