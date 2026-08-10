"""Collection of the core mathematical operators used throughout the code base."""

import math

# ## Task 0.1
from typing import Callable, Iterable

#
# Implementation of a prelude of elementary functions.

# Mathematical functions:
# - mul
# - id
# - add
# - neg
# - lt
# - eq
# - max
# - is_close
# - sigmoid
# - relu
# - log
# - exp
# - log_back
# - inv
# - inv_back
# - relu_back
#
# For sigmoid calculate as:
# $f(x) =  \frac{1.0}{(1.0 + e^{-x})}$ if x >=0 else $\frac{e^x}{(1.0 + e^{x})}$
# For is_close:
# $f(x) = |x - y| < 1e-2$


def mul(x: float, y: float) -> float:
    """곱셈"""
    return x * y


def id(x: float) -> float:
    """입력을 그대로 반환"""
    return x


def add(x: float, y: float) -> float:
    """덧셈"""
    return x + y


def neg(x: float) -> float:
    """부호 반전"""
    return x * -1


def lt(x: float, y: float) -> float:
    """두 값을 비교해 x < y 이면 1.0, 아니면 0.0"""
    if x < y:
        return 1.0
    else:
        return 0.0


def eq(x: float, y: float) -> float:
    """두 값을 비교해 x == y 이면 1.0, 아니면 0.0"""
    if x == y:
        return 1.0
    else:
        return 0.0


def max(x: float, y: float) -> float:
    """최댓값"""
    return x if x > y else y


def is_close(x: float, y: float) -> float:
    """두 값이 충분히 가까우면 1.0 (|x - y| < 1e-2)"""
    return 1.0 if abs(x - y) < 1e-2 else 0.0


def sigmoid(x: float) -> float:
    """시그모이드 함수

    큰 음수에서 overflow를 방지하도록 x의 부호로 분기하세요.
    """
    if x >= 0:
        return 1 / (1 + exp(-x))
    else:
        return exp(x) / (1 + exp(x))


def relu(x: float) -> float:
    """ReLU: max(0, x)"""
    return max(0.0, x)


def log(x: float) -> float:
    """자연 로그"""
    return math.log(x)


def exp(x: float) -> float:
    """지수 함수"""
    return math.exp(x)


def log_back(x: float, d: float) -> float:
    """log의 역전파: d * (1 / x)"""
    return d * (1 / x)


def inv(x: float) -> float:
    """역수: 1 / x"""
    return 1 / x


def inv_back(x: float, d: float) -> float:
    """inv의 역전파: d * (-1 / x^2)"""
    return d * (-1 / pow(x, 2))


def relu_back(x: float, d: float) -> float:
    """ReLU의 역전파: x > 0 이면 d, 아니면 0"""
    return d if x > 0.0 else 0.0


# ## Task 0.3

# Small practice library of elementary higher-order functions.

# Implement the following core functions
# - map
# - zipWith
# - reduce
#
# Use these to implement
# - negList : negate a list
# - addLists : add two lists together
# - sum: sum lists
# - prod: take the product of lists


def map(fn: Callable[[float], float]) -> Callable[[Iterable[float]], Iterable[float]]:
    """리스트의 각 원소에 fn을 적용하는 함수를 반환"""
    raise NotImplementedError("Hell nah")


def zipWith(
    fn: Callable[[float, float], float],
) -> Callable[[Iterable[float], Iterable[float]], Iterable[float]]:
    """두 리스트의 대응하는 원소에 fn을 적용하는 함수를 반환"""
    raise NotImplementedError("Hell nah")


def reduce(
    fn: Callable[[float, float], float], start: float
) -> Callable[[Iterable[float]], float]:
    """리스트를 하나의 값으로 축약하는 함수를 반환"""
    raise NotImplementedError("Hell nah")


def negList(ls: Iterable[float]) -> Iterable[float]:
    """리스트의 모든 원소를 부정"""
    raise NotImplementedError("Hell nah")


def addLists(ls1: Iterable[float], ls2: Iterable[float]) -> Iterable[float]:
    """두 리스트의 원소별 덧셈"""
    raise NotImplementedError("Hell nah")


def sum(ls: Iterable[float]) -> float:
    """리스트 합계"""
    raise NotImplementedError("Hell nah")


def prod(ls: Iterable[float]) -> float:
    """리스트의 곱

    Module 2 에서 tensor_data.py 가 shape 로부터 텐서 크기를 구할 때 사용한다.
        self.size = int(prod(shape))
    """
    raise NotImplementedError("Need to implement for Task 0.3")
