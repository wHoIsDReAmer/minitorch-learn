"""
Module 0: Fundamentals - Operators

기본 수학 연산자들을 직접 구현합니다.
이 연산자들은 이후 autodiff 시스템의 기초가 됩니다.

TODO: 각 함수를 구현하세요.
"""


def mul(x: float, y: float) -> float:
    """곱셈"""

    return x * y


def id(x: float) -> float:
    return x


def add(x: float, y: float) -> float:
    return x + y


def neg(x: float) -> float:
    return x * -1


def lt(x: float, y: float) -> float:
    """x < y 이면 1.0, 아니면 0.0"""
    if x < y:
        return 1.0
    else:
        return 0.0


def eq(x: float, y: float) -> float:
    """x == y 이면 1.0, 아니면 0.0"""
    if x == y:
        return 1.0
    else:
        return 0.0


def max(x: float, y: float) -> float:
    """최댓값"""
    return max(x, y)


def is_close(x: float, y: float) -> float:
    """두 값이 충분히 가까우면 1.0 (|x - y| < 1e-2)"""
    raise NotImplementedError("TODO")


def sigmoid(x: float) -> float:
    """시그모이드 함수: 1 / (1 + exp(-x))

    큰 음수에서 overflow를 방지하도록 구현하세요.
    """
    raise NotImplementedError("TODO")


def relu(x: float) -> float:
    """ReLU: max(0, x)"""
    raise NotImplementedError("TODO")


def log(x: float) -> float:
    """자연 로그"""
    raise NotImplementedError("TODO")


def exp(x: float) -> float:
    """지수 함수"""
    raise NotImplementedError("TODO")


def log_back(x: float, d: float) -> float:
    """log의 역전파: d * (1 / x)"""
    raise NotImplementedError("TODO")


def inv(x: float) -> float:
    """역수: 1 / x"""
    raise NotImplementedError("TODO")


def inv_back(x: float, d: float) -> float:
    """inv의 역전파: d * (-1 / x^2)"""
    raise NotImplementedError("TODO")


def relu_back(x: float, d: float) -> float:
    """ReLU의 역전파: x > 0 이면 d, 아니면 0"""
    raise NotImplementedError("TODO")
