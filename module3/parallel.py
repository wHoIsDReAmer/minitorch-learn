"""
Module 3: Efficiency - Parallel Operations

Module 2의 텐서 연산을 병렬화합니다.
numba JIT 컴파일을 활용하여 성능을 최적화합니다.

핵심 개념:
- @njit: numba의 JIT 컴파일 데코레이터
- @njit(parallel=True) + prange: 자동 병렬화
- matmul: 행렬 곱셈의 효율적 구현

TODO: 각 함수를 구현하세요.
"""

from __future__ import annotations


def fast_map(fn):
    """tensor_map의 병렬 버전

    numba @njit(parallel=True)와 prange를 사용하여 구현하세요.
    """
    raise NotImplementedError("TODO")


def fast_zip(fn):
    """tensor_zip의 병렬 버전

    broadcasting 지원 + 병렬화
    """
    raise NotImplementedError("TODO")


def fast_reduce(fn):
    """tensor_reduce의 병렬 버전"""
    raise NotImplementedError("TODO")


def fast_matmul(a, b):
    """행렬 곱셈 (a @ b)

    3중 루프를 사용한 기본 구현 후, 병렬화하세요.
    배치 차원도 지원해야 합니다.

    힌트: a.shape = (..., M, K), b.shape = (..., K, N) → out.shape = (..., M, N)
    """
    raise NotImplementedError("TODO")
