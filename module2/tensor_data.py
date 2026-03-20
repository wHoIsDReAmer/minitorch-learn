"""
Module 2: Tensors - Tensor Data

다차원 텐서의 저수준 자료구조를 구현합니다.
1차원 storage + shape/strides 기반 인덱싱이 핵심입니다.

핵심 개념:
- storage: 실제 데이터를 담은 1차원 리스트
- shape: 각 차원의 크기 (예: (2, 3) = 2x3 행렬)
- strides: 각 차원에서 다음 원소까지의 간격
- index_to_position: 다차원 인덱스 → storage 내 위치 변환

TODO: 각 함수를 구현하세요.
"""

from __future__ import annotations


def index_to_position(index: tuple[int, ...], strides: tuple[int, ...]) -> int:
    """다차원 인덱스를 storage 내 1차원 위치로 변환

    예: index=(1, 2), strides=(3, 1) → position=5
    """
    raise NotImplementedError("TODO")


def to_index(ordinal: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    """순서 번호(ordinal)를 다차원 인덱스로 변환

    예: ordinal=5, shape=(2, 3) → index=(1, 2)
    """
    raise NotImplementedError("TODO")


def shape_broadcast(shape1: tuple[int, ...], shape2: tuple[int, ...]) -> tuple[int, ...]:
    """두 shape를 broadcasting하여 결과 shape를 반환

    Broadcasting 규칙:
    1. 뒤에서부터 차원을 맞춤
    2. 차원이 같거나, 하나가 1이면 호환
    3. 호환되지 않으면 에러

    예: (2, 1, 3) + (4, 3) → (2, 4, 3)
    """
    raise NotImplementedError("TODO")


def strides_from_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    """shape에서 기본(row-major) strides를 계산

    예: shape=(2, 3, 4) → strides=(12, 4, 1)
    """
    raise NotImplementedError("TODO")


class TensorData:
    """텐서의 저수준 데이터 구조

    1차원 storage에 shape/strides를 통해 다차원 뷰를 제공합니다.
    """

    def __init__(
        self,
        storage: list[float],
        shape: tuple[int, ...],
        strides: tuple[int, ...] | None = None,
    ):
        self._storage = storage
        self._shape = shape
        self._strides = strides if strides else strides_from_shape(shape)

    @property
    def storage(self) -> list[float]:
        return self._storage

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def strides(self) -> tuple[int, ...]:
        return self._strides

    @property
    def dims(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> int:
        """총 원소 수"""
        raise NotImplementedError("TODO")

    def get(self, index: tuple[int, ...]) -> float:
        """다차원 인덱스로 값을 읽기"""
        raise NotImplementedError("TODO")

    def set(self, index: tuple[int, ...], val: float) -> None:
        """다차원 인덱스로 값을 쓰기"""
        raise NotImplementedError("TODO")

    def permute(self, order: tuple[int, ...]) -> TensorData:
        """차원 순서를 바꾼 새로운 뷰 반환 (데이터 복사 없음)

        예: (2, 3, 4).permute(2, 0, 1) → shape (4, 2, 3)
        """
        raise NotImplementedError("TODO")

    def __repr__(self) -> str:
        return f"TensorData(shape={self._shape}, strides={self._strides})"
