"""Module 2 - TensorData 테스트"""

import pytest

from module2.tensor_data import (
    TensorData,
    index_to_position,
    shape_broadcast,
    strides_from_shape,
    to_index,
)


class TestIndexing:
    def test_index_to_position(self):
        assert index_to_position((1, 2), (3, 1)) == 5
        assert index_to_position((0, 0), (3, 1)) == 0

    def test_to_index(self):
        assert to_index(5, (2, 3)) == (1, 2)
        assert to_index(0, (2, 3)) == (0, 0)

    def test_strides_from_shape(self):
        assert strides_from_shape((2, 3, 4)) == (12, 4, 1)
        assert strides_from_shape((5,)) == (1,)


class TestBroadcast:
    def test_same_shape(self):
        assert shape_broadcast((2, 3), (2, 3)) == (2, 3)

    def test_expand_dim(self):
        assert shape_broadcast((2, 1, 3), (4, 3)) == (2, 4, 3)

    def test_scalar(self):
        assert shape_broadcast((3, 4), (1,)) == (3, 4)

    def test_incompatible(self):
        with pytest.raises(IndexError):
            shape_broadcast((2, 3), (4, 5))


class TestTensorData:
    def test_get_set(self):
        td = TensorData([0.0] * 6, (2, 3))
        td.set((1, 2), 42.0)
        assert td.get((1, 2)) == 42.0

    def test_size(self):
        td = TensorData([0.0] * 24, (2, 3, 4))
        assert td.size == 24

    def test_permute(self):
        td = TensorData(list(range(24)), (2, 3, 4))
        tp = td.permute((2, 0, 1))
        assert tp.shape == (4, 2, 3)
