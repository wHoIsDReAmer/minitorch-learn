"""Module 0 - Higher Order Functions 테스트"""

from module0.higher_order import addLists, map, negList, prod, reduce, sum, zipWith


class TestHigherOrder:
    def test_map(self):
        double = map(lambda x: x * 2)
        assert double([1.0, 2.0, 3.0]) == [2.0, 4.0, 6.0]

    def test_negList(self):
        assert negList([1.0, -2.0, 3.0]) == [-1.0, 2.0, -3.0]

    def test_zipWith(self):
        add_pairs = zipWith(lambda x, y: x + y)
        assert add_pairs([1.0, 2.0], [3.0, 4.0]) == [4.0, 6.0]

    def test_addLists(self):
        assert addLists([1.0, 2.0], [3.0, 4.0]) == [4.0, 6.0]

    def test_reduce(self):
        sum_fn = reduce(lambda x, y: x + y, 0.0)
        assert sum_fn([1.0, 2.0, 3.0]) == 6.0

    def test_sum(self):
        assert sum([1.0, 2.0, 3.0]) == 6.0
        assert sum([]) == 0.0

    def test_prod(self):
        assert prod([1.0, 2.0, 3.0]) == 6.0
        assert prod([]) == 1.0
