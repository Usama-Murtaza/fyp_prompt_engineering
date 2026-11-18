"""Tests for src/sampling.py. Run with:  python -m pytest"""
from src.sampling import largest_remainder_allocation, make_rng, stratified_sample, uniform_sample


def _items(n, groups=("a",)):
    return [{"item_id": f"x{i:04d}", "g": groups[i % len(groups)]} for i in range(n)]


def test_allocation_sums_to_n_and_is_proportional():
    alloc = largest_remainder_allocation({"big": 700, "mid": 200, "small": 100}, 20)
    assert sum(alloc.values()) == 20
    assert alloc == {"big": 14, "mid": 4, "small": 2}


def test_allocation_rounds_by_largest_remainder():
    alloc = largest_remainder_allocation({"a": 1, "b": 1, "c": 1}, 2)
    assert sum(alloc.values()) == 2 and max(alloc.values()) == 1


def test_same_seed_same_sample_different_seed_different_sample():
    items = _items(500)
    s1 = [i["item_id"] for i in uniform_sample(items, 50, make_rng(1, "t"))]
    s2 = [i["item_id"] for i in uniform_sample(items, 50, make_rng(1, "t"))]
    s3 = [i["item_id"] for i in uniform_sample(items, 50, make_rng(2, "t"))]
    assert s1 == s2 and s1 != s3 and len(set(s1)) == 50


def test_input_order_does_not_change_sample():
    items = _items(300)
    a = uniform_sample(items, 30, make_rng(5, "t"))
    b = uniform_sample(list(reversed(items)), 30, make_rng(5, "t"))
    assert a == b


def test_stratified_sample_matches_allocation():
    items = _items(900, groups=("a", "a", "b"))      # 600 a, 300 b
    sample, alloc = stratified_sample(items, 30, "g", make_rng(3, "t"))
    assert alloc == {"a": 20, "b": 10}
    assert sum(1 for s in sample if s["g"] == "a") == 20 and len(sample) == 30
