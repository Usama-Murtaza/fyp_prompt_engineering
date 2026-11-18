"""Reproducible sampling (proposal Section 2.6.3).

Every function takes an explicit random.Random object, so the same seed always gives
the same sample. The selected item IDs are also written to manifest files, so the
sample can be rebuilt exactly even if a future Python changes its random algorithms.
"""
import random
from collections import defaultdict


def make_rng(seed, label: str) -> random.Random:
    """One independent random stream per purpose, e.g. make_rng(20261118, 'mmlu-main')."""
    return random.Random(f"{seed}-{label}")


def largest_remainder_allocation(counts: dict, n: int) -> dict:
    """Split n slots across groups in proportion to their sizes (Hamilton's method).

    Each group first gets the whole-number part of its exact share; leftover slots go
    to the groups with the largest fractional parts (ties broken by group name).
    """
    total = sum(counts.values())
    if n > total:
        raise ValueError(f"Cannot draw {n} items from {total}")
    exact = {g: n * c / total for g, c in counts.items()}
    alloc = {g: int(x) for g, x in exact.items()}
    leftover = n - sum(alloc.values())
    order = sorted(exact, key=lambda g: (-(exact[g] - alloc[g]), g))
    for g in order[:leftover]:
        alloc[g] += 1
    return alloc


def uniform_sample(items: list, n: int, rng: random.Random) -> list:
    """Simple random sample of n items without replacement, in a random order."""
    if n > len(items):
        raise ValueError(f"Cannot draw {n} items from {len(items)}")
    ordered = sorted(items, key=lambda it: it["item_id"])   # input order cannot affect result
    return rng.sample(ordered, n)


def stratified_sample(items: list, n: int, key: str, rng: random.Random):
    """Proportional stratified sample. Returns (sample, allocation-per-stratum)."""
    groups = defaultdict(list)
    for it in items:
        groups[it[key]].append(it)
    alloc = largest_remainder_allocation({g: len(v) for g, v in groups.items()}, n)
    sample = []
    for g in sorted(groups):
        sample.extend(uniform_sample(groups[g], alloc[g], rng))
    rng.shuffle(sample)
    return sample, dict(sorted(alloc.items()))
