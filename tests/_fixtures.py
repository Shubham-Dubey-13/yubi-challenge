"""Shared, lazily built fixtures (one fitted engine for the whole suite)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from illiq.engine import IlliqPricer  # noqa: E402
from illiq.synth import generate_market, split_by_issuer  # noqa: E402

_cache = {}


def fitted(seed: int = 0, n_issuers: int = 1500):
    key = (seed, n_issuers)
    if key not in _cache:
        m = generate_market(n_issuers, seed)
        tr, ca, te = split_by_issuer(m, seed=seed)
        _cache[key] = (IlliqPricer(seed=seed).fit(tr, ca), tr, ca, te)
    return _cache[key]
