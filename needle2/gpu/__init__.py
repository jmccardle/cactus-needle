"""Needle 2 GPU port.

`driver.py`  -- shape-stable greedy decode over any forward function (the reference,
                or a later scan-based rewrite). Shared by the parity gate and every
                benchmark so they cannot drift apart.
`golden.py`  -- the correctness gate: token-ID equality against a committed golden set.

The reference implementation itself lives on the `upstream/v2` branch and is put on
sys.path by `needle2/extract/v2ref.py`. Nothing here forks it.
"""
