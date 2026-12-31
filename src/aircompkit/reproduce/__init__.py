"""Paper reproductions (FEATURES R1-R3). Each module registers a ``reproduction`` entry:
a callable ``run(trials=None, quick=False, out=None) -> dict``; ``CHECKS[name](result)``
returns the tolerance checks that the reproduction CI enforces (``--check``).

    aircompkit reproduce               # list
    aircompkit reproduce yang2020 --quick --check --out results/yang2020
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from aircompkit.reproduce import sifaou2022, yang2020, zhu2020

CHECKS: dict[str, Callable[[dict[str, Any]], list[tuple[str, bool, str]]]] = {
    "sifaou2022": sifaou2022.check, "yang2020": yang2020.check, "zhu2020": zhu2020.check}


#: published trends that the checks do *not* cover because they are not reproduced
NOT_REPRODUCED: dict[str, list[str]] = {
    "yang2020": ["the paper's SDR curve (its feasibility-form SDR is weaker than the one here)"],
    "zhu2020": ["Fig. 7(b): the fall in accuracy at a large scheduling radius (noise-limited regime)"]}


def report(name: str, res: dict[str, Any]) -> bool:
    """Print the checks of reproduction ``name`` on ``res``; ``True`` when all pass."""
    checks = CHECKS[name](res)
    print(f"\nchecks ({name}):")
    for label, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))
    for trend in NOT_REPRODUCED.get(name, []):
        print(f"  [NOT REPRODUCED] {trend}")
    return all(ok for _, ok, _ in checks)
