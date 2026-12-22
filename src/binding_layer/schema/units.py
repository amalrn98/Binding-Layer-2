"""Pint-backed physical and operational unit registry for Principle 1 (Typed Interface).

Unifies SI physics units (N, kN, kg, m, s, deg, Pa, K, J) with formal/resource/social
domain units (hour, person_hour, usd, task_unit, dimensionless indices) so that every
quantity crossing the Binding Layer is dimensionally validated before simulation runs.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import pint


@lru_cache(maxsize=1)
def get_unit_registry() -> pint.UnitRegistry:
    """Return the singleton Pint UnitRegistry extended with operational/risk units."""
    ureg = pint.UnitRegistry(autoconvert_offset_to_baseunit=True)
    custom_defs = [
        "task_unit = [task] = tu",
        "person_hour = hour = ph",
        "usd = [currency] = USD",
        "risk_index = dimensionless = risk",
        "fatigue_index = dimensionless = fatigue",
        "safety_factor = dimensionless = sf",
        "ratio = dimensionless",
        "coeff = dimensionless",
        "count_unit = dimensionless = count",
        "severity_unit = dimensionless = sev",
    ]
    for line in custom_defs:
        ureg.define(line)
    return ureg


_REGISTERED_PLUGIN_UNITS: set[str] = set()


def register_units(definitions: tuple[str, ...] | list[str]) -> None:
    """Idempotently register domain-plugin unit definitions into the shared Pint registry."""
    ureg = get_unit_registry()
    for line in definitions:
        defn = line.strip()
        if not defn or defn in _REGISTERED_PLUGIN_UNITS:
            continue
        unit_lhs = defn.split("=")[0].strip()
        try:
            ureg.parse_units(unit_lhs)
            _REGISTERED_PLUGIN_UNITS.add(defn)
        except Exception:
            ureg.define(defn)
            _REGISTERED_PLUGIN_UNITS.add(defn)


def normalize_unit_name(unit: str) -> str:
    """Normalize common aliases into canonical Pint unit names."""
    aliases = {
        "": "dimensionless",
        "1": "dimensionless",
        "none": "dimensionless",
        "unitless": "dimensionless",
        "deg": "degree",
        "degrees": "degree",
        "hr": "hour",
        "hrs": "hour",
        "hours": "hour",
        "h": "hour",
        "sec": "second",
        "secs": "second",
        "s": "second",
        "$": "usd",
        "dollars": "usd",
        "kn": "kN",
        "n": "N",
        "mpa": "MPa",
        "kpa": "kPa",
        "pa": "Pa",
        "k": "kelvin",
        "kelvins": "kelvin",
        "c": "degC",
        "celsius": "degC",
        "degc": "degC",
        "m/s2": "m/s**2",
        "m/s^2": "m/s**2",
        "kg/m3": "kg/m**3",
        "kg/m^3": "kg/m**3",
        "ph": "person_hour",
        "tu": "task_unit",
        "sf": "safety_factor",
        "risk": "risk_index",
        "fatigue": "fatigue_index",
    }
    stripped = unit.strip()
    return aliases.get(stripped.lower(), stripped)


def validate_unit(unit: str) -> str:
    """Validate that a unit string parses cleanly in the shared registry."""
    ureg = get_unit_registry()
    canon = normalize_unit_name(unit)
    try:
        ureg.parse_units(canon)
    except Exception as exc:
        raise ValueError(f"Unknown or invalid unit '{unit}' (normalized: '{canon}'): {exc}") from exc
    return canon


def convert_value(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a scalar value between compatible units; raise ValueError on mismatch."""
    ureg = get_unit_registry()
    u_from = normalize_unit_name(from_unit)
    u_to = normalize_unit_name(to_unit)
    if u_from == u_to:
        return float(value)
    try:
        q = ureg.Quantity(float(value), u_from)
        return float(q.to(u_to).magnitude)
    except Exception as exc:
        raise ValueError(f"Incompatible unit conversion from '{from_unit}' to '{to_unit}': {exc}") from exc


def are_compatible(unit_a: str, unit_b: str) -> bool:
    """Return True if two unit strings share compatible dimensionality."""
    ureg = get_unit_registry()
    try:
        qa = ureg.Quantity(1.0, normalize_unit_name(unit_a))
        qb = ureg.Quantity(1.0, normalize_unit_name(unit_b))
        return qa.is_compatible_with(qb)
    except Exception:
        return False


def to_si_base(value: float, unit: str) -> Tuple[float, str]:
    """Convert a quantity to its canonical base-unit representation."""
    ureg = get_unit_registry()
    u = normalize_unit_name(unit)
    q = ureg.Quantity(float(value), u).to_base_units()
    return float(q.magnitude), str(q.units)
