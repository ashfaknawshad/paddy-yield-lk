"""Canonical district names, spelling aliases and representative coordinates.

Coordinates are the district capital towns (approximate). They are used only to
query point weather data, so treat them as a known limitation in the data card.
"""

from __future__ import annotations

import re

DISTRICTS: dict[str, tuple[float, float]] = {
    "Colombo": (6.9271, 79.8612),
    "Gampaha": (7.0873, 80.0144),
    "Kalutara": (6.5854, 79.9607),
    "Kandy": (7.2906, 80.6337),
    "Matale": (7.4675, 80.6234),
    "Nuwara Eliya": (6.9497, 80.7891),
    "Galle": (6.0535, 80.2210),
    "Matara": (5.9549, 80.5550),
    "Hambantota": (6.1241, 81.1185),
    "Jaffna": (9.6615, 80.0255),
    "Kilinochchi": (9.3803, 80.3770),
    "Mannar": (8.9810, 79.9044),
    "Vavuniya": (8.7514, 80.4971),
    "Mullaitivu": (9.2671, 80.8142),
    "Batticaloa": (7.7310, 81.6747),
    "Ampara": (7.2975, 81.6820),
    "Kalmunai": (7.4167, 81.8167),
    "Trincomalee": (8.5874, 81.2152),
    "Kurunegala": (7.4863, 80.3623),
    "Puttalam": (8.0362, 79.8283),
    "Anuradhapura": (8.3114, 80.4037),
    "Polonnaruwa": (7.9403, 81.0188),
    "Badulla": (6.9934, 81.0550),
    "Monaragala": (6.8728, 81.3507),
    "Ratnapura": (6.6828, 80.3992),
    "Kegalle": (7.2513, 80.3464),
    "Mahaweli H": (8.1500, 80.3000),
    "Udawalawe": (6.4300, 80.8500),
}
"""Mahaweli System H and Udawalawe are irrigation systems that DCS reports as their own rows."""

ALIASES: dict[str, str] = {
    "moneragala": "Monaragala",
    "monaragala": "Monaragala",
    "nuwaraeliya": "Nuwara Eliya",
    "nuweraeliya": "Nuwara Eliya",
    "mulativu": "Mullaitivu",
    "mullativu": "Mullaitivu",
    "mullaitivu": "Mullaitivu",
    "mullaittivu": "Mullaitivu",
    "kilinochchi": "Kilinochchi",
    "killinochchi": "Kilinochchi",
    "trincomalee": "Trincomalee",
    "trinco": "Trincomalee",
    "polonnaruwa": "Polonnaruwa",
    "polonnaruva": "Polonnaruwa",
    "anuradhapura": "Anuradhapura",
    "ratnapura": "Ratnapura",
    "rathnapura": "Ratnapura",
    "kegalle": "Kegalle",
    "kegalla": "Kegalle",
    "batticaloa": "Batticaloa",
    "ampara": "Ampara",
    "digamadulla": "Ampara",
    "kalmunai": "Kalmunai",
    "mahawelih": "Mahaweli H",
    "mahaweli": "Mahaweli H",
    "udawalawe": "Udawalawe",
    "uda walawe": "Udawalawe",
}


def _key(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


_LOOKUP: dict[str, str] = {_key(d): d for d in DISTRICTS}
_LOOKUP.update(ALIASES)


def normalise_district(name: str) -> str | None:
    """Return the canonical district name, or None if the text is not a district."""
    return _LOOKUP.get(_key(name))
