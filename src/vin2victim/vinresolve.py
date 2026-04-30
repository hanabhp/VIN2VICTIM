"""S1 VinResolve: decompose a 17-character VIN and compute identity entropy.

The VIN structure is defined by 49 CFR Part 565 (and ISO 3779 internationally).
The 17 characters split into:

    positions 1-3    World Manufacturer Identifier (WMI)
    positions 4-8    Vehicle Descriptor Section (VDS): body, engine, transmission
    position  9      check digit, deterministic from the rest
    position  10     model year code
    position  11     assembly plant
    positions 12-17  sequential serial number

Letters I, O, Q are not used (they look like 1, 0, 0).

This module does two things. It validates and decomposes a VIN into those
fields, and it computes an upper-bound estimate of identity entropy, which
the paper uses to argue that VINs are stronger correlators than mobile
advertising IDs. The entropy numbers here match the footnote in the paper.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Final

# Characters allowed in a VIN. I, O, Q are explicitly excluded by SAE J853.
_VIN_ALPHABET: Final[str] = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"
_VIN_PATTERN: Final[re.Pattern[str]] = re.compile(rf"^[{_VIN_ALPHABET}]{{17}}$")

# Transliteration table for the check-digit calculation (49 CFR 565.15).
_TRANSLIT: Final[dict[str, int]] = {
    "A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7, "H": 8,
    "J": 1, "K": 2, "L": 3, "M": 4, "N": 5, "P": 7, "R": 9,
    "S": 2, "T": 3, "U": 4, "V": 5, "W": 6, "X": 7, "Y": 8, "Z": 9,
    **{str(d): d for d in range(10)},
}

# Position weights for the check digit (positions 1..17, position 9 weight is 0).
_WEIGHTS: Final[tuple[int, ...]] = (8, 7, 6, 5, 4, 3, 2, 10, 0,
                                    9, 8, 7, 6, 5, 4, 3, 2)

# Model-year codes per SAE J853, repeating on a 30-year cycle.
_YEAR_CODES: Final[dict[str, list[int]]] = {
    "A": [1980, 2010], "B": [1981, 2011], "C": [1982, 2012],
    "D": [1983, 2013], "E": [1984, 2014], "F": [1985, 2015],
    "G": [1986, 2016], "H": [1987, 2017], "J": [1988, 2018],
    "K": [1989, 2019], "L": [1990, 2020], "M": [1991, 2021],
    "N": [1992, 2022], "P": [1993, 2023], "R": [1994, 2024],
    "S": [1995, 2025], "T": [1996, 2026], "V": [1997, 2027],
    "W": [1998, 2028], "X": [1999, 2029], "Y": [2000, 2030],
    "1": [2001, 2031], "2": [2002, 2032], "3": [2003, 2033],
    "4": [2004, 2034], "5": [2005, 2035], "6": [2006, 2036],
    "7": [2007, 2037], "8": [2008, 2038], "9": [2009, 2039],
}

# Approximate counts used for entropy estimation. These are upper bounds, so
# the resulting entropy is an upper bound; the actual attack is easier.
ACTIVE_WMI_COUNT: Final[int] = 600           # active WMIs in NHTSA's registry
VDS_COMBINATIONS_PER_WMI: Final[int] = 130   # body x engine x transmission
ASSEMBLY_PLANTS_PER_MFR: Final[int] = 8      # typical
YEARS_ON_ROAD: Final[int] = 30               # 30-year repeating cycle
SERIAL_RANGE: Final[int] = 1_000_000         # six-digit sequential


@dataclass(frozen=True)
class VinDecomposition:
    """Structured fields parsed from a 17-character VIN.

    Attributes
    ----------
    vin : str
        The original 17-character string (uppercased, validated).
    wmi : str
        Positions 1-3, World Manufacturer Identifier.
    vds : str
        Positions 4-8, Vehicle Descriptor Section.
    check_digit : str
        Position 9.
    year_code : str
        Position 10.
    plant : str
        Position 11, assembly plant.
    serial : str
        Positions 12-17, sequential serial.
    candidate_years : list[int]
        Calendar years consistent with `year_code` (the code repeats every
        30 years, so two values are returned for most codes).
    check_digit_valid : bool
        True if the parsed check digit matches the value computed from the
        weighted sum of the remaining 16 positions.
    """

    vin: str
    wmi: str
    vds: str
    check_digit: str
    year_code: str
    plant: str
    serial: str
    candidate_years: list[int]
    check_digit_valid: bool

    @property
    def has_redacted_serial(self) -> bool:
        """True if the serial-number positions are missing (all zeros)."""
        return self.serial == "000000"


@dataclass(frozen=True)
class VinEntropy:
    """Identity entropy estimate for a VIN, in bits.

    This is the structural upper bound used in the paper's footnote. The
    real-world entropy is lower because manufacturers do not populate all
    combinations uniformly, which makes the attack easier rather than harder.
    """

    full_bits: float            # entropy when all 17 positions are visible
    redacted_bits: float        # entropy when serial (positions 12-17) is hidden
    components: dict[str, float]


def is_valid(vin: str) -> bool:
    """Return True if `vin` is syntactically a valid 17-character VIN.

    This checks length, alphabet (no I, O, Q), and the check digit. It does
    not validate that the WMI is registered with NHTSA, since that requires
    a network query.
    """
    if not isinstance(vin, str):
        return False
    upper = vin.upper().strip()
    if not _VIN_PATTERN.match(upper):
        return False
    return _check_digit_valid(upper)


def decode(vin: str) -> VinDecomposition:
    """Decompose a VIN into its structured fields.

    Parameters
    ----------
    vin : str
        A 17-character VIN. Whitespace and case are normalised.

    Returns
    -------
    VinDecomposition

    Raises
    ------
    ValueError
        If `vin` does not match the 17-character VIN syntax. Note that an
        invalid check digit does *not* raise; the field
        `check_digit_valid` reports it instead, so callers can decide how
        strict to be.
    """
    upper = vin.upper().strip()
    if not _VIN_PATTERN.match(upper):
        raise ValueError(
            f"VIN must be 17 characters from the SAE J853 alphabet "
            f"(no I, O, Q); got {vin!r}"
        )
    return VinDecomposition(
        vin=upper,
        wmi=upper[0:3],
        vds=upper[3:8],
        check_digit=upper[8],
        year_code=upper[9],
        plant=upper[10],
        serial=upper[11:17],
        candidate_years=list(_YEAR_CODES.get(upper[9], [])),
        check_digit_valid=_check_digit_valid(upper),
    )


def entropy(
    vin: str | VinDecomposition | None = None,
    *,
    active_wmi_count: int = ACTIVE_WMI_COUNT,
    vds_combinations: int = VDS_COMBINATIONS_PER_WMI,
    plants_per_mfr: int = ASSEMBLY_PLANTS_PER_MFR,
    years_on_road: int = YEARS_ON_ROAD,
    serial_range: int = SERIAL_RANGE,
) -> VinEntropy:
    """Compute the identity entropy of the VIN structure, in bits.

    The default arguments produce the ~44-bit number from the paper's
    footnote. Pass a specific `vin` only for symmetry; the result is the
    same for any well-formed VIN, because entropy here is a property of
    the VIN encoding scheme, not of any single instance.

    The bit budget breaks down as:

        WMI:           log2(600)             ~= 9.2 bits
        VDS:           log2(130)             ~= 7.0 bits
        check digit:                            0.0 bits   (deterministic)
        year:          log2(30)              ~= 4.9 bits
        plant:         log2(8)               ~= 3.0 bits
        serial:        log2(1_000_000)       ~= 19.9 bits
        --------------------------------------
        total:                                ~= 44 bits
    """
    _ = vin  # accepted for symmetry; the calculation is structure-only
    components = {
        "wmi": _safe_log2(active_wmi_count),
        "vds": _safe_log2(vds_combinations),
        "check_digit": 0.0,
        "year": _safe_log2(years_on_road),
        "plant": _safe_log2(plants_per_mfr),
        "serial": _safe_log2(serial_range),
    }
    full = sum(components.values())
    redacted = full - components["serial"]
    return VinEntropy(full_bits=full, redacted_bits=redacted, components=components)


def anonymity_set(
    fleet_size: int,
    *,
    redacted: bool = False,
    entropy_bits: float | None = None,
) -> float:
    """Mean anonymity-set size for a VIN against a fleet of `fleet_size`.

    With entropy `H` bits and `N` vehicles, each VIN bucket holds on average
    `N / 2**H` vehicles. The paper reports about 17 for the redacted case
    against the U.S. fleet of ~285M.
    """
    if fleet_size <= 0:
        raise ValueError(f"fleet_size must be positive; got {fleet_size}")
    if entropy_bits is None:
        e = entropy()
        entropy_bits = e.redacted_bits if redacted else e.full_bits
    return fleet_size / (2.0 ** entropy_bits)


def _check_digit_valid(vin: str) -> bool:
    """Return True if the position-9 character matches the weighted sum."""
    try:
        total = sum(_TRANSLIT[ch] * w for ch, w in zip(vin, _WEIGHTS, strict=True))
    except KeyError:
        return False
    remainder = total % 11
    expected = "X" if remainder == 10 else str(remainder)
    return vin[8] == expected


def _safe_log2(x: float) -> float:
    if x <= 0:
        raise ValueError(f"entropy components must be positive; got {x}")
    return math.log2(x)
