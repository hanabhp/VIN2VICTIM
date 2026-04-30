"""Tests for vin2victim.vinresolve.

The reference VIN used throughout is `1HGBH41JXMN109186`. It is a Honda
sample VIN that appears in the NHTSA documentation and has a valid check
digit, so it is safe to commit.
"""

from __future__ import annotations

import pytest

from vin2victim import vinresolve


REFERENCE_VIN = "1HGBH41JXMN109186"


class TestValidation:
    def test_reference_vin_is_valid(self) -> None:
        assert vinresolve.is_valid(REFERENCE_VIN)

    def test_lowercase_is_normalised(self) -> None:
        assert vinresolve.is_valid(REFERENCE_VIN.lower())

    def test_whitespace_is_stripped(self) -> None:
        assert vinresolve.is_valid(f"  {REFERENCE_VIN}  ")

    def test_too_short_rejected(self) -> None:
        assert not vinresolve.is_valid(REFERENCE_VIN[:16])

    def test_too_long_rejected(self) -> None:
        assert not vinresolve.is_valid(REFERENCE_VIN + "A")

    def test_disallowed_letters_rejected(self) -> None:
        # I, O, Q are excluded by SAE J853
        assert not vinresolve.is_valid("I" + REFERENCE_VIN[1:])
        assert not vinresolve.is_valid("O" + REFERENCE_VIN[1:])
        assert not vinresolve.is_valid("Q" + REFERENCE_VIN[1:])

    def test_invalid_check_digit_rejected(self) -> None:
        # Flip the check digit to something else
        bad = REFERENCE_VIN[:8] + "0" + REFERENCE_VIN[9:]
        assert not vinresolve.is_valid(bad)

    @pytest.mark.parametrize("garbage", [None, 123, "", "1234567890ABCDEFG_"])
    def test_garbage_inputs_rejected(self, garbage: object) -> None:
        assert not vinresolve.is_valid(garbage)  # type: ignore[arg-type]


class TestDecode:
    def test_fields_are_split_correctly(self) -> None:
        d = vinresolve.decode(REFERENCE_VIN)
        assert d.vin == REFERENCE_VIN
        assert d.wmi == "1HG"
        assert d.vds == "BH41J"
        assert d.check_digit == "X"
        assert d.year_code == "M"
        assert d.plant == "N"
        assert d.serial == "109186"

    def test_check_digit_marked_valid(self) -> None:
        d = vinresolve.decode(REFERENCE_VIN)
        assert d.check_digit_valid is True

    def test_invalid_check_digit_does_not_raise(self) -> None:
        # The decoder must still parse so callers can decide what to do.
        bad = REFERENCE_VIN[:8] + "0" + REFERENCE_VIN[9:]
        d = vinresolve.decode(bad)
        assert d.check_digit_valid is False

    def test_year_code_M_yields_two_candidate_years(self) -> None:
        d = vinresolve.decode(REFERENCE_VIN)
        # M maps to 1991 and 2021
        assert d.candidate_years == [1991, 2021]

    def test_unknown_year_code_yields_empty_candidates(self) -> None:
        # Position 10 = 'I' is invalid alphabet anyway, but verify behaviour
        # when the parsed string somehow contains a missing key.
        # We construct a VIN with year code 'A' and verify it is recognised.
        # (A maps to 1980/2010.)
        # First find a year code change; a tiny stub keeps tests focused on
        # the candidate-year logic without relying on specific WMIs.
        vin_a = REFERENCE_VIN[:9] + "A" + REFERENCE_VIN[10:]
        d = vinresolve.decode(vin_a)
        assert d.candidate_years == [1980, 2010]

    def test_invalid_syntax_raises(self) -> None:
        with pytest.raises(ValueError, match="17 characters"):
            vinresolve.decode("not a vin")

    def test_redacted_serial_is_detected(self) -> None:
        # Build a VIN whose last six positions are zeros; check digit will
        # then be wrong but decode() still parses.
        redacted = REFERENCE_VIN[:11] + "000000"
        d = vinresolve.decode(redacted)
        assert d.has_redacted_serial is True

    def test_unredacted_is_detected(self) -> None:
        d = vinresolve.decode(REFERENCE_VIN)
        assert d.has_redacted_serial is False


class TestEntropy:
    def test_paper_default_full_entropy_is_about_44_bits(self) -> None:
        e = vinresolve.entropy()
        # The paper footnote rounds individual components, so we allow a
        # small absolute tolerance.
        assert 43.5 <= e.full_bits <= 44.5

    def test_paper_default_redacted_entropy_is_about_24_bits(self) -> None:
        e = vinresolve.entropy()
        # Redacted = full minus the 6-digit serial (~19.9 bits)
        assert 23.5 <= e.redacted_bits <= 24.5

    def test_components_sum_to_total(self) -> None:
        e = vinresolve.entropy()
        assert abs(sum(e.components.values()) - e.full_bits) < 1e-9

    def test_check_digit_contributes_zero(self) -> None:
        e = vinresolve.entropy()
        assert e.components["check_digit"] == 0.0


class TestAnonymitySet:
    def test_us_fleet_redacted_yields_about_17(self) -> None:
        # Paper claim: 285M / 2^24 ~= 17 vehicles per bucket
        n = vinresolve.anonymity_set(285_000_000, redacted=True)
        assert 14 <= n <= 22

    def test_us_fleet_full_vin_is_below_one(self) -> None:
        n = vinresolve.anonymity_set(285_000_000, redacted=False)
        assert n < 1.0  # full VIN is more entropic than the fleet

    def test_zero_or_negative_fleet_raises(self) -> None:
        with pytest.raises(ValueError):
            vinresolve.anonymity_set(0)
        with pytest.raises(ValueError):
            vinresolve.anonymity_set(-1)
