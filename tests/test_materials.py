import pytest

from materials import parse_material

# Tag streams recorded from shipped BGFs (.scratch/probe/matprobe.py output).
TAIL = "0c000d000e000f0000803f100000803f110000803f120000803f1300000000"


def test_unkeyed_bark() -> None:  # Baumstamm_01.bgf, bark_2.bmp
    m = parse_material("bark_2.bmp", bytes.fromhex("0a000b00" + TAIL))
    assert (m.color_key, m.alpha_type, m.alpha) == (False, 0, None)


def test_keyed_cage() -> None:  # Kaefig.bgf, kaefig.bmp: props 0x03, bit 0 set
    assert parse_material("kaefig.bmp", bytes.fromhex("0a000b03" + TAIL)).color_key


def test_flag_bit1_is_not_colour_key() -> None:  # ub_FLAGGENMAST.bgf: props 0x02
    assert not parse_material("flag.bmp", bytes.fromhex("0a000b02" + TAIL)).color_key


def test_optional_alpha_value() -> None:  # Flasche_5er.bgf, Glasflasche.bmp
    m = parse_material("Glasflasche.bmp", bytes.fromhex("0a0126bf0b01" + TAIL))
    assert (m.color_key, m.alpha_type, m.alpha) == (True, 1, 0xBF)


@pytest.mark.parametrize("tags", ["", "0b00", "0a00", "0a000c00"])
def test_malformed_raises(tags: str) -> None:
    with pytest.raises((ValueError, IndexError)):
        parse_material("x.bmp", bytes.fromhex(tags))
