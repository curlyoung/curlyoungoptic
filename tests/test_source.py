import numpy as np
import pytest

from curlyoungoptic.source import (
    bits_to_int,
    bits_to_ints,
    generate_bits,
    int_to_bits,
    ints_to_bits,
)


def test_bit_order_and_padding():
    bits = int_to_bits(5, 4)
    np.testing.assert_array_equal(bits, [0, 1, 0, 1])
    assert bits.dtype == np.uint8
    assert bits_to_int(bits) == 5


@pytest.mark.parametrize("width", [1, 2, 7, 8, 9, 16])
def test_label_arrays_follow_msb_first_order(width):
    labels = np.array([0, 1, 2**width - 1, 2**(width - 1)], dtype=np.uint16)[::-1]
    expected = np.array([list(f"{x:0{width}b}") for x in labels], dtype=np.uint8)
    np.testing.assert_array_equal(ints_to_bits(labels, width), expected)
    assert bits_to_ints(expected) == labels.tolist()
    with pytest.raises(ValueError):
        ints_to_bits(np.array([2**width]), width)


def test_wide_integer_round_trip():
    values = [0, 1 << 64, (1 << 65) - 1]
    groups = ints_to_bits(values, 65)
    assert groups.shape == (3, 65)
    assert bits_to_ints(groups) == values


def test_integer_overflow():
    with pytest.raises(ValueError):
        int_to_bits(16, 4)


def test_empty_bit_source():
    assert generate_bits(0).shape == (0,)


@pytest.mark.parametrize("count, error", [(-1, ValueError), (True, TypeError), (2.5, TypeError)])
def test_invalid_bit_count(count, error):
    with pytest.raises(error):
        generate_bits(count)
