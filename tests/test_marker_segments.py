import numpy as np
import pytest

import ojph


def find_segment(codestream, marker):
    position = 2
    while codestream[position + 1] != marker:
        position += 2 + int.from_bytes(codestream[position + 2:position + 4], 'big')
    return position


def random_codestream(**keywords):
    image = np.random.default_rng(0).integers(0, 256, (40, 52), dtype=np.uint8)
    codestream = ojph.imwrite_to_memory(image, tlm_marker=False, **keywords)
    return image, bytearray(codestream)


def read(codestream):
    return ojph.imread_from_memory(np.frombuffer(codestream, np.uint8))


# ISO/IEC 15444-1, A.6.4 and A.6.5: a QCD or QCC marker segment in a tile-part
# header overrides the main header for that tile.
@pytest.mark.parametrize('marker', [0x5C, 0x5D])
@pytest.mark.parametrize('wavelet', ['rev53', 'irv97'])
def test_quantization_in_a_tile_part_header(wavelet, marker):
    image, codestream = random_codestream(wavelet=wavelet, num_decompositions=2)
    qcd = find_segment(codestream, 0x5C)
    end = qcd + 2 + int.from_bytes(codestream[qcd + 2:qcd + 4], 'big')
    values = bytearray(codestream[qcd + 4:end])
    values[0] += 1 << 5
    body = (b'\0' if marker == 0x5D else b'') + values
    segment = bytes([0xFF, marker]) + (len(body) + 2).to_bytes(2, 'big') + body

    start = find_segment(codestream, 0x90)
    in_main_header = codestream[:start] + segment + codestream[start:]
    length = int.from_bytes(codestream[start + 6:start + 10], 'big')
    in_tile_part = bytearray(codestream)
    in_tile_part[start + 6:start + 10] = (length + len(segment)).to_bytes(4, 'big')
    in_tile_part[start + 12:start + 12] = segment

    expected = read(in_main_header)
    assert not np.array_equal(expected, read(codestream))
    np.testing.assert_array_equal(read(in_tile_part), expected)


# ISO/IEC 15444-2, Table A.27 and Equation H-3: with A = -1 and E = 0, the
# offset B of the predict step is subtracted from every odd sample.
def test_lifting_offset_beyond_16_bits():
    image, codestream = random_codestream(wavelet='rev12', num_decompositions=1)
    np.testing.assert_array_equal(read(codestream), image)
    atk = find_segment(codestream, 0x79)
    offset = 12000
    codestream[atk + 16:atk + 18] = (-offset).to_bytes(2, 'big', signed=True)

    expected = image.astype(np.int64)
    expected[:, 1::2] += offset
    expected[1::2] += offset
    expected[1::2, 1::2] += offset
    np.testing.assert_array_equal(read(codestream), np.clip(expected, 0, 255))
