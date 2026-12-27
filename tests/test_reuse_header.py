"""peek_j2c_fd(return_header=True) and read_j2c_fd_into(header=...)."""
import errno
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from ojph._imread import imread_from_memory
from ojph._imwrite import imwrite, imwrite_to_memory
from ojph.ojph_bindings import (
    Codestream, MemOutfile, Size, peek_j2c_fd, read_j2c_fd_into,
)

PEEK_BYTES = 65536
NUM_DECOMPOSITIONS = 4
LEVELS = range(NUM_DECOMPOSITIONS + 1)


def _encode(size, *, tlm_marker=True):
    # Noise does not compress: about 1.1 bytes for each pixel.
    image = np.random.default_rng(size).integers(0, 256, (size, size), np.uint8)
    return np.frombuffer(bytes(imwrite_to_memory(
        image, channel_order='HW', num_decompositions=NUM_DECOMPOSITIONS,
        progression_order='RLCP', tlm_marker=tlm_marker,
    )), np.uint8)


def _bytes_needed(data, level):
    """The end of the last tile-part of ``level``, and the two bytes after it
    that the EOC marker replaces."""
    data = data.tobytes()
    position = data.index(b'\xff\x90')
    for _ in range(NUM_DECOMPOSITIONS + 1 - level):
        assert data[position:position + 2] == b'\xff\x90'
        position += int.from_bytes(data[position + 6:position + 10], 'big')
    return position + 2


def _read(fd, offset, data, level, **kwargs):
    out = np.empty(imread_from_memory(data, level=level).shape, np.uint8)
    read_j2c_fd_into(fd, offset, data.size, out, level, 0, 255, **kwargs)
    return out


@pytest.fixture
def open_codestream(tmp_path):
    fds = []

    def open_codestream(data, offset=0):
        path = tmp_path / f'{len(fds)}.j2c'
        # Bytes after the codestream, as in a container file.
        path.write_bytes(b'\x00' * offset + data.tobytes() + b'\xa5' * 9000)
        fds.append(os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0)))
        return fds[-1]

    yield open_codestream
    for fd in fds:
        os.close(fd)


@pytest.fixture
def empty_fd(tmp_path):
    """A read from this file fails, so one that succeeds did not use it."""
    path = tmp_path / 'empty'
    path.write_bytes(b'')
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0))
    yield fd
    os.close(fd)


@pytest.mark.parametrize('o_direct', [False, True])
@pytest.mark.parametrize('offset', [0, 4096])
@pytest.mark.parametrize('tlm_marker', [True, False])
@pytest.mark.parametrize('size', [100, 600])
def test_same_pixels_as_without_header(
    open_codestream, empty_fd, size, tlm_marker, offset, o_direct,
):
    data = _encode(size, tlm_marker=tlm_marker)
    assert (data.size > PEEK_BYTES) == (size == 600)
    fd = open_codestream(data, offset)

    *info, header = peek_j2c_fd(fd, offset, data.size, o_direct, return_header=True)
    assert tuple(info) == (NUM_DECOMPOSITIONS, size, size)
    assert header.dtype == np.uint8
    assert np.array_equal(header, data[:PEEK_BYTES])

    header.flags.writeable = False
    before = header.copy()
    # Each level twice in a row, and from the deepest to full resolution.
    for level in [*LEVELS, *reversed(LEVELS)]:
        expected = imread_from_memory(data, level=level)
        without = _read(fd, offset, data, level, o_direct=o_direct)
        with_header = _read(fd, offset, data, level, o_direct=o_direct, header=header)
        assert np.array_equal(without, expected)
        assert np.array_equal(with_header, expected)
        assert np.array_equal(header, before)

        needed = _bytes_needed(data, level) if tlm_marker else data.size
        if needed <= header.size:
            from_memory = _read(empty_fd, offset, data, level, header=header)
            assert np.array_equal(from_memory, expected)


@pytest.mark.parametrize('level', LEVELS)
def test_level_ends_at_the_end_of_the_header(open_codestream, empty_fd, level):
    data = _encode(600)
    fd = open_codestream(data)
    expected = imread_from_memory(data, level=level)
    needed = _bytes_needed(data, level)

    exact = data[:needed].copy()
    assert np.array_equal(_read(empty_fd, 0, data, level, header=exact), expected)

    one_short = data[:needed - 1].copy()
    assert np.array_equal(_read(fd, 0, data, level, header=one_short), expected)
    with pytest.raises(ValueError, match='short read'):
        _read(empty_fd, 0, data, level, header=one_short)


def test_header_shorter_than_the_main_header(open_codestream):
    data = _encode(100)
    fd = open_codestream(data)
    main_header = data.tobytes().index(b'\xff\x90') + 2
    expected = imread_from_memory(data, level=2)
    for size in range(main_header + 2):
        # A separate allocation, so that a memory checker sees a read past it.
        header = data[:size].copy()
        assert np.array_equal(_read(fd, 0, data, 2, header=header), expected)


def test_header_longer_than_the_codestream(open_codestream, empty_fd):
    data = _encode(100, tlm_marker=False)
    header = np.concatenate([data, np.full(5000, 0xA5, np.uint8)])
    for level in LEVELS:
        assert np.array_equal(
            _read(empty_fd, 0, data, level, header=header),
            imread_from_memory(data, level=level),
        )


def test_threads_share_a_header(open_codestream, empty_fd):
    data = _encode(600)
    fd = open_codestream(data)
    header = peek_j2c_fd(fd, 0, data.size, return_header=True)[-1]
    levels = [level for level in LEVELS if _bytes_needed(data, level) <= header.size]
    assert len(levels) > 1
    expected = {level: imread_from_memory(data, level=level) for level in levels}

    def check(level):
        out = _read(empty_fd, 0, data, level, header=header)
        return np.array_equal(out, expected[level])

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(check, levels * 50))


def test_header_of_a_tiled_image(open_codestream):
    image = np.random.default_rng(0).integers(0, 256, (128, 128), np.uint8)
    codestream = Codestream()
    codestream.access_siz().set_tile_size(Size(64, 128))
    outfile = MemOutfile()
    outfile.open()
    imwrite(outfile, image, channel_order='HW', codestream=codestream,
            num_decompositions=NUM_DECOMPOSITIONS)
    data = np.frombuffer(bytes(outfile.get_data()), np.uint8)
    codestream.close()
    fd = open_codestream(data)

    result = peek_j2c_fd(
        fd, 0, data.size, image_offset=True, tile_layout=True, return_header=True)
    assert result[:-1] == (NUM_DECOMPOSITIONS, 128, 128, 0, 0, 128, 64, 0, 0, True)
    for level in LEVELS:
        assert np.array_equal(
            _read(fd, 0, data, level, header=result[-1]),
            imread_from_memory(data, level=level),
        )


def test_main_header_without_tile_part_lengths(open_codestream):
    # The main header ends with a comment, at each of these lengths. This test
    # needs AddressSanitizer to fail: it looks for reads past the end of
    # ``header``, which do not change the pixels.
    data = _encode(100, tlm_marker=False).tobytes()
    end = data.index(b'\xff\x90')
    for size in range(1, 12):
        text = (b'\xff\x55' * size)[-size:]
        comment = b'\xff\x64' + (4 + size).to_bytes(2, 'big') + b'\x00\x00' + text
        changed = np.frombuffer(data[:end] + comment + data[end:], np.uint8)
        fd = open_codestream(changed)
        header = changed[:end + len(comment) + 2].copy()
        for level in LEVELS:
            assert np.array_equal(
                _read(fd, 0, changed, level, header=header),
                imread_from_memory(changed, level=level),
            )


def _tlm(lengths, index=0):
    """A TLM marker segment with 1-byte tile indices and 4-byte lengths."""
    entries = b''.join(struct.pack('>BI', 0, length) for length in lengths)
    return b'\xff\x55' + struct.pack('>HBB', 4 + len(entries), index, 0x50) + entries


def _comment(text):
    return b'\xff\x64' + struct.pack('>HH', 4 + len(text), 0) + text


def _tile_parts(bodies):
    return [
        b'\xff\x90' + struct.pack('>HHIBB', 10, 0, 14 + len(body), i, len(bodies))
        + b'\xff\x93' + body for i, body in enumerate(bodies)
    ]


def _comment_like_a_tlm(bodies):
    return _comment(_tlm([30] * len(bodies))), bodies


def _comment_like_a_tlm_before_the_tlm(bodies):
    head, _ = _comment_like_a_tlm(bodies)
    return head + _tlm([14 + len(body) for body in bodies]), bodies


def _two_tlm(bodies):
    bodies = [b''] * len(bodies) + bodies
    lengths = [14 + len(body) for body in bodies]
    half = len(lengths) // 2
    return _tlm(lengths[:half]) + _tlm(lengths[half:], 1), bodies


def _tlm_with_part_of_an_entry(bodies):
    segment = bytearray(_tlm([30] * len(bodies)) + b'\0')
    segment[2:4] = (len(segment) - 2).to_bytes(2, 'big')
    return bytes(segment), bodies


def _not_divided_at_resolutions(bodies):
    bodies = [b'', *bodies[:-2], bodies[-2] + bodies[-1]]
    return _tlm([14 + len(body) for body in bodies]), bodies


@pytest.mark.parametrize('layout', [
    _not_divided_at_resolutions,
    _comment_like_a_tlm,
    _comment_like_a_tlm_before_the_tlm,
    _two_tlm,
    _tlm_with_part_of_an_entry,
])
@pytest.mark.parametrize('size', [100, 600])
def test_tile_part_lengths_that_do_not_give_the_level(open_codestream, layout, size):
    data = _encode(size, tlm_marker=False).tobytes()
    start = data.index(b'\xff\x90')
    bodies = []
    position = start
    while data[position:position + 2] == b'\xff\x90':
        end = position + int.from_bytes(data[position + 6:position + 10], 'big')
        bodies.append(data[position + 14:end])
        position = end
    assert len(bodies) == NUM_DECOMPOSITIONS + 1
    segments, bodies = layout(bodies)
    changed = np.frombuffer(
        data[:start] + segments + b''.join(_tile_parts(bodies)) + b'\xff\xd9', np.uint8)
    fd = open_codestream(changed)
    for level in LEVELS:
        expected = imread_from_memory(changed, level=level)
        assert np.array_equal(_read(fd, 0, changed, level), expected)
        for header in (changed, changed[:PEEK_BYTES]):
            assert np.array_equal(
                _read(fd, 0, changed, level, header=header), expected)


@pytest.mark.parametrize('level', LEVELS[1:])
def test_reads_no_more_than_the_level_needs(tmp_path, level):
    # The file ends with the level, so a longer read would come up short.
    data = _encode(600)
    path = tmp_path / 'cut.j2c'
    path.write_bytes(data[:_bytes_needed(data, level)].tobytes())
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0))
    try:
        assert np.array_equal(
            _read(fd, 0, data, level), imread_from_memory(data, level=level))
    finally:
        os.close(fd)


def test_tlm_after_a_long_comment(open_codestream, empty_fd):
    data = _encode(100).tobytes()
    tlm = data.index(b'\xff\x55')
    data = np.frombuffer(data[:tlm] + _comment(b'x' * 1000) + data[tlm:], np.uint8)
    for level in LEVELS:
        # Reading fewer bytes than the codestream shows that the TLM was used.
        header = data[:_bytes_needed(data, level)].copy()
        assert np.array_equal(
            _read(empty_fd, 0, data, level, header=header),
            imread_from_memory(data, level=level),
        )


@pytest.mark.parametrize('tileparts_at_resolutions', [False, True])
@pytest.mark.parametrize(('num_decompositions', 'tile_size'), [
    # num_decompositions + 1 tiles, which is also the number of tile-parts of
    # one tile divided at resolutions.
    (1, (128, 64)), (3, (64, 64)),
    (2, (64, 64)),
])
def test_reduced_levels_of_a_tiled_image(
    open_codestream, num_decompositions, tile_size, tileparts_at_resolutions,
):
    image = np.random.default_rng(0).integers(0, 256, (128, 128), np.uint8)
    codestream = Codestream()
    codestream.access_siz().set_tile_size(Size(tile_size[1], tile_size[0]))
    outfile = MemOutfile()
    outfile.open()
    imwrite(outfile, image, channel_order='HW', codestream=codestream,
            num_decompositions=num_decompositions, tlm_marker=True,
            tileparts_at_resolutions=tileparts_at_resolutions)
    data = np.frombuffer(bytes(outfile.get_data()), np.uint8)
    codestream.close()
    fd = open_codestream(data)
    header = peek_j2c_fd(fd, 0, data.size, return_header=True)[-1]
    for level in range(num_decompositions + 1):
        expected = imread_from_memory(data, level=level)
        assert np.array_equal(_read(fd, 0, data, level), expected)
        assert np.array_equal(_read(fd, 0, data, level, header=header), expected)


@pytest.mark.skipif(not hasattr(os, 'O_DIRECT'), reason='needs os.O_DIRECT')
@pytest.mark.parametrize('offset', [0, 4096])
@pytest.mark.parametrize('tlm_marker', [True, False])
@pytest.mark.parametrize('size', [100, 600])
def test_file_opened_with_o_direct(tmp_path, size, tlm_marker, offset):
    data = _encode(size, tlm_marker=tlm_marker)
    path = tmp_path / 'direct.j2c'
    # The codestream ends the file, at a length that is not aligned.
    path.write_bytes(b'\x00' * offset + data.tobytes())
    assert path.stat().st_size % 512
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError as error:
        if error.errno != errno.EINVAL:
            raise
        pytest.skip('the file system of tmp_path does not support O_DIRECT')
    try:
        header = peek_j2c_fd(fd, offset, data.size, True, return_header=True)[-1]
        assert np.array_equal(header, data[:PEEK_BYTES])
        for level in LEVELS:
            expected = imread_from_memory(data, level=level)
            for kwargs in ({}, {'header': header}):
                out = _read(fd, offset, data, level, o_direct=True, **kwargs)
                assert np.array_equal(out, expected)
    finally:
        os.close(fd)


def test_header_must_be_contiguous_bytes(open_codestream):
    data = _encode(100)
    fd = open_codestream(data)
    for header in [data[::2], data.astype(np.uint16), data.reshape(1, -1)]:
        with pytest.raises(TypeError):
            _read(fd, 0, data, 0, header=header)
