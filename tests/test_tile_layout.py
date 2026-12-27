import os
import struct

import numpy as np
import pytest

from ojph._imwrite import imwrite_to_memory
from ojph.ojph_bindings import peek_j2c_fd


def _codestream(extent, image_offset, tile_size, tile_offset, subsampling):
    """A codestream whose SIZ marker segment holds these (y, x) pairs."""
    data = bytearray(imwrite_to_memory(
        np.zeros((16, 16), np.uint8), channel_order='HW', num_decompositions=2,
    ))
    # Xsiz, Ysiz, XOsiz, YOsiz, XTsiz, YTsiz, XTOsiz, YTOsiz
    # (ISO/IEC 15444-1, A.5.1), after SOC, SIZ, Lsiz and Rsiz.
    fields = [extent, image_offset, tile_size, tile_offset]
    struct.pack_into('>8I', data, 8, *(v for y, x in fields for v in (x, y)))
    # XRsiz and YRsiz of component 0.
    data[43:45] = subsampling, subsampling
    return data


@pytest.mark.parametrize('o_direct', [False, True])
@pytest.mark.parametrize(
    ('extent', 'image_offset', 'tile_size', 'tile_offset', 'subsampling', 'is_tiled'),
    [
        # One tile: the size of the image, and larger than it.
        ((90, 130), (0, 0), (90, 130), (0, 0), 1, False),
        ((90, 130), (0, 0), (256, 512), (0, 0), 1, False),
        # Several tiles in both directions, or in one.
        ((90, 130), (0, 0), (32, 64), (0, 0), 1, True),
        ((90, 130), (0, 0), (90, 129), (0, 0), 1, True),
        ((90, 130), (0, 0), (89, 130), (0, 0), 1, True),
        # A tile offset moves the end of the first tile.
        ((90, 130), (10, 20), (80, 110), (10, 20), 1, False),
        ((90, 130), (10, 20), (80, 110), (9, 20), 1, True),
        ((90, 130), (10, 20), (80, 110), (10, 19), 1, True),
        # An image offset alone does not: tiles start at the grid's origin.
        ((90, 130), (10, 20), (90, 130), (0, 0), 1, False),
        ((90, 130), (10, 20), (80, 110), (0, 0), 1, True),
        # The component is 45 x 65, so it would fit in one 60 x 70 tile, but
        # tiles are laid out on the reference grid.
        ((90, 130), (0, 0), (60, 70), (0, 0), 2, True),
        ((90, 130), (0, 0), (90, 130), (0, 0), 2, False),
        # The largest tile the marker segment can hold.
        ((90, 130), (10, 20), (2**32 - 1, 2**32 - 1), (0, 0), 1, False),
        # Subsampled components of the largest images: rounding their size and
        # their first sample up goes past 32 bits.
        ((2**32 - 1, 2**32 - 1), (0, 0), (2**32 - 1, 2**32 - 1), (0, 0), 2, False),
        ((2**32 - 1, 2**32 - 1), (0, 0), (2**31, 2**32 - 1), (0, 0), 255, True),
        ((2**32 - 1, 2**32 - 1), (2**32 - 9, 2**32 - 5), (2**32 - 1, 2**32 - 1),
         (0, 0), 3, False),
    ],
)
def test_peek_reports_the_tile_layout(
    tmp_path, extent, image_offset, tile_size, tile_offset, subsampling,
    is_tiled, o_direct,
):
    data = _codestream(extent, image_offset, tile_size, tile_offset, subsampling)
    y0, x0 = (-(-v // subsampling) for v in image_offset)
    height = -(-extent[0] // subsampling) - y0
    width = -(-extent[1] // subsampling) - x0
    path = tmp_path / 'tiles.j2c'
    path.write_bytes(data)

    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0))
    try:
        def peek(**kwargs):
            return peek_j2c_fd(fd, 0, len(data), o_direct, **kwargs)

        size = (2, height, width)
        layout = (*tile_size, *tile_offset, is_tiled)
        assert peek() == size
        assert peek(image_offset=True) == (*size, y0, x0)
        assert peek(tile_layout=True) == (*size, *layout)
        assert peek(image_offset=True, tile_layout=True) == (*size, y0, x0, *layout)
        assert isinstance(peek(tile_layout=True)[-1], bool)
    finally:
        os.close(fd)
