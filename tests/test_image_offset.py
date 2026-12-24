import base64
import os

import numpy as np
import pytest

from ojph._imread import OJPHImageFile
from ojph.ojph_bindings import peek_j2c_fd

# A 9 x 13 RGB image, np.random.default_rng(0).integers(0, 256, (9, 13, 3),
# np.uint8), written by OpenJPH's ojph_compress at an image offset:
# -reversible true -colour_trans false -num_decomps 2 -image_offset {5,3}.
# Its canvas is 12 x 18. ojph_expand and kdu_expand both decode it to the
# source pixels.
IMAGE_OFFSET_CODESTREAM = base64.b64decode(
    '/0//UQAvQAAAAAASAAAADAAAAAUAAAADAAAAFwAAAA8AAAAAAAAAAAADBwEBBwEBBwEB'
    '/1AACAACAAAAAv9SAAwAAgABAAIEBEAB/1wACiBIUFBQSEhI/2QAFwABT3BlbkpQSCBW'
    'ZXIgMC4zMy4wLv+QAAoAAAAAAksAAf+TwCqA1EFsXf0BkXs1AMAqQDjXvfUAUXs1AMAq'
    'QMkmNgwBkXq1AMAVUAVkAVjZwXXwRCCDeLUAEgItdFH9AAABezYAtaSj/y+4AACAfpYA'
    'wBVQBVQBVDug9bbzA5N4tQDf6MfukQETfzUAOxBNHs0AQL6VAMAVUAVcAVYJXChU7QCD'
    'frUAHY5A5tIAAAF4tgBi01xcPPUBgPm1AMAungF1MAu0CONhhpYBrMHarG8D2q+10fjL'
    'CqQTVWgqiWb+AHCCcAAN+wQAILwASiW7hqeYfVoE+3qDoji18iN7BGEhYXOQge/0/QCL'
    '+2ddrkRgAAAxnQATkgxu45E5pE0i2JAIzn6hGFlVF8pPv2mbOGRpBGI+CS7xAAiWfS3+'
    '4Gjs4QgH1gCA0zIBwC6iAXUwC7JFBCkU56QQTMx4q2LSDtYUl65B0l619KA8niHxAST4'
    'NACAvgIQMZwAvpqSAqLnQ+HgGTE1VQNr47BLx1SiJzk+TE9YJPwBep9/iKRDAgATnAAU'
    'ILuApfUbGLMMrEzhMm3hdJ1ox3kZjqtcAAzAH5CMEwj7BEv3P53Ko6CADflAECGQAcAu'
    'ngF1UAuzhR0LyNKhQFhkOnq4vehRiI/aJpxQAdZQjV/CAOFuJCADeAQAQbwAlnd9at7N'
    'Tyotm4cdbSRXHwd6dx3eUnO08cS7NTbqBe2dl0JEYAIQIpwAZmSVSA3Kie76ETJ4MXtV'
    'aaAPIPWf+wYUdYBeX6ZqqovL8gAAXaj+d3M9nCAA+oIQApEB/9k='
)


@pytest.mark.parametrize('channel_order', ['HWC', 'CHW'])
def test_shape_of_an_image_with_an_offset(channel_order):
    expected = np.random.default_rng(0).integers(0, 256, (9, 13, 3), np.uint8)
    level_shapes = [(9, 13, 3), (4, 6, 3), (2, 3, 3)]
    if channel_order == 'CHW':
        expected = expected.transpose(2, 0, 1)
        level_shapes = [(3, 9, 13), (3, 4, 6), (3, 2, 3)]
    codestream = np.frombuffer(IMAGE_OFFSET_CODESTREAM, np.uint8)

    file = OJPHImageFile.from_memory(codestream, channel_order=channel_order)
    assert file.shape == level_shapes[0]
    out = np.empty(file.shape, np.uint8)
    file.read_image(out=out)
    assert np.array_equal(out, expected)

    for level, level_shape in enumerate(level_shapes):
        file = OJPHImageFile.from_memory(codestream, channel_order=channel_order)
        assert file.get_level_shape(level) == level_shape
        assert file.read_image(level=level).shape == level_shape


@pytest.mark.parametrize(('subsampling', 'expected'), [
    (1, (2, 9, 13, 3, 5)),
    (2, (2, 4, 6, 2, 3)),
])
def test_peek_reports_the_image_offset(tmp_path, subsampling, expected):
    codestream = bytearray(IMAGE_OFFSET_CODESTREAM)
    # XRsiz and YRsiz of component 0 in the SIZ marker segment.
    codestream[43:45] = subsampling, subsampling
    path = tmp_path / 'offset.j2c'
    path.write_bytes(codestream)

    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0))
    try:
        assert peek_j2c_fd(fd, 0, len(codestream)) == expected[:3]
        assert peek_j2c_fd(fd, 0, len(codestream), image_offset=True) == expected
    finally:
        os.close(fd)
