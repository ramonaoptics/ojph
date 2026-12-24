import base64

import numpy as np
import pytest

from ojph._imread import imread_from_memory

# A 9 x 13 RGB image, np.random.default_rng(0).integers(0, 256, (9, 13, 3),
# np.uint8), written by OpenJPH's ojph_compress with the reversible colour
# transform: -reversible true -colour_trans true -num_decomps 2.
# ojph_expand and kdu_expand both decode it to the source pixels.
COLOUR_TRANSFORM_CODESTREAM = base64.b64decode(
    '/0//UQAvQAAAAAANAAAACQAAAAAAAAAAAAAADQAAAAkAAAAAAAAAAAADBwEBBwEBBwEB'
    '/1AACAACAAAAA/9SAAwAAgABAQIEBEAB/1wACiBQWFhYUFBQ/2QAFwABT3BlbkpQSCBW'
    'ZXIgMC4zMy4wLv+QAAoAAAAAAkcAAf+TwBXA+COc4lQgLyoJ9zIalgDAFogCY0sTYpaf'
    'pD2tAX3MEQGXAMAWiH/MkSIoOSeY27wAT7gxAZcAwArYAVkAKwBkDeR3AaMELcAIvZcA'
    'EzZbAi0O8AIIAZUA+o0L3Oz+AAABvpYAwAtGAFbACtBkRrTKug0C6PwGS/4QgL6YAIV2'
    'sDhrW/rtACAJlQB+JQgiQg+YACEAfZYAwAtGAFdACsBhLV2oJucfFgAIl/wAAXm5AK/K'
    'dThLG0Dh/gIQMZUAMulJLa3zACADebYAwBdNAF0UAW8A2H/DANU/vIRoKa1yyAGOKXTU'
    'SqnAYqwq6/wC37/pUdCEAABHPABVEKPhOeaPf+kFiuyWDUMpmHMSgLCY+QDZgytab0gg'
    'uZsAHhiMAMLK4LvrnQmMyoG92yaXJnD+ABoxxDARM5kAwBdVAF1MAXRgHS5+hOYzyrDE'
    'hh9knDJNpTyzloOa1r+wWE5YEbEMAT9bMZxcggIAEZwAFyJOtXAJoI2SX42cNfYRLdI6'
    '4WlUlhREgA4pDACs1YqQhAX3BAAhvQAxgwkC+YwJIg0guZ0y++p1ZnkpNDtYhPXt8wIh'
    'oY0IIGM5AMAXUwBdTAF0gEOsgCBviyBgOK3EgNkkUm7X6GEha6YG00QmUf4j8+6FpeIg'
    'jCADnr0ApmNDsENNHwaOdUUqrFG841ShgNyMVZPQX0GWUkUAOHdiIIG8AhATnAAbvoSC'
    'wCSFZeCEx+TDSEKRxjzAZzuf5nox8QhcuxGDBEAjOgD/2Q=='
)


@pytest.mark.parametrize('channel_order', ['HWC', 'CHW', None])
def test_imread_with_colour_transform(channel_order):
    expected = np.random.default_rng(0).integers(0, 256, (9, 13, 3), np.uint8)
    if channel_order == 'CHW':
        expected = expected.transpose(2, 0, 1)

    decoded = imread_from_memory(
        COLOUR_TRANSFORM_CODESTREAM, channel_order=channel_order)

    assert np.array_equal(decoded, expected)
