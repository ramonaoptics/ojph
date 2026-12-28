import numpy as np
import pytest

import ojph
from ojph._imread import OJPHImageFile


@pytest.mark.parametrize('dtype', [np.uint8, np.int32])
@pytest.mark.parametrize('extra_rows', [1, 5])
@pytest.mark.parametrize('color', [False, True])
def test_more_rows_than_the_codestream_holds(color, extra_rows, dtype):
    shape = (20, 30, 3) if color else (20, 30)
    image = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    codestream = ojph.imwrite_to_memory(image)
    file = OJPHImageFile.from_memory(np.frombuffer(codestream, np.uint8))
    file._codestream.create()
    output = np.zeros((20 + extra_rows,) + shape[1:], dtype=dtype)
    with pytest.raises(ValueError, match='fewer rows than the output'):
        file._codestream.pull_all_components(
            output, 3 if color else 1, 'HWC', None, None)


@pytest.mark.parametrize('dtype', [np.uint8, np.int32])
def test_reading_a_codestream_twice(dtype):
    image = np.random.default_rng(0).integers(0, 256, (20, 30), dtype=np.uint8)
    codestream = ojph.imwrite_to_memory(image)
    file = OJPHImageFile.from_memory(np.frombuffer(codestream, np.uint8))
    file._codestream.create()
    output = np.zeros(image.shape, dtype=dtype)
    file._codestream.pull_all_components(output, 1, 'HWC', None, None)
    np.testing.assert_array_equal(output, image)
    with pytest.raises(ValueError, match='fewer rows than the output'):
        file._codestream.pull_all_components(output, 1, 'HWC', None, None)
