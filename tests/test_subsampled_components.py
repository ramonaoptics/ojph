import base64

import numpy as np
import pytest

from ojph._imread import OJPHImageFile

# A 10 x 13 image of three components, the second with half the rows, written
# by OpenJPH's ojph_compress from a raw planar file:
# -dims {13,10} -num_comps 3 -signed false -bit_depth 8
# -downsamp {1,1},{1,2},{1,1} -reversible true -num_decomps 2.
# ojph_expand decodes it to the source samples.
SUBSAMPLED_CODESTREAM = base64.b64decode(
    '/0//UQAvQAAAAAANAAAACgAAAAAAAAAAAAAADQAAAAoAAAAAAAAAAAADBwEBBwECBwEB'
    '/1AACAACAAAAAv9SAAwAAgABAAIEBEAB/1wACiBIUFBQSEhI/2QAFwABT3BlbkpQSCBW'
    'ZXIgMC4zMy4wLv+QAAoAAAAAAiUAAf+TwC0QeZFhH3qq6+74wwH7nBAqlwDAK0A7BKml'
    'C3w1AAAAEzYAwCvAXacz0yPe1Oj0FbPk0zYAwBaEAVsAVgDZVhpWVXo39wCIv/BAfpgA'
    'X3QNw1qKHw8CECKVAITHJdev/gAAA3i2AMAVcAVEAVAwS4EekfwAwL+VAMtGRwCA0XUA'
    'K1/rIYPRdQDAFowBVwBWABgDlGVSZiBh+whLzCEBezgARKTM5Fr2AZKqtQDQTgj6A8EA'
    'AIC/lgDALqYBdjALqNE2WMTgDOrMo3eBCYYmShLZdEUmcFPNoIJRBMkAfZ917OTjGggA'
    '1r0AJPXzrdtm37xAlljZkgcrDcZwYBB6rrlCwqO0TEjrtkEAIln0t/9/lljDAfgAAFGx'
    'AemBIOgtdm5F9Q2dvlF/ESgFeAxh51xA1euAZ88j/11xJScQugginADALcgFrQC0wBly'
    'DJWDbcLm5MYNRBL2FGZ5/QC22YxcEAC2ugA41f2RwSJDE1cOJBz9AIIN9wQABzkABi6F'
    '2gBYwp0vtGDmAMYEICC3AMAumgF2EAupyZaH3OgMdsEbPtTtIcNLk/m2L5L8oFynxO44'
    'BbbMWRIgtBAhuwA/OkVyQ+NW1upw7m36KaFkpUbInRcKA2MgjkZjIn9hxwCBdrOr/yFI'
    'AAb7gAARkAGklfE3Fqwr3Do3GhXy2AmGgblFscAtTvTHg6+m/gC2P5sy0MAIIAO8AP/Z'
)


@pytest.mark.parametrize('level', [0, 1])
def test_subsampled_components_raise(level):
    codestream = np.frombuffer(SUBSAMPLED_CODESTREAM, np.uint8)
    file = OJPHImageFile.from_memory(codestream)
    with pytest.raises(ValueError, match='Components of different sizes'):
        file.read_image(level=level)
