import numpy as np
from warnings import warn

from .ojph_bindings import J2CInfile, MemInfile, Codestream


DTYPE_COMMENT = "ojph dtype="
# The main header of the codestreams imwrite writes is a few hundred bytes.
_HEADER_READ_BYTES = 4096


def _dtype_from_comments(header):
    """The dtype a COM marker segment of the main header names, or None.

    ``header`` holds the codestream from its SOC marker, at least as far as
    the first SOT marker or the end of the data.
    """
    header = bytes(header)
    if header[:2] != b"\xff\x4f":
        return None
    position = 2
    while position + 4 <= len(header):
        marker = header[position:position + 2]
        if marker[0] != 0xFF or marker == b"\xff\x90":
            return None
        length = int.from_bytes(header[position + 2:position + 4], "big")
        if marker == b"\xff\x64" and length >= 4:
            text = header[position + 6:position + 2 + length]
            prefix = DTYPE_COMMENT.encode()
            if text.startswith(prefix):
                try:
                    dtype = np.dtype(text[len(prefix):].decode("ascii"))
                except (TypeError, UnicodeDecodeError):
                    return None
                if dtype.kind in "iu" and dtype.itemsize in (1, 2, 4):
                    return dtype
        position += 2 + length
    return None


def _dtype_for(bit_depth, is_signed):
    for bits in (8, 16, 32):
        if bit_depth <= bits:
            return np.dtype(f"{'i' if is_signed else 'u'}{bits // 8}")
    raise ValueError(f"Unsupported bit depth: {bit_depth}, signed: {is_signed}")

def imread(
    uri,
    *,
    index=None,
    plugin=None,
    extension=None,
    format_hint=None,
    channel_order=None,
    offset=None,
    level=0,
    skipped_res_for_data=None,
    skipped_res_for_recon=None,
    **kwargs,
):
    if index is not None:
        warn(f"index {index} is ignored", stacklevel=2)
    if plugin is not None:
        warn(f"plugin {plugin} is ignored", stacklevel=2)
    if extension is not None:
        warn(f"extension {extension} is ignored", stacklevel=2)
    if format_hint is not None:
        warn(f"format_hint {format_hint} is ignored", stacklevel=2)

    return OJPHImageFile(uri, channel_order=channel_order, offset=None).read_image(
        level=level,
        skipped_res_for_data=skipped_res_for_data,
        skipped_res_for_recon=skipped_res_for_recon,
    )


def imread_from_memory(
    data,
    *,
    channel_order=None,
    level=0,
    skipped_res_for_data=None,
    skipped_res_for_recon=None,
    out=None,
):
    """Read a JPEG2000 image from memory data.

    Parameters
    ----------
    data : numpy.ndarray or bytes-like
        The compressed JPEG2000 data as a numpy array or bytes-like object.
    channel_order : str, optional
        Channel order specification ('HWC' or 'CHW').
    level : int, optional
        Resolution level to read (default: 0 for full resolution).
    skipped_res_for_data : int, optional
        Number of fine resolutions to skip during decoding.
    skipped_res_for_recon : int, optional
        Number of fine resolutions to skip during reconstruction.

    Returns
    -------
    numpy.ndarray
        The decoded image.
    """
    if isinstance(data, (bytes, bytearray)):
        data = np.frombuffer(data, dtype=np.uint8)
    elif not isinstance(data, np.ndarray):
        data = np.asarray(data, dtype=np.uint8)

    if data.ndim != 1:
        raise ValueError("Data must be a 1-dimensional array or bytes-like object")

    return OJPHImageFile.from_memory(data, channel_order=channel_order).read_image(
        level=level,
        skipped_res_for_data=skipped_res_for_data,
        skipped_res_for_recon=skipped_res_for_recon,
        out=out,
    )


class OJPHImageFile:
    def __init__(self, filename, *, mode='r', channel_order=None, offset=None):
        if mode != 'r':
            raise ValueError(f"We only support mode = 'r' for now. Got {mode}.")
        self._codestream = None
        self._ojph_file = None
        self._filename = filename
        self._is_mem_file = False
        if isinstance(filename, MemInfile):
            self._ojph_file = filename
            self._is_mem_file = True
        else:
            ojph_file = J2CInfile()
            ojph_file.open(str(filename))
            if offset is not None:
                ojph_file.seek(offset, 0)
            self._ojph_file = ojph_file

        self._codestream = Codestream()
        self._codestream.read_headers(self._ojph_file)

        siz = self._codestream.access_siz()
        extents = siz.get_image_extent()
        image_offset = siz.get_image_offset()
        num_components = siz.get_num_components()

        self._is_planar = self._codestream.is_planar()
        self._num_components = num_components
        self._channel_order = channel_order

        cod = self._codestream.access_cod()
        self._num_decompositions = cod.get_num_decompositions()
        self._progression_order = cod.get_progression_order_as_string()
        self._is_predict_only = cod.is_predict_only()

        if self._channel_order is None:
            if cod.is_using_color_transform():
                self._channel_order = 'HWC'
            else:
                self._channel_order = 'HWC' if self._is_planar else 'CHW'

        self._image_offset = image_offset.y, image_offset.x
        self._shape = extents.y - image_offset.y, extents.x - image_offset.x
        if self._num_components > 1:
            if self._channel_order == "HWC":
                self._shape = self._shape + (self._num_components,)
            else:
                self._shape = (self._num_components,) + self._shape

        self._dtype = _dtype_for(siz.get_bit_depth(0), siz.is_signed(0))
        if not self._is_mem_file:
            with open(filename, "rb") as f:
                f.seek(0 if offset is None else offset)
                header = f.read(_HEADER_READ_BYTES)
            self._dtype = _dtype_from_comments(header) or self._dtype

    @classmethod
    def from_memory(cls, data, *, channel_order=None, offset=None):
        """
        Create an OJPHImageFile instance from memory data.

        Parameters
        ----------
        data : numpy.ndarray
            The compressed JPEG2000 data as a numpy array.

        Returns
        -------
        OJPHImageFile
            An instance configured to read from the memory data.
        """
        instance = cls.__new__(cls)
        instance._channel_order = channel_order
        instance._codestream = None
        instance._ojph_file = None
        instance._filename = None

        ojph_file = MemInfile()
        ojph_file.open(data)
        if offset is not None:
            ojph_file.seek(offset, 0)
        instance._ojph_file = ojph_file
        instance._codestream = Codestream()
        instance._codestream.read_headers(ojph_file)

        siz = instance._codestream.access_siz()
        extents = siz.get_image_extent()
        image_offset = siz.get_image_offset()
        num_components = siz.get_num_components()

        instance._is_planar = instance._codestream.is_planar()
        instance._num_components = num_components
        instance._channel_order = channel_order

        cod = instance._codestream.access_cod()
        instance._num_decompositions = cod.get_num_decompositions()
        instance._progression_order = cod.get_progression_order_as_string()
        instance._is_predict_only = cod.is_predict_only()

        if instance._channel_order is None:
            if cod.is_using_color_transform():
                instance._channel_order = 'HWC'
            else:
                instance._channel_order = 'HWC' if instance._is_planar else 'CHW'

        instance._image_offset = image_offset.y, image_offset.x
        instance._shape = extents.y - image_offset.y, extents.x - image_offset.x
        if instance._num_components > 1:
            if instance._channel_order == "HWC":
                instance._shape = instance._shape + (instance._num_components,)
            else:
                instance._shape = (instance._num_components,) + instance._shape

        instance._dtype = _dtype_for(siz.get_bit_depth(0), siz.is_signed(0))
        start = 0 if offset is None else offset
        instance._dtype = (
            _dtype_from_comments(data[start:start + _HEADER_READ_BYTES])
            or instance._dtype
        )

        return instance

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    @property
    def levels(self):
        return self._num_decompositions

    @property
    def progression_order(self):
        return self._progression_order

    @property
    def is_predict_only(self):
        """True when the wavelet kernel has no effective update steps.

        For such (reversible) codestreams, every resolution level is an
        exact subsample of the full-resolution image: reading with
        ``level=r`` returns ``image[::2**r, ::2**r]`` -- no interpolation
        and no values that are absent from the original image.

        The decision inspects the lifting steps signaled in the codestream's
        ATK marker segment, not the kernel index, so it is also reliable for
        files produced by other Part 2 encoders.
        """
        return self._is_predict_only

    def get_level_shape(self, level):
        """Get the image shape at a specific decomposition level.

        JPEG2000 wavelet decomposition uses ceiling division for level shapes,
        so odd dimensions round up. For example, a 97x97 image has level 3
        shape of 13x13, not 12x12.

        Parameters
        ----------
        level : int
            The decomposition level (0 = full resolution).

        Returns
        -------
        tuple
            The (height, width) or (height, width, channels) shape at that level,
            matching the format of the `shape` property.
        """
        if level < 0:
            raise ValueError(f"level must be >= 0, got {level}")
        if level > self._num_decompositions:
            raise ValueError(
                f"level ({level}) cannot be greater than the number of "
                f"decompositions ({self._num_decompositions})"
            )

        if level == 0:
            return self._shape

        # JPEG2000 DWT uses ceiling division of the canvas coordinates:
        # dim_at_level = ceil((offset + dim) / 2^level) - ceil(offset / 2^level)
        # which is ceil(dim / 2^level) for an image without an offset.
        # In Python: ceil(a/b) = -(-a // b)
        divisor = 1 << level  # 2^level
        offset_y, offset_x = self._image_offset

        # Get base height/width from shape (accounting for channel position)
        if self._num_components == 1:
            height, width = self._shape
        elif self._channel_order == 'CHW':
            _, height, width = self._shape
        else:
            height, width, _ = self._shape

        level_height = -(-(offset_y + height) // divisor) - -(-offset_y // divisor)
        level_width = -(-(offset_x + width) // divisor) - -(-offset_x // divisor)

        if self._num_components == 1:
            return (level_height, level_width)
        elif self._channel_order == 'CHW':
            return (self._num_components, level_height, level_width)
        else:
            return (level_height, level_width, self._num_components)

    def _open_file(self):
        self._ojph_file = J2CInfile()
        self._ojph_file.open(self._filename)
        self._codestream = Codestream()
        self._codestream.read_headers(self._ojph_file)

    def read_image(
        self,
        *,
        level=0,
        skipped_res_for_data=None,
        skipped_res_for_recon=None,
        out=None,
    ):
        if self._codestream is None:
            self._open_file()

        if skipped_res_for_data is None:
            skipped_res_for_data = level
        if skipped_res_for_recon is None:
            skipped_res_for_recon = level

        if skipped_res_for_recon > self._num_decompositions:
            raise ValueError(
                f"skipped_res_for_recon ({skipped_res_for_recon}) "
                f"cannot be greater than the number of decompositions ({self._num_decompositions})"
            )
        if skipped_res_for_data > self._num_decompositions:
            raise ValueError(
                f"skipped_res_for_data ({skipped_res_for_data}) "
                f"cannot be greater than the number of decompositions ({self._num_decompositions})"
            )

        self._codestream.restrict_input_resolution(
            skipped_res_for_data,
            skipped_res_for_recon,
        )
        siz = self._codestream.access_siz()

        height = siz.get_recon_height(0)
        width = siz.get_recon_width(0)
        for component in range(1, self._num_components):
            component_shape = (
                siz.get_recon_height(component),
                siz.get_recon_width(component),
            )
            if component_shape != (height, width):
                # The components are returned as one array, and asking the
                # codestream for a line a component does not have never
                # returns.
                raise ValueError(
                    f"Component {component} has shape {component_shape} and "
                    f"component 0 has shape {(height, width)}. Components of "
                    "different sizes (subsampled components) are not supported."
                )
        self._codestream.create()

        if self._num_components == 1:
            shape = (height, width)
        elif self._channel_order == 'CHW':
            shape = (self._num_components, height, width)
        else:
            shape = (height, width, self._num_components)

        if out is None:
            # every sample is written by pull_all_components below, so the
            # zero-fill of np.zeros would be pure overhead
            image = np.empty(shape, dtype=self._dtype)
        else:
            if out.dtype.kind not in 'iu' or out.dtype.itemsize not in (1, 2, 4):
                raise ValueError(
                    f"dtype mismatch. out must hold 8, 16 or 32-bit integers, not {out.dtype}"
                )
            # Potentially collapse any additional dimensions.
            # copy=False (numpy >= 2.1) makes numpy raise instead of silently
            # returning a copy: we must decode into the caller's buffer.
            image = np.reshape(out, shape, copy=False)


        if image.dtype.itemsize == 4:
            min_val = None
            max_val = None
        else:
            iinfo = np.iinfo(image.dtype)
            min_val = iinfo.min
            max_val = iinfo.max

        self._codestream.pull_all_components(image, self._num_components, self._channel_order, min_val, max_val)

        self._close_codestream_and_file()
        return image

    def _close_codestream_and_file(self):
        if self._codestream is not None:
            self._codestream.close()
            # The codestream will close the infile automatically
        elif self._ojph_file is not None:
            self._ojph_file.close()
        self._codestream = None
        self._ojph_file = None

    def __del__(self):
        self._close_codestream_and_file()
