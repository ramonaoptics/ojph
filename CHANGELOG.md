# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.13.1] - 2026-12-27

- Updated the vendored OpenJPH fork to `ojph-1.2.4`. Its decoder did not follow
  ISO/IEC 15444-1, 15444-2 and 15444-15 for some rare codestreams and returned
  wrong samples without an error: irreversible bands of more than 30 bit-planes,
  codeblocks that need more than 30 bits and have more than one coding pass,
  colour-transformed components with very different numbers of bit-planes, QCD
  and QCC marker segments in tile-part headers, and some ATK wavelet kernels.
  These cases now decode correctly, or raise an error if the samples do not fit
  in 64 bits. Irreversible files in which an older encoder stored quantization
  exponents above 31 modulo 32 now raise an error, because they cannot be
  decoded correctly; many of them were read with wrong samples before. For some
  codestreams the decoder also wrote past the end of an internal buffer; this is
  fixed too. We recommend the update.
- Reading a codestream into an array with more rows than it has, with the
  low-level `Codestream.pull_all_components`, raises `ValueError`. Before, it
  did not return.

## [0.13.0] - 2026-12-27

- `peek_j2c_fd` takes `tile_layout=True` to also return `tile_height,
  tile_width, tile_y0, tile_x0, is_tiled`: the tile size and tile offset of
  the SIZ marker segment (ISO/IEC 15444-1, A.5.1), on the reference grid, and
  whether the image has more than one tile. The default return value is
  unchanged.
- `peek_j2c_fd` takes `return_header=True` to also return the bytes it read,
  and `read_j2c_fd_into` takes them as `header` in place of its first read.
  When they hold all that the level needs, the file is not read again. The
  array is not modified, so it can serve several levels and threads.
  `header` must come from the same codestream. This is not checked: the header
  of another file can give that file's pixels without an error.
- `read_j2c_fd_into` returned wrong pixels at reduced levels for a tiled
  codestream with a TLM marker segment, one tile-part for each tile and one
  tile more than it has decompositions. It now reads all tiled codestreams
  whole.
- `read_j2c_fd_into` could return wrong pixels, or raise an error, when a
  comment in the main header held the bytes of a TLM marker. It now walks the
  marker segments, and also finds a TLM marker segment behind a long comment.
- `read_j2c_fd_into` returned wrong pixels when the tile-part lengths were
  spread over several TLM marker segments. It now reads such a codestream
  whole.
- `read_j2c_fd_into` now reads the codestream whole at level 0 also when it
  has a TLM marker segment, so an `nbytes` that goes past the end of the file
  raises "short read" there, as it did without one.
- `read_j2c_fd_into` returned wrong pixels at reduced levels for a codestream
  with one tile and `num_decompositions + 1` tile-parts that are not divided at
  resolutions. It now finds this out and reads the codestream whole, except
  when a resolution has several precincts: then the division at resolutions is
  still assumed.
- `peek_j2c_fd` returned a wrong size or image offset for a subsampled
  component when the image reaches close to 2^32 on the reference grid.
- `read_j2c_fd_into` leaked its buffer when decoding failed on a read of more
  than 64 MiB.

## [0.12.0] - 2026-12-24

- Three fixes in the encoder, with the vendored OpenJPH fork 1.2.3. Decoding
  is unchanged.
  - A `qstep` too fine for the file format, such as `2**-16` with 15
    decompositions, wrote a file with wrong pixels or one that could not be
    read, and a `qstep` of 0 never returned. The encoder now uses the finest
    step that fits.
  - The packet headers of some images did not follow ISO/IEC 15444-1,
    B.10.2. Their pixels were read correctly. The headers now follow the
    standard, and some files are a few bytes smaller.
  - The magnitude bound in the CAP marker segment (ISO/IEC 15444-15, A.3.7)
    could be too small when `qstep` was very fine.
- `peek_j2c_fd` takes `image_offset=True` to also return `y0, x0`, the
  coordinates of the first sample of component 0. ISO/IEC 15444-1 defines the
  size and the sample positions of each resolution level from these
  coordinates, so the height and width alone do not determine them for a file
  with an image offset. The default return value is unchanged.

## [0.11.5] - 2026-12-24

- Each GitHub release now has the sdist attached as soon as the tag is
  pushed, before the wheels are built and uploaded to PyPI.
- A source archive of a tag (GitHub's "Source code" download) reports the
  tag as its version instead of `unknown`.

## [0.11.4] - 2026-12-24

- Reading a file written with the colour transform (`ojph_compress
  -colour_trans true`, and what Kakadu writes for an RGB image by default)
  returned wrong pixels: the decoder hands such a file back one line of each component in
  turn, and the reader stored the lines as if each component came whole.
  Files written by `imwrite` since 0.3.0 never use the colour transform and
  were read correctly.
- `OJPHImageFile.shape` and `get_level_shape` of a file with an image offset
  (`ojph_compress -image_offset`, Kakadu's `Sorigin`) gave the size of the
  canvas, offset included, instead of the size of the image. A read into a
  buffer of that shape failed. Files written by `imwrite` have no offset.
- Reading a file whose components differ in size (subsampled components,
  `ojph_compress -downsamp`) never returned when only the heights differed,
  and failed with "Line size mismatch" after decoding otherwise. `read_image`
  now raises a `ValueError` that names the two shapes before it decodes.
  Files written by `imwrite` have components of one size.

## [0.11.3] - 2026-11-29

- Wheels for Python 3.15, including free-threaded 3.15.

## [0.11.2] - 2026-11-29

- Decoding is 1.4-1.8x faster and encoding 1.1x faster, with the vendored
  OpenJPH fork 1.2.2. Decoded images are identical and encoded files
  byte-identical to before. On CPUs with AVX-512 the decoder uses it.
- `read_j2c_fd_into` keeps its read buffer for the thread's next read
  instead of allocating one per call, which avoided up to about 3,000 page
  faults per 3072x3072 image.

## [0.11.1] - 2026-11-22

- Lossless encoding with no decomposition (`num_decompositions=0`) kept
  every sample except the most negative of the declared range: a signed
  image's minimum decoded as 0, an unsigned image's 0 as half its range.
  The vendored OpenJPH fork 1.2.1 fixes the encoder; files already written
  that way keep the lost value.

## [0.11.0] - 2026-11-22

- `imwrite` and `imwrite_to_memory` take `bit_depth=` and `is_signed=`, to
  store an integer image at fewer bits than its dtype, or with the other
  signedness. Values that the declared bit depth cannot hold raise a
  `ValueError`. The image's dtype is then recorded in a comment (COM)
  marker segment, `ojph dtype=<name>`, and `imread` returns that dtype.
  A small signed bit depth also avoids the level shift that turns a zero
  background into a constant, so sparse content compresses smaller.
- Codestreams of any bit depth up to 32 can be read: without that
  comment, the dtype is the smallest of 8, 16 or 32 bits that holds it.
- `Codestream.write_headers` takes its `comments` as a sequence of `str`,
  written as Latin COM marker segments; it could not take any from Python
  before.
- `read_image(out=...)` and `imread_from_memory(out=...)` accept an `out`
  of any 8, 16 or 32-bit integer dtype, and saturate the samples to its
  range.
- Single-component decodes write each row straight into the output
  through the vendored fork's `codestream::pull_into`, instead of
  narrowing a 32-bit row: up to twice as fast on sparse content.
  Signed predict-only codestreams of low bit depth also decode in 16-bit
  lines now.
- `OJPH_SYSTEM_LIBOJPH=1` builds the extension against an installed shared
  libojph 1.2.0 or newer, found with pkg-config (`ojph.pc`), instead of the
  vendored copy; packagers that ship libojph separately use it. The wheels
  still bundle a static copy.
- The vendored OpenJPH fork is at its `ojph-1.2.0` tag.
- The CI's macOS jobs run on `macos-15`.

## [0.10.2] - 2026-08-09

- Update the vendored ojph fork to 1.1.1, whose SIMD kernels are now a
  Highway "fat binary": one kernel source compiled for SSE4.1, AVX2, and
  three AVX-512 tiers, selected at run time per CPU. Machines with
  AVX-512 (e.g. Sapphire Rapids Xeons, Zen 4+) gain roughly 8–10% encode
  and 7% decode end-to-end over the previous AVX2-only dispatch, with up
  to 2× on individual wavelet kernels; pre-AVX2 machines (2008–2012 era)
  regain vectorized kernels via the SSE4.1 tier. Every dispatch choice is
  measurement-derived (validated on Arrow Lake, Sapphire Rapids, Zen 3,
  and Zen 2, with byte-identical codestreams on every target).
- The irreversible 9/7 (`wavelet='irv97'`) path is substantially faster:
  a float→integer conversion kernel had been left scalar during the SIMD
  rework, costing up to 75% on decode; it is now vectorized and the whole
  irv97 path measures at or better than it ever has (4096² mask decode
  22.5 → 12.8 ms).
- rev53 was audited end-to-end against upstream OpenJPH and measures
  faster on every operation (encode up to 35%); two small dispatch
  overheads found in the audit are fixed.
- Building from source now needs the Google Highway *library* (the
  kernels dispatch through it at run time), not just headers:
  `tools/build_openjph.py` uses the environment's libhwy when installed,
  and otherwise downloads Highway 1.4.0 and builds a static copy that is
  linked into the extension — wheels remain fully self-contained with no
  new runtime dependency.

## [0.10.1] - 2026-08-08

- Port the extension from pybind11 to
  [nanobind](https://github.com/wjakob/nanobind). Binding-layer call
  overhead drops ~2.5× (≈240 → ≈100 ns per call), which is invisible in
  end-to-end encode/decode times (the codec dominates by 3–4 orders of
  magnitude) but keeps the wrapper on the actively developed binding
  framework. Behavior is unchanged: all tests pass, including the
  free-threaded (3.13t/3.14t) suite — nanobind declares the module
  GIL-free when built against a free-threaded CPython. Building from
  source now requires `nanobind >= 2.2` instead of `pybind11`.

## [0.10.0] - 2026-08-08

- Add `wavelet=` to `imwrite` / `imwrite_to_memory`, accepting `'irv97'`,
  `'rev53'` (the Part 1 kernels, previously selected through `reversible=`),
  and the new `'rev13'`: a reversible predict-only kernel (the 5/3 kernel
  with a null update step) signaled with a JPEG 2000 Part 2 ATK marker
  segment. With `'rev13'`, the low-pass subband of every decomposition holds
  the even-indexed samples of the previous resolution untouched, so
  `imread(..., level=r)` returns exactly `image[::2**r, ::2**r]` — no
  interpolation, no overshoot, and no values absent from the original image —
  while full-resolution decoding remains lossless. This is designed for
  label/mask images where in-between values are illegal. Encoding requires an
  OpenJPH build with `param_cod::set_wavelet_kern` (see
  https://github.com/aous72/OpenJPH/issues/261); the produced codestreams
  decode with stock OpenJPH >= 0.30 (including existing `ojph` wheels).
- Add `wavelet='rev12'`: a reversible predict-only kernel whose high-pass
  subbands hold exact previous-sample differences (`H = X(2n+1) - X(2n)`).
  Every resolution level is still an exact subsample and full resolution is
  still lossless, and on mask-like images the one-sided prediction halves
  the nonzero detail coefficients, measuring ~35% smaller codestreams than
  `'rev13'` (and smaller than optimized PNG). The kernel is signaled as a
  JPEG 2000 Part 2 *arbitrary* (ARB) filter with constant boundary
  extension, which stock OpenJPH does not implement — decoding `'rev12'`
  codestreams requires an OpenJPH build with ARB kernel support, unlike
  `'rev13'` which stock decoders already read.
- Add `OJPHImageFile.is_predict_only`: True when the codestream's wavelet
  kernel has no effective update steps, i.e. every resolution level is an
  exact subsample of the full-resolution image. The decision inspects the
  lifting steps signaled in the ATK marker segment rather than the kernel
  index (which is file-local in Part 2 and carries no meaning across
  files), so it is reliable for codestreams produced by other encoders.
- The extension no longer links a system or conda OpenJPH. It now vendors
  the [ojph fork of OpenJPH](https://github.com/hmaarrfk/OpenJPH/tree/ojph)
  as a git submodule (`subprojects/ojph`) and links it statically, so the
  new wavelet kernels and encoder optimizations ship in every wheel with
  no runtime dependency. Building from source requires `cmake` and the
  submodule (`git clone --recursive`, or run `tools/build_openjph.py`);
  linking a shared `libojph` remains available as a development fallback.
- Large encode/decode speedups beyond the wavelet work: dtype-specialized
  ingest/output loops, a 16-bit internal line pipeline for low-bit-depth
  predict-only encodes, zero-row codeblock elision, and fused single-pass
  transforms. On 4096×4096 uint8 masks, encode is ~2.7× and decode ~1.9×
  faster than ojph 0.9.1, and reduced-resolution reads
  (`imread(level=2)`) drop to ~0.5 ms.
- The vendored OpenJPH fork's SIMD kernels are now implemented with
  [Google Highway](https://github.com/google/highway) (plus three
  hand-tuned AVX2 routines that measured faster), replacing the previous
  per-instruction-set implementations. On a 4096×4096 uint8 mask this
  roughly halves encode time and cuts decode time ~20% versus the
  upstream SIMD. Highway is a hard *build* dependency on Linux, Windows,
  and macOS: `tools/build_openjph.py` uses installed headers (conda-forge
  `libhwy`) when present and otherwise downloads a pinned Highway release
  — it is header-only for this use, so wheels and installed extensions
  gain no runtime dependency.

## [0.9.1] - 2026-08-04

- Reshape a caller-supplied `out` buffer with `np.reshape(..., copy=False)`
  instead of assigning to `image.shape`, which numpy has deprecated. `copy=False`
  keeps the guarantee we relied on: numpy raises rather than quietly handing back
  a reshaped *copy* that we would decode into instead of the caller's buffer.
  This requires `numpy >= 2.1`, which is now the minimum version.

## [0.9.0] - 2026-07-25

- Support free-threaded (PEP 703) CPython. The extension now declares
  `py::mod_gil_not_used()`, so importing it on a free-threaded interpreter
  (3.13t/3.14t) leaves the GIL disabled. Previously the interpreter re-enabled
  the GIL at import time with a `RuntimeWarning`, which silently undid the
  benefit of running a free-threaded build. Building the extension requires
  `pybind11 >= 2.13` for that API; older pybind11 still compiles, but the
  resulting module re-enables the GIL as before.
- Add `tests/test_free_threading.py`: asserts the GIL stays disabled after
  import, and exercises the encode/decode paths from a barrier-synchronised
  thread pool (shared read-only codestreams, `read_j2c_into`,
  `read_j2c_fd_into`, file reads, and concurrent encoding). These tests run on
  GIL-enabled builds too, where the hot paths are already concurrent thanks to
  `py::gil_scoped_release`.
- Test the free-threaded wheels in CI. `cp314t` was already being *built* by
  cibuildwheel but its test run was skipped; numpy now ships `cp314t` wheels for
  every target we test on, so the skip is gone. `.github/workflows/tests.yml`
  also gained a `free-threaded` job covering Linux and macOS.
- Select the interpreter ABI explicitly in CI, by `python_abi` build string
  (`*_cp314` vs `*_cp314t`, the two builds conda-forge's python 3.14 migration
  produces). conda-forge publishes both and a bare `python=3.14` resolves to
  either depending on the rest of the solve, so the regular matrix jobs could
  silently run on a free-threaded interpreter instead of the one named in the
  matrix.
- Advertise free-threading support with the
  `Programming Language :: Python :: Free Threading :: 3 - Stable` classifier.
- Declare `long_description_content_type='text/markdown'`. The README has always
  been Markdown, but without this PyPI parses it as reStructuredText and rejects
  the upload once it contains anything that is not also valid RST -- such as a
  fenced code block. `twine check --strict` now runs on every pull request, so
  this fails there instead of after a release tag has been pushed.

## [0.7.0] - 2026-07-03

- Add `read_j2c_into(data, out, level, min_val=None, max_val=None)`: a single,
  GIL-free entry point that performs the whole reduced-resolution decode
  (open / read headers / restrict resolution / create / pull) into a
  caller-provided 2D buffer under one `py::gil_scoped_release`. This lets callers
  decode many small images concurrently from a Python thread pool without
  serialising on the GIL (a ~2.3x threaded speedup for viewport-sized reads).
- Add `read_j2c_fd_into(fd, offset, nbytes, out, level, min_val, max_val,
  o_direct)` and `peek_j2c_fd(fd, offset, nbytes, o_direct)`: perform the entire
  reduced-resolution read straight from a file descriptor -- an aligned
  (O_DIRECT-compatible) file read, a TLM-trimmed partial read, and the decode --
  all under one `py::gil_scoped_release`, so a thread pool can run many tile
  reads truly concurrently. A portable aligned allocator keeps the read buffers
  sector-aligned; Windows is supported.
- Build against the latest OpenJPH. OpenJPH PR
  [#312](https://github.com/aous72/OpenJPH/pull/312) ("Removes direct access to
  COC segment marker") added COC-segment overloads to `ojph::param_cod`, which
  made the unqualified member-function pointers used by the bindings ambiguous
  and broke compilation. The affected `param_cod` `.def(...)` bindings are now
  disambiguated with explicit `static_cast` to the COD (no `comp_idx`) overloads.
  This change is backward-compatible and still compiles against older OpenJPH
  where those methods are not overloaded.
- Require OpenJPH >= 0.30.1.
- Ship binary wheels. CI (`.github/workflows/wheels.yml`) uses
  [cibuildwheel](https://cibuildwheel.pypa.io/) to build a static OpenJPH
  (`tools/build_openjph.py`) and statically link it into self-contained wheels
  for CPython 3.12/3.13/3.14 (plus 3.14 free-threading) across Linux
  (x86_64/aarch64), macOS (x86_64/arm64) and Windows (x86_64/ARM64). Building
  against a system/conda OpenJPH shared library (e.g. the conda-forge feedstock)
  is still supported and is the default when no prebuilt static OpenJPH is
  present.

## [0.6.2] - 2026-02-20

- Fix encoding errors associated with datatypes where the order is explicitely defined.

## [0.6.1] - 2026-01-23

- Fix memory leak in `imwrite_to_memory()`. The codestream and memory outfile are now
  properly closed after encoding.



## [0.6.0] - 2026-01-22

- Provide a new method `get_level_shape` to help get the shape after decoding for
  the image at a given resolution level.

## [0.5.1] - 2025-12-29

- Fix writing 3D arrays with a single channel dimension (shape `(H, W, 1)`) as monochrome
  images. The last dimension is now automatically collapsed when `num_components == 1`,
  restoring compatibility with version 0.4.6 behavior.

## [0.5.0] - 2025-12-29

- Optimize image reading and writing for multi-threaded workloads by releasing the
  GIL for entire operations instead of per-line. All tight loops (component and line
  iterations) are now executed in C++ with the GIL released, significantly improving
  performance in multi-threaded scenarios. Single-threaded performance is also improved
  due to reduced Python overhead and better cache locality.
- Remove temporary buffer allocations during image reading by writing directly to
  the output array with clipping and dtype conversion handled in C++.

## [0.4.6] - 2025-12-29

- Fix reading from memory files when the offset parameter is provided.
- Fix the fact that `tlm_marker`, `tileparts_at_resolutions`,
  `tileparts_at_components` arguments were not exposed to
  `imwrite_to_memory`.

## [0.4.5] - 2025-12-28

- Add `tlm_marker` in JPEG2000 codestream by default. A new option `tlm_marker` is
  added to `imwrite` to control this behavior.
- Add options for `tileparts_at_resolutions` and `tileparts_at_components`. By default
  `tileparts_at_resolutions` is set to True for writing files.

## [0.4.4] - 2025-12-15

- Fix bug in writing HWC images with 1 channel component.

## [0.4.3] - 2025-12-15

- Fix bug with integer overflow visible when non-reversible compression is used.

## [0.4.2] - 2025-12-15

- Provide the out parameter `imread_from_memory`.

## [0.4.1] - 2025-12-15

- Provide controls over the progression order.

## [0.4.0] - 2025-12-15

- Provide parameters for irriversible compression.
- Provide an `out` parameter to help output images to pre-allocated arrays

## [0.3.1] - 2025-12-14

- Unify channel order handling.
- Expose level parameters for imread.
- Allow users to specify the number of levels for writing an image.

## [0.3.0] - 2025-12-14

- Update channel order argument so that it works better with jpeg2000.

## [0.2.0] - 2025-12-08

- Use `__buffer__` introduced in Python 3.12 for imporved memory management.

## [0.1.1] - 2025-12-07

- Use new get_used_size api from openjph to tell the used size of `memout_file`.

## [0.1.0] - 2025-08-24

### Added
- Memory-based compression and decompression functionality
  - `imwrite_to_memory()` function for compressing images to memory
  - `imread_from_memory()` function for decompressing images from memory
  - `CompressedData` class for handling compressed data in memory
- Support for multi-component images (RGB, RGBA) with proper color transform handling
- Enhanced channel order support (HWC, CHW) with automatic format detection
- Comprehensive test coverage for memory operations and multi-component images

### Changed
- Bumped minimum Python version requirement from 3.9 to 3.10
- Improved GitHub Actions workflow with proper Git configuration for version generation
- Enhanced error messages for unsupported bit depths and invalid channel orders
- Optimized multi-component image processing with planar mode for better efficiency

### Fixed
- Fixed version generation in GitHub Actions by ensuring full Git history is fetched
- Fixed Git configuration in CI environment to prevent "unknown+geb2aff9" version issues
- Improved handling of different image formats and data types

## [0.0.2] - 2024-10-20

### Added
- Windows compatibility testing and fixes
- Enhanced error handling for imread failures
- Additional test coverage for edge cases

### Changed
- Improved GitHub Actions workflow configuration for Windows testing
- Enhanced imread resilience for various input formats
- Updated Python compatibility declarations for conda-forge

### Fixed
- Fixed Windows-specific build and test failures
- Improved error handling in imread function
- Enhanced workflow stability across different platforms

## [0.0.1] - 2024-10-15

### Added
- Initial implementation of imread and imwrite functions
- Basic JPEG2000 compression and decompression support
- Comprehensive test suite for lossless compression
- GitHub Actions CI/CD workflows for automated testing
- Package configuration and setup for PyPI distribution

### Changed
- Established project structure with proper Python packaging
- Configured build system with pybind11 for C++ bindings
- Set up development environment with proper dependencies

### Fixed
- Initial workflow configuration and testing setup
- Package installation and import issues
