"""Dependency-free image helpers for BinaryReplay resource export.

The replayer returns render-target pixels either as:

* ``PbThumbnailReply`` — already decoded/tone-mapped to ``R8G8B8A8_UNORM``
  (``PbThumbnailDataFormat`` 0) or ``R32G32B32A32_SFLOAT`` (1) by the server.
  This is the correct viewable representation for *any* native format.
* ``PbImageSubresourceDataReply`` — the raw native-format bytes plus a
  ``PbRawFormat`` numeric id (``format.data``) and a ``region.extent``.

This module keeps a small, growing map of the native format ids observed live
(``PbRawFormat.data`` is a native id, NOT present in any ``.proto`` enum) and a
minimal PNG encoder built on the stdlib ``zlib`` — so the MCP server can emit a
viewable ``.png`` without pulling in Pillow/numpy.
"""

from __future__ import annotations

import struct
import zlib
from typing import Any

# ---------------------------------------------------------------------------
# Native pixel-format table (PbRawFormat.data ids observed against ngfx-rpc).
# ---------------------------------------------------------------------------
#
# ``PbRawFormat.data`` is a native format id, not defined in any embedded
# ``.proto`` (only ``PbThumbnailDataFormat`` {R8G8B8A8_UNORM=0,
# R32G32B32A32_SFLOAT=1} exists there). These ids were recovered by matching
# byte-length / (w*h) against the enumerated extent and, for id 149, by
# decoding the bytes and confirming pixel-parity with the server's own
# tone-mapped Thumbnail (AW2 present target). Extend as more are confirmed.
NATIVE_FORMATS: dict[int, dict[str, Any]] = {
    149: {"name": "R10G10B10A2_UNORM", "bpp": 4, "decode": "r10g10b10a2"},
    # 100 and 121 observed at 4 bpp on AW2 HDR downsample intermediates;
    # exact channel packing still to be confirmed (label left generic).
    100: {"name": "FMT_100", "bpp": 4, "decode": None},
    121: {"name": "FMT_121", "bpp": 4, "decode": None},
}


def format_info(format_id: int, byte_len: int = 0, width: int = 0, height: int = 0,
                depth: int = 1) -> dict[str, Any]:
    """Describe a native format id, deriving bytes-per-pixel from the payload
    size when the id is not in the table."""
    info = dict(NATIVE_FORMATS.get(format_id, {}))
    info.setdefault("name", f"NATIVE_{format_id}")
    px = width * height * max(depth, 1)
    derived_bpp = (byte_len / px) if px else None
    if "bpp" not in info and derived_bpp is not None and float(derived_bpp).is_integer():
        info["bpp"] = int(derived_bpp)
    info["format_id"] = format_id
    info["derived_bytes_per_pixel"] = derived_bpp
    return info


# ---------------------------------------------------------------------------
# Minimal PNG encoder (stdlib only).
# ---------------------------------------------------------------------------


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def encode_png(width: int, height: int, pixels: bytes, channels: int) -> bytes:
    """Encode raw 8-bit ``pixels`` (row-major, ``channels`` per pixel: 3=RGB,
    4=RGBA) as a PNG byte string. No external dependencies."""
    if channels not in (3, 4):
        raise ValueError(f"channels must be 3 or 4, got {channels}")
    stride = width * channels
    expected = stride * height
    if len(pixels) < expected:
        raise ValueError(f"pixel buffer too small: {len(pixels)} < {expected}")
    color_type = 2 if channels == 3 else 6
    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    raw = bytearray()
    mv = memoryview(pixels)
    for y in range(height):
        raw.append(0)  # filter type 0 (None)
        raw += mv[y * stride : (y + 1) * stride]
    idat = zlib.compress(bytes(raw), 6)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def rgba8_to_png(width: int, height: int, rgba: bytes, *, drop_alpha: bool = True) -> bytes:
    """Encode an ``R8G8B8A8`` buffer (as returned by ``PbThumbnailReply`` with
    ``DataFormat == 0``) to PNG. ``drop_alpha`` emits RGB (render-target alpha
    is usually not meaningful for a preview)."""
    if drop_alpha:
        rgb = bytearray((width * height) * 3)
        mv = memoryview(rgba)
        j = 0
        for i in range(0, width * height * 4, 4):
            rgb[j] = mv[i]
            rgb[j + 1] = mv[i + 1]
            rgb[j + 2] = mv[i + 2]
            j += 3
        return encode_png(width, height, bytes(rgb), 3)
    return encode_png(width, height, rgba, 4)


# ---------------------------------------------------------------------------
# Pure-python native decoders (used only on explicit request; slow for large
# images, but dependency-free). Returns packed RGB8 bytes or None if unknown.
# ---------------------------------------------------------------------------


def native_to_rgb8(data: bytes, width: int, height: int, format_id: int) -> bytes | None:
    """Best-effort decode of raw ``PbImageSubresourceDataReply.data`` to RGB8.

    Only formats with a known packing are handled (currently id 149 =
    R10G10B10A2). Returns ``None`` when the packing is unknown — callers should
    fall back to the server Thumbnail path for a viewable image.
    """
    info = NATIVE_FORMATS.get(format_id)
    decode = info["decode"] if info else None
    n = width * height
    if decode == "r10g10b10a2":
        if len(data) < n * 4:
            return None
        out = bytearray(n * 3)
        for i in range(n):
            v = struct.unpack_from("<I", data, i * 4)[0]
            r = v & 0x3FF
            g = (v >> 10) & 0x3FF
            b = (v >> 20) & 0x3FF
            out[i * 3] = (r * 255) // 1023
            out[i * 3 + 1] = (g * 255) // 1023
            out[i * 3 + 2] = (b * 255) // 1023
        return bytes(out)
    return None
