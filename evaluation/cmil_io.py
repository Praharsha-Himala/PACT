"""Sparse readers for very large binary PNG masks (whole-slide ground truth).

Whole-slide masks at 40x do not fit in memory as arrays. These helpers read only the
requested rows/columns of a PNG, one scanline at a time.
"""
import struct
import zlib

import numpy as np
from PIL import Image

try:
    from numba import njit
except Exception:  # environments with a broken optional Numba extension
    def njit(*args, **kwargs):
        return lambda function: function


def png_header(path):
    with open(path, 'rb') as f:
        header = f.read(26)
    if header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
        raise ValueError(f'Invalid PNG: {path}')
    return struct.unpack('>IIBB', header[16:26])


# Numba-compiled PNG row unfiltering (plain Python fallback if Numba is missing).
@njit(cache=False)
def undo_png_filter(raw, prev, filt):
    for i in range(len(raw)):
        left = int(raw[i - 1]) if i else 0
        above = int(prev[i])
        upper_left = int(prev[i - 1]) if i else 0
        if filt == 1:
            value = left
        elif filt == 2:
            value = above
        elif filt == 3:
            value = (left + above) // 2
        elif filt == 4:
            p = left + above - upper_left
            a, b, c = abs(p - left), abs(p - above), abs(p - upper_left)
            value = left if a <= b and a <= c else (above if b <= c else upper_left)
        else:
            value = 0
        raw[i] = (int(raw[i]) + value) & 255


def read_png_samples(path, xs, ys):
    """Read sparse grayscale PNG pixels with O(one scanline) memory."""
    width, height, depth, color = png_header(path)
    if color != 0 or depth not in (1, 8):
        raise ValueError(f'Expected grayscale 1/8-bit PNG: {path}')
    if min(xs) < 0 or max(xs) >= width or min(ys) < 0 or max(ys) >= height:
        raise ValueError(f'Ground truth coordinates exceed {path}')
    rowbytes = (width * depth + 7) // 8
    result = np.empty((len(ys), len(xs)), dtype=np.uint8)
    wanted = {}
    for i, y in enumerate(ys):
        wanted.setdefault(int(y), []).append(i)
    unique_xs = np.asarray(xs, dtype=np.int64)
    prev = np.zeros(rowbytes, dtype=np.uint8)
    pending = bytearray()
    decoder = zlib.decompressobj()
    row_number = 0
    with open(path, 'rb') as f:
        f.read(8)
        while row_number <= max(ys):
            nbytes = f.read(4)
            if not nbytes:
                raise ValueError(f'Truncated PNG: {path}')
            length = struct.unpack('>I', nbytes)[0]
            kind = f.read(4)
            data = f.read(length)
            f.read(4)  # CRC
            if kind != b'IDAT':
                if kind == b'IEND':
                    raise ValueError(f'Insufficient PNG rows: {path}')
                continue
            pending.extend(decoder.decompress(data))
            while len(pending) >= rowbytes + 1 and row_number <= max(ys):
                filt = pending[0]
                raw = np.frombuffer(bytes(pending[1:rowbytes + 1]), dtype=np.uint8).copy()
                del pending[:rowbytes + 1]
                if filt > 4:
                    raise ValueError(f'Unsupported PNG filter {filt}: {path}')
                if filt:
                    undo_png_filter(raw, prev, filt)
                if row_number in wanted:
                    vals = raw[unique_xs] if depth == 8 else ((raw[unique_xs // 8] >> (7 - unique_xs % 8)) & 1) * 255
                    for dest in wanted[row_number]:
                        result[dest] = vals
                prev = raw
                row_number += 1
    return result


def sample_binary_png(path, xs, ys):
    """Sample 1-bit masks from packed Pillow bytes without expanding level 0."""
    width, height, depth, color = png_header(path)
    if not len(xs) or not len(ys) or np.min(xs) < 0 or np.max(xs) >= width or np.min(ys) < 0 or np.max(ys) >= height:
        raise ValueError(f"Sample coordinates exceed {path}")
    if depth != 1 or color != 0:
        return read_png_samples(path, xs, ys) > 127
    with Image.open(path) as image:
        if image.mode != "1" or image.size != (width, height):
            raise ValueError(f"Unexpected mask format: {path}")
        packed_bytes = image.tobytes()
    packed = np.frombuffer(packed_bytes, dtype=np.uint8).reshape(height, (width + 7) // 8)
    x_bytes = np.asarray(xs, dtype=np.int64) // 8
    shifts = (7 - np.asarray(xs, dtype=np.uint8) % 8)[None, :]
    ys = np.asarray(ys, dtype=np.int64)
    result = np.empty((len(ys), len(xs)), dtype=np.bool_)
    for start in range(0, len(ys), 256):
        end = min(start + 256, len(ys))
        block = packed[ys[start:end, None], x_bytes[None, :]]
        np.right_shift(block, shifts, out=block)
        np.bitwise_and(block, 1, out=block)
        result[start:end] = block
    return result
