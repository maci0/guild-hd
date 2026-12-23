import struct

import numpy as np
import pytest
from animations import fits, frames, vertex_normals


def test_baf_ticks_coordinates_and_truncation() -> None:
    def token(tag: int, value: int) -> bytes:
        return struct.pack("<BI", tag, value)

    header = b"BGF\0\x30" + bytes(4) + token(1, 0xABCD0001) + token(0x23, 2) + b"\x24\0"
    vertex = token(0x19, 1) + b"\x21" + struct.pack("<3f", 1, 2, 3) + b"\x28"
    data = header + token(0x18, 2) + vertex + token(0x18, 8) + vertex + b"\x2f"
    keys, xyz = frames(data)
    assert keys == [2, 8]
    assert xyz.tolist() == [[[1, 2, -3]], [[1, 2, -3]]]
    for end in (10, -3, -1):
        with pytest.raises(ValueError):
            frames(data[:end])


def test_deformation_rejects_incompatible_edge_layout() -> None:
    base = np.array([[0, 0, 0], [10, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0], [1], [2]], dtype=np.int32)
    poses = np.stack([base, base + 1])
    assert fits(poses, base, faces)
    assert not fits(poses, base[[1, 0, 2]], faces)
    assert np.allclose(vertex_normals(poses, faces), [0, 0, 1])
