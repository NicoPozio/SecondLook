"""Test di face/vector.py: foto rovinate e vettore di una foto (con reti finte)."""

import numpy as np

from secondlook.face.vector import PARTS, VECTOR_SIZE, degrade, photo_vector


def test_degrade_keeps_size_and_removes_detail():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (250, 250, 3), dtype=np.uint8)   # rumore: tutto dettaglio fine
    out = degrade(img, 8)
    assert out.shape == img.shape and out.dtype == img.dtype
    assert out.std() < img.std() / 3                            # il dettaglio fine sparisce
    assert degrade(img, 1) is img                               # fattore 1: nessuna degradazione


def test_parts_cover_the_vector():
    ends = [b for _, b in PARTS.values()]
    assert [a for a, _ in PARTS.values()] == [0] + ends[:-1] and ends[-1] == VECTOR_SIZE


def test_no_face_gives_nan():
    class NoFace:
        def quality_inputs(self, img, select):
            raise ValueError("No face detected")

    v = photo_vector(np.zeros((50, 50, 3), np.uint8), NoFace(), None)
    assert v.shape == (VECTOR_SIZE,) and np.isnan(v).all()
