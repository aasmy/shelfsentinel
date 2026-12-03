import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shelfsentinel.frames import focus_frame


def test_focus_frame_enlarges_zone_and_preserves_input_dimensions():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[50:60, 70:80] = 255

    focused = focus_frame(frame, [[65, 45], [85, 45], [85, 65], [65, 65]])

    assert focused.shape == frame.shape
    assert focused.max() == 255


def test_focus_frame_ignores_invalid_regions():
    frame = np.zeros((20, 30, 3), dtype=np.uint8)

    assert focus_frame(frame, None) is frame
    assert focus_frame(frame, [[5, 5], [5, 5], [5, 5]]) is frame
