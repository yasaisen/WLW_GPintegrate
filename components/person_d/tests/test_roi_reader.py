from __future__ import annotations

import unittest

from PIL import Image

from components.person_d.roi_reader import read_wsi_roi


class _Slide:
    dimensions = (10000, 10000)
    level_downsamples = [1.0, 2.0, 4.0]

    def __init__(self) -> None:
        self.request = None

    def get_best_level_for_downsample(self, desired):
        self.desired = desired
        return 1

    def read_region(self, location, level, size):
        self.request = (location, level, size)
        return Image.new("RGBA", size)


class ROIReaderTest(unittest.TestCase):
    def test_wsi_is_read_directly_at_target_mpp(self) -> None:
        slide = _Slide()
        roi = {
            "roi_id": "roi-1",
            "level0_info": {
                "xywh": [100, 200, 4000, 2400],
                "mpp": [0.25, 0.25],
            },
            "main_info": {"roi_wh": [1000, 600], "mpp": 1.0},
        }
        image = read_wsi_roi(slide, roi, 0.5)
        self.assertEqual(slide.desired, 2.0)
        self.assertEqual(slide.request, ((100, 200), 1, (2000, 1200)))
        self.assertEqual(image.size, (2000, 1200))


if __name__ == "__main__":
    unittest.main()
