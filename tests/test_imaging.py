from __future__ import annotations

import unittest

from PIL import Image

from contracts.imaging import to_rgb_on_white


class ToRgbOnWhiteTest(unittest.TestCase):
    def test_transparent_pixels_become_white_not_black(self) -> None:
        image = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
        image.putpixel((1, 0), (10, 20, 30, 255))
        rgb = to_rgb_on_white(image)
        self.assertEqual("RGB", rgb.mode)
        self.assertEqual((255, 255, 255), rgb.getpixel((0, 0)))
        self.assertEqual((10, 20, 30), rgb.getpixel((1, 0)))

    def test_partial_alpha_is_composited(self) -> None:
        image = Image.new("RGBA", (1, 1), (0, 0, 0, 128))
        self.assertEqual((127, 127, 127), to_rgb_on_white(image).getpixel((0, 0)))

    def test_opaque_images_are_unchanged(self) -> None:
        opaque = Image.new("RGBA", (1, 1), (1, 2, 3, 255))
        self.assertEqual((1, 2, 3), to_rgb_on_white(opaque).getpixel((0, 0)))
        rgb = Image.new("RGB", (1, 1), (4, 5, 6))
        self.assertEqual((4, 5, 6), to_rgb_on_white(rgb).getpixel((0, 0)))


if __name__ == "__main__":
    unittest.main()
