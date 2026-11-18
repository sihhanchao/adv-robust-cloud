"""Write a random 32x32 PNG (and a JPEG, to check that JPEG is rejected).

    python -m service.make_sample
"""
import numpy as np
from PIL import Image

rng = np.random.default_rng(0)
img = Image.fromarray(rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8), mode="RGB")
img.save("sample.png")
img.save("sample.jpg", quality=75)
print("wrote sample.png and sample.jpg")
