import os
from PIL import Image
import numpy as np

image_folder = "images/images/train"
map_folder = "maps/train"

image_files = sorted([f for f in os.listdir(image_folder) if os.path.isfile(os.path.join(image_folder, f))])
map_files = sorted([f for f in os.listdir(map_folder) if os.path.isfile(os.path.join(map_folder, f))])


# Check matching filenames
for i, (img, msk) in enumerate(zip(image_files, map_files)):
    print(f"{img} ↔ {msk}")
    if i == 5: break  # print only first 5

# Check map intensity range
sample_map = Image.open(os.path.join(map_folder, map_files[0])).convert('L')
arr = np.array(sample_map)
print(f"Min: {arr.min()}, Max: {arr.max()}")
