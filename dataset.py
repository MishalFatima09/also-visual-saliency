from torch.utils.data import Dataset
from PIL import Image
import os
import torchvision.transforms as T

class SaliencyDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None): #constructor to initialize dataset
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform

        self.images = sorted(os.listdir(image_dir))[:100]
        self.masks = sorted(os.listdir(mask_dir))[:100]

    def __len__(self):
        return len(self.images) #length (number of images) of the dataset

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        print("\n image!")
        print("mask: ")

        try:
            image = Image.open(img_path).convert("RGB")
        except (Image.UnidentifiedImageError, FileNotFoundError) as e:
            print(f" Failed to open image: {img_path}\n{e}")
            return self.__getitem__((idx + 1) % len(self.images))

        try:
            mask = Image.open(mask_path).convert("L")
        except (Image.UnidentifiedImageError, FileNotFoundError) as e:
            print(f"Failed to open mask: {mask_path}\n{e}")
            return self.__getitem__((idx + 1) % len(self.masks))

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        return image, mask
