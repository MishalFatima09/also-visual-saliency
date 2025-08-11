
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from dataset import SaliencyDataset
from model import get_model
import os
from IPython.display import clear_output
import matplotlib.pyplot as plt
print("Starting training script...")

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define transforms (resize and normalize)
transform = T.Compose([
    T.Resize((128, 128)),  # Resize images to 256x256
    T.ToTensor(), # Convert PIL images to tensors  HWC [0–255] -> CHW [0–1]
])

# Paths to your images and saliency maps
image_dir = 'data/images/images/train'
mask_dir = 'data/maps/train'
val_img_dir = 'data/images/images/val'
val_mask_dir = 'data/maps/val'

# Dataset and DataLoader
dataset = SaliencyDataset(image_dir, mask_dir, transform=transform) #Create your dataset and wrap it in a DataLoader for batching:
val_dataset = SaliencyDataset(val_img_dir, val_mask_dir, transform=transform)
#batch_size=8 → 8 images per batch.
#shuffle=True → shuffle dataset each epoch for better learning
train_loader = DataLoader(dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
# Initialize the model
model = get_model()

# Loss function and optimizer
criterion = nn.BCEWithLogitsLoss() # Binary Cross-Entropy with logits for binary segmentation 
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4) # Output is raw scores (not passed through sigmoid).
#Adam is an advanced optimizer that combines the benefits of SGD with momentum and RMSProp.
#It adapts the learning rate for each parameter individually.
    
train_losses = []
val_losses = []
num_epochs = 30

for epoch in range(num_epochs):
    model.train()
    running_train_loss = 0

    for images, masks in train_loader:
        images, masks = images.to(device), masks.to(device)

        outputs = model(images)
        loss = criterion(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_train_loss += loss.item()

    avg_train_loss = running_train_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # ✅ Validation phase
    model.eval()
    running_val_loss = 0

    with torch.no_grad():
        for val_images, val_masks in val_loader:
            val_images, val_masks = val_images.to(device), val_masks.to(device)

            val_outputs = model(val_images)
            val_loss = criterion(val_outputs, val_masks)

            running_val_loss += val_loss.item()

    avg_val_loss = running_val_loss / len(val_loader)
    val_losses.append(avg_val_loss)

    print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    clear_output(wait=True)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.show()


# saving the trained model
os.makedirs('checkpoints', exist_ok=True)
torch.save(model.state_dict(), 'checkpoints/unet_saliency.pth')



#visualizing the results

model.eval()

# Load one batch (e.g., 1 image)
images, masks = next(iter(train_loader))
images = images.to(device)
with torch.no_grad():
    outputs = model(images)

# Take first image from batch
img = images[0].cpu().permute(1, 2, 0).numpy()
mask = masks[0].cpu().squeeze().numpy()
pred = torch.sigmoid(outputs[0]).cpu().squeeze().numpy()

# Plot
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.title("Input Image")
plt.imshow(img)
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Ground Truth Map")
plt.imshow(mask, cmap='gray')
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Predicted Map")
plt.imshow(pred, cmap='gray')
plt.axis("off")

plt.tight_layout()
plt.show()