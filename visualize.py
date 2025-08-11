
#visualizing the results
import matplotlib.pyplot as plt
model.eval()

# Load one batch (e.g., 1 image)
images, masks = next(iter(loader))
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
