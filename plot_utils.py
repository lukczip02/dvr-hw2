import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as patches


def visualize_batch(images, masks, targets, num_images=4):
    """
    Visualize a batch of images with their corresponding masks and bounding boxes.

    Args:
        images: Tensor [Batch, 3, H, W]
        masks:  Tensor [Batch, H, W] (True is padding)
        targets: List of dicts with 'boxes' [cx, cy, w, h] normalized
        num_images: Number of images to visualize from the batch (default is 4).
    """

    # inverse transform for normalization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    fig, axs = plt.subplots(1, num_images, figsize=(20, 5))
    if num_images == 1:
        axs = [axs]

    for i in range(num_images):
        img = images[i].permute(1, 2, 0).cpu().numpy()
        img = std * img + mean
        img = np.clip(img, 0, 1)

        # handle huggingface mask (1=valid, 0=pad)
        mask = masks[i].cpu().numpy()
        valid_mask = mask == 1
        padding_mask = mask == 0

        # calculate actual dimensions using the valid_mask
        coords = np.argwhere(valid_mask)
        if coords.size > 0:
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)
            actual_h = y_max - y_min + 1
            actual_w = x_max - x_min + 1
        else:
            actual_h, actual_w = img.shape[:2]

        axs[i].imshow(img)

        # overlay red on the padding areas
        colored_mask = np.zeros((*mask.shape, 4))
        colored_mask[padding_mask] = [1, 0, 0, 0.3]
        axs[i].imshow(colored_mask)

        # draw boxes
        boxes = targets[i]["boxes"]
        for box in boxes:
            cx, cy, w, h = box.cpu().numpy()

            # scale back to actual image dimensions
            abs_w = w * actual_w
            abs_h = h * actual_h
            abs_x = (cx * actual_w) - (abs_w / 2)
            abs_y = (cy * actual_h) - (abs_h / 2)

            rect = patches.Rectangle(
                (abs_x, abs_y),
                abs_w,
                abs_h,
                linewidth=2,
                edgecolor="lime",
                facecolor="none",
            )
            axs[i].add_patch(rect)

        axs[i].set_title(f"ID: {targets[i]['image_id'].item()}")
        axs[i].axis("off")

    plt.tight_layout()
    plt.show()


def plot_loss_map(history):
    """
    Plot loss curves and mAP over epochs.

    Args:
        history: A dictionary containing 'train_loss', 'val_loss', and 'mAP' lists.
    """

    plt.figure(figsize=(12, 4), dpi=100, facecolor="white")

    # loss plot
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss", linewidth=2, color="#08306b")
    plt.plot(
        history["val_loss"],
        label="Validation Loss",
        linewidth=2,
        color="#4292c6",
        linestyle="--",
    )
    plt.title("Loss over Epochs", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch", fontsize=10)
    plt.ylabel("Loss", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(fontsize=10, framealpha=1)

    # mAP plot
    plt.subplot(1, 2, 2)
    plt.plot(
        history["mAP"], label="Mean Average Precision", linewidth=2, color="#08306b"
    )
    plt.title("Accuracy over Epochs", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch", fontsize=10)
    plt.ylabel("Accuracy", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(fontsize=10, framealpha=1)

    plt.tight_layout()
    plt.show()
