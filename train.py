import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm


def train_model(model, train_loader, val_loader, optimizer, device, epochs=10):
    """
    Train the DETR model and evaluate mAP on the validation set.

    Args:
        model: The DETR model to train.
        train_loader: DataLoader for the training set.
        val_loader: DataLoader for the validation set.
        optimizer: The optimizer for training.
        device: The device to run training on.
        epochs: The number of epochs to train for.
    Returns:
        history: A dictionary containing training/validation loss and mAP history.
    """

    history = {"train_loss": [], "val_loss": [], "mAP": []}

    metric = MeanAveragePrecision(box_format="cxcywh", iou_type="bbox")  # coco format

    for epoch in range(epochs):
        # train
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}")

        for images, masks, targets in pbar:
            images, masks = images.to(device), masks.to(device)
            hf_targets = [
                {"class_labels": t["labels"].to(device), "boxes": t["boxes"].to(device)}
                for t in targets
            ]

            optimizer.zero_grad()
            outputs = model(pixel_values=images, pixel_mask=masks, labels=hf_targets)

            loss = outputs.loss
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix({"loss": loss.item()})

        # validation
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for images, masks, targets in val_loader:
                images, masks = images.to(device), masks.to(device)
                hf_targets = [
                    {
                        "class_labels": t["labels"].to(device),
                        "boxes": t["boxes"].to(device),
                    }
                    for t in targets
                ]

                outputs = model(
                    pixel_values=images, pixel_mask=masks, labels=hf_targets
                )
                val_loss += outputs.loss.item()

                probs = outputs.logits.softmax(-1)
                scores, labels = probs[..., :-1].max(-1)  # ignore background

                preds = [
                    {
                        "boxes": outputs.pred_boxes[i].cpu(),
                        "scores": scores[i].cpu(),
                        "labels": labels[i].cpu(),
                    }
                    for i in range(len(images))
                ]

                target_formatted = [
                    {"boxes": t["boxes"].cpu(), "labels": t["labels"].cpu()}
                    for t in targets
                ]

                metric.update(preds, target_formatted)

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        map_results = metric.compute()
        current_map = map_results["map"].item()

        metric.reset()  # reset metric for next epoch

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["mAP"].append(current_map)

        print(
            f"Epoch {epoch + 1} Done | Val Loss: {avg_val_loss:.4f} | mAP: {current_map:.4f}"
        )

    return history
