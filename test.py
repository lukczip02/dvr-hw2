import os
import csv
import torch
from PIL import Image
from torch.utils.data import Dataset


class UnlabelledTestDataset(Dataset):
    """
    Dataset for a folder containing only .jpg images.
    Returns the transformed image and the raw filename.
    """

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = sorted(
            [f for f in os.listdir(root_dir) if f.lower().endswith((".jpg", ".jpeg"))]
        )

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.root_dir, img_name)

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, img_name


def run_test_inference(
    model, device, test_loader, train_dataset, output_file="prediction.csv"
):
    """
    Run inference on the test dataset and save predictions to a CSV file.
    The CSV will have two columns: 'image_name' and 'pred_label'.

    Args:
        model: The trained PyTorch model for inference.
        device: The device to run inference on (e.g., 'cuda' or 'cpu').
        test_loader: DataLoader for the test dataset.
        train_dataset: The training dataset (used to get class-to-index mapping).
        output_file: The name of the output CSV file to save predictions.
    """

    model.eval()

    # because of how labels were created in the training dataset, create a mapping from index to the actual folder name
    # e.g., index 2 -> "10" (string)
    idx_to_class = {v: k for k, v in train_dataset.class_to_idx.items()}

    results = []
    with torch.no_grad():
        for images, filenames in test_loader:
            images = images.to(device)
            outputs = model(images)
            predictions = torch.argmax(outputs, 1).cpu().numpy()

            for fname, p_idx in zip(filenames, predictions):
                actual_class_name = idx_to_class[p_idx]
                # convert "10" (str) back to 10 (int) for the csv
                results.append([fname, int(actual_class_name)])

    with open(output_file, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_name", "pred_label"])
        writer.writerows(results)


def run_ensemble_test_inference(
    model_list,
    device,
    test_loader,
    train_dataset,
    output_file="ensemble_prediction.csv",
):
    """
    Run ensemble inference on the test dataset using multiple models and save predictions to a CSV file.
    The CSV will have two columns: 'image_name' and 'pred_label'.

    Args:
        model_list: A list of trained PyTorch models for ensemble inference.
        device: The device to run inference on (e.g., 'cuda' or 'cpu').
        test_loader: DataLoader for the test dataset.
        train_dataset: The training dataset (used to get class-to-index mapping).
        output_file: The name of the output CSV file to save predictions.
    """

    for model in model_list:
        model.eval()

    idx_to_class = {v: k for k, v in train_dataset.class_to_idx.items()}

    results = []

    with torch.no_grad():
        for images, filenames in test_loader:
            images = images.to(device)

            ensemble_probs = None

            for model in model_list:
                logits = model(images)
                probs = torch.softmax(logits, dim=1)

                if ensemble_probs is None:
                    ensemble_probs = probs
                else:
                    ensemble_probs += probs

            # average probabilities
            ensemble_probs /= len(model_list)

            predictions = torch.argmax(ensemble_probs, dim=1).cpu().numpy()

            for fname, p_idx in zip(filenames, predictions):
                actual_class_name = idx_to_class[p_idx]
                results.append([fname, int(actual_class_name)])

    with open(output_file, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_name", "pred_label"])
        writer.writerows(results)
