import torch
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision.datasets import CocoDetection


class DetrDigitDataset(CocoDetection):
    def __init__(
        self, img_folder, ann_file, transforms=None
    ):  # no automatic transformations
        super(DetrDigitDataset, self).__init__(img_folder, ann_file, transforms=None)
        self.prepare_transforms = transforms

    def __getitem__(self, idx):
        img, target = super(DetrDigitDataset, self).__getitem__(idx)
        image_id = self.ids[idx]

        img_np = np.array(img.convert("RGB"))  # convert PIL to numpy for Albumentations

        bboxes = [ann["bbox"] for ann in target]  # [x, y, w, h] in pixels
        labels = [ann["category_id"] - 1 for ann in target]

        if self.prepare_transforms is not None:
            augmented = self.prepare_transforms(
                image=img_np, bboxes=bboxes, class_labels=labels
            )
            img_tensor = augmented["image"]
            bboxes = augmented["bboxes"]
            labels = augmented["class_labels"]
        else:
            img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0

        # DETR needs normalized [cx, cy, w, h] format for boxes
        _, height, width = img_tensor.shape
        target_boxes = []
        for bbox in bboxes:
            xmin, ymin, w, h = bbox
            cx = (xmin + w / 2) / width
            cy = (ymin + h / 2) / height
            nw = w / width
            nh = h / height
            target_boxes.append([cx, cy, nw, nh])

        if len(target_boxes) > 0:
            target_boxes = torch.as_tensor(target_boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        else:
            target_boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        target_dict = {
            "boxes": target_boxes,
            "labels": labels,
            "image_id": torch.tensor([image_id]),
            "area": torch.as_tensor(
                [ann["area"] for ann in target], dtype=torch.float32
            ),
            "iscrowd": torch.as_tensor(
                [ann["iscrowd"] for ann in target], dtype=torch.int64
            ),
        }

        return img_tensor, target_dict


def collate_fn(batch):
    """
    Custom collate function to handle variable-sized images and targets for DETR.
    It pads images to the maximum height and width in the batch and creates corresponding masks.

    Args:
        batch: List of tuples (image_tensor, target_dict) from the dataset.
    """

    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]

    max_h = max(img.shape[1] for img in images)
    max_w = max(img.shape[2] for img in images)

    padded_imgs = []
    masks = []

    for img in images:
        c, h, w = img.shape

        # pad image with zeros
        padded_img = torch.zeros((c, max_h, max_w), dtype=img.dtype)
        padded_img[:, :h, :w] = img
        padded_imgs.append(padded_img)

        # huggingface mask: 1 = valid data, 0 = padding (opposite of typical pytorch)
        mask = torch.zeros((max_h, max_w), dtype=torch.long)
        mask[:h, :w] = 1
        masks.append(mask)

    return torch.stack(padded_imgs), torch.stack(masks), targets


def get_transforms(is_train=True, max_size=256):
    """
    Get Albumentations transformations for training or validation.

    Args:
        is_train: If True, includes data augmentation transforms. If False, only includes resizing and normalization.
        max_size: The maximum size for the longest side of the image after resizing.
    Returns:
        An Albumentations Compose object with the specified transformations.
    """

    if is_train:
        return A.Compose(
            [
                A.LongestMaxSize(max_size=max_size),
                A.RandomBrightnessContrast(p=0.5),
                A.GaussNoise(p=0.2),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(format="coco", label_fields=["class_labels"]),
        )
    else:
        return A.Compose(
            [
                A.LongestMaxSize(max_size=max_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(format="coco", label_fields=["class_labels"]),
        )
