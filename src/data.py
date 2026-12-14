import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from config import BATCH_SIZE, DATA_DIR, IMAGE_SIZE, MEAN, SEED, STD, TUMOR_WEIGHT


class BrainTumorDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = cv2.imread(str(self.image_paths[index]))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(self.mask_paths[index]), cv2.IMREAD_GRAYSCALE)
        mask = (mask > 0).astype("float32")

        augmented = self.transform(image=image, mask=mask)
        return augmented["image"], augmented["mask"].unsqueeze(0)


def get_train_transform():
    return A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.Affine(translate_percent=(-0.05, 0.05), scale=(0.9, 1.1), rotate=(-20, 20), p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
        A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.2),
        A.GaussianBlur(blur_limit=(3, 5), p=0.1),
        A.GaussNoise(std_range=(0.02, 0.05), p=0.2),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])


def get_eval_transform():
    return A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])


def load_splits():
    patients = sorted(p for p in DATA_DIR.iterdir() if p.is_dir() and any(p.glob("*_mask.tif")))
    if not patients:
        raise FileNotFoundError(f"No patient folders found in {DATA_DIR}")

    train, rest = train_test_split(patients, test_size=0.2, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, random_state=SEED)

    splits = []
    for group in (train, val, test):
        masks = [m for patient in group for m in sorted(patient.glob("*_mask.tif"))]
        images = [m.with_name(m.name.replace("_mask", "")) for m in masks]
        splits.append((images, masks))
    return splits


def make_loaders():
    (train_x, train_y), (val_x, val_y), (test_x, test_y) = load_splits()

    weights = [TUMOR_WEIGHT if cv2.imread(str(m), cv2.IMREAD_GRAYSCALE).any() else 1.0 for m in train_y]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights))

    train_loader = DataLoader(
        BrainTumorDataset(train_x, train_y, get_train_transform()),
        batch_size=BATCH_SIZE,
        sampler=sampler,
    )
    val_loader = DataLoader(
        BrainTumorDataset(val_x, val_y, get_eval_transform()), batch_size=BATCH_SIZE
    )
    test_loader = DataLoader(
        BrainTumorDataset(test_x, test_y, get_eval_transform()), batch_size=BATCH_SIZE
    )
    return train_loader, val_loader, test_loader
