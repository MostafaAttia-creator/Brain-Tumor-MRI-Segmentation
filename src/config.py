from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
MODEL_PATH = ROOT / "models" / "best.pt"
CHECKPOINT_PATH = ROOT / "models" / "checkpoint.pt"

ENCODER = "resnet50"
IMAGE_SIZE = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

SEED = 42
BATCH_SIZE = 16
EPOCHS = 50
LR = 3e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 7
TUMOR_WEIGHT = 3.0
THRESHOLD = 0.5
