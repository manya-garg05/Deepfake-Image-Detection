import torch

from models.fusion_model import FusionModel

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Loading model...")

model = FusionModel()

checkpoint = torch.load(
    "deepfake_world_v5_best.pth",
    map_location=device
)

model.load_state_dict(
    checkpoint
)

model.to(device)

model.eval()

print("SUCCESS")