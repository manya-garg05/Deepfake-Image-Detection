import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

from models.fusion_model import FusionModel


# -------------------------
# DEVICE
# -------------------------

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Using Device:", device)


# -------------------------
# RGB TRANSFORM
# -------------------------

rgb_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -------------------------
# FFT IMAGE
# -------------------------

def create_fft_image(image):

    gray = cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2GRAY
    )

    fft = np.fft.fft2(gray)

    fft_shift = np.fft.fftshift(fft)

    magnitude = np.log(
        np.abs(fft_shift) + 1
    )

    magnitude = cv2.resize(
        magnitude,
        (224, 224)
    )

    magnitude = (
        magnitude - magnitude.min()
    ) / (
        magnitude.max()
        - magnitude.min()
        + 1e-8
    )

    magnitude = np.stack(
        [magnitude] * 3,
        axis=-1
    )

    magnitude = torch.tensor(
        magnitude,
        dtype=torch.float32
    ).permute(2, 0, 1)

    return magnitude


# -------------------------
# LOAD MODEL
# -------------------------

model = FusionModel()

checkpoint = torch.load(
    "deepfake_world_v5_best.pth",
    map_location="cpu"
)

model.load_state_dict(
    checkpoint
)

model.to(device)

model.eval()

print("Model Loaded")


# -------------------------
# LOAD IMAGE
# -------------------------

image_path = "test_images/photo.jpeg"

image = Image.open(
    image_path
).convert("RGB")

rgb = rgb_transform(
    image
).unsqueeze(0)

fft = create_fft_image(
    image
).unsqueeze(0)

rgb = rgb.to(device)
fft = fft.to(device)


# -------------------------
# PREDICT
# -------------------------

with torch.no_grad():

    outputs = model(rgb, fft)

    probs = F.softmax(outputs, dim=1)

print("Raw logits:", outputs.cpu().numpy())
print("Probabilities:", probs.cpu().numpy())

confidence, prediction = torch.max(
    probs,
    dim=1
)

print("Class:", prediction.item())