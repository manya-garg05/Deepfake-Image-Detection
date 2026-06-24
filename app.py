import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import cv2

from PIL import Image
from torchvision import transforms

from models.fusion_model import FusionModel


# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="DeepFake World V5",
    layout="centered"
)

st.title("DeepFake World V5")
st.write(
    "Upload an image and detect whether it is REAL or AI GENERATED."
)


# =========================
# DEVICE
# =========================

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


# =========================
# RGB TRANSFORM
# =========================

rgb_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================
# FFT IMAGE
# =========================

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


# =========================
# LOAD MODEL
# =========================

@st.cache_resource
def load_model():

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

    return model


model = load_model()


# =========================
# UPLOAD IMAGE
# =========================

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    rgb = rgb_transform(
        image
    ).unsqueeze(0)

    fft = create_fft_image(
        image
    ).unsqueeze(0)

    rgb = rgb.to(device)
    fft = fft.to(device)

    with torch.no_grad():

        outputs = model(
            rgb,
            fft
        )

        probs = F.softmax(
            outputs,
            dim=1
        )

        confidence, prediction = torch.max(
            probs,
            dim=1
        )

    label_map = {
        0: "REAL",
        1: "FAKE"
    }

    st.subheader(
        f"Prediction: {label_map[prediction.item()]}"
    )

    st.write(
        f"Confidence: {confidence.item()*100:.2f}%"
    )