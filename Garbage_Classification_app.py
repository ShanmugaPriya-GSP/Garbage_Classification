
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "garbage_classifier.keras"

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

model = load_model(MODEL_PATH)

class_labels = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

suggestions = {
    "cardboard": "Recycle in the dry waste or cardboard bin.",
    "glass": "Place carefully in the glass recycling bin.",
    "metal": "Recycle in the metal waste bin.",
    "paper": "Recycle in the paper waste bin.",
    "plastic": "Recycle if clean and avoid single-use plastic.",
    "trash": "Dispose of it in the general waste bin.",
}

st.title("♻️ RecycleVision")
st.write("Upload a garbage image to classify it.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")

    st.image(
        img,
        caption="Uploaded image",
        use_container_width=True,
    )

    img_resized = img.resize((224, 224))
    img_array = image.img_to_array(img_resized)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)[0]

    class_index = int(np.argmax(prediction))
    predicted_class = class_labels[class_index]
    confidence = float(prediction[class_index] * 100)

    st.success(f"Predicted class: {predicted_class.title()}")
    st.info(f"Confidence: {confidence:.2f}%")
    st.warning(suggestions[predicted_class])

    st.subheader("Top 3 predictions")

    top_indices = prediction.argsort()[-3:][::-1]

    for index in top_indices:
        st.write(
            f"{class_labels[index].title()}: "
            f"{prediction[index] * 100:.2f}%"
        )
