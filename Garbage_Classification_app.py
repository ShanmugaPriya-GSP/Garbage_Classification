
import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

model = load_model("garbage_classifier.keras")

class_labels = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

suggestions = {
    "cardboard": "Recycle in dry waste/cardboard bin.",
    "glass": "Dispose in glass recycling bin carefully.",
    "metal": "Recycle in metal waste bin.",
    "paper": "Recycle in paper waste bin.",
    "plastic": "Recycle if clean; avoid single-use plastic.",
    "trash": "Dispose in general waste bin."
}

st.title("♻️ RecycleVision - Garbage Classification")
st.write("Upload a garbage image and the model will classify it.")

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    img_resized = img.resize((224, 224))
    img_array = image.img_to_array(img_resized)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0]

    class_index = np.argmax(prediction)
    predicted_class = class_labels[class_index]
    confidence = prediction[class_index] * 100

    st.success(f"Predicted Class: {predicted_class}")
    st.info(f"Confidence: {confidence:.2f}%")
    st.warning(f"Suggestion: {suggestions[predicted_class]}")

    st.subheader("Top 3 Predictions")

    top_3 = prediction.argsort()[-3:][::-1]

    for i in top_3:
        st.write(f"{class_labels[i]}: {prediction[i] * 100:.2f}%")
