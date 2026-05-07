from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow import keras

# ---------------------------------------------------------
# Configuración general
# ---------------------------------------------------------
st.set_page_config(
    page_title="Detector de emociones faciales",
    page_icon="🙂",
    layout="wide"
)

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "models" / "mobilenetv2_finetuned.keras"
LABELS_PATH = APP_DIR / "assets" / "labels.json"
IMG_SIZE = (160, 160)

# ---------------------------------------------------------
# Utilidades
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en: {MODEL_PATH}"
        )
    return keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_labels():
    if not LABELS_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró labels.json en: {LABELS_PATH}"
        )
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [data[str(i)] for i in range(len(data))]

def prepare_image(image, img_size=(160, 160)):
    image = image.convert("RGB")
    image_resized = image.resize(img_size)
    image_array = np.array(image_resized, dtype=np.float32)
    image_batch = np.expand_dims(image_array, axis=0)
    return image_batch

def predict_emotion(model, image_batch, class_names):
    probs = model.predict(image_batch, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx]
    pred_conf = float(probs[pred_idx]) * 100

    df_probs = pd.DataFrame({
        "Emoción": class_names,
        "Probabilidad (%)": probs * 100
    }).sort_values("Probabilidad (%)", ascending=False).reset_index(drop=True)

    return pred_class, pred_conf, df_probs

# ---------------------------------------------------------
# Cargar recursos
# ---------------------------------------------------------
try:
    model = load_model()
    class_names = load_labels()
except Exception as e:
    st.error(str(e))
    st.stop()

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.title("Acerca de")
    st.write("Clasificación de emociones faciales con el modelo fine-tuneado.")
    st.write(f"Modelo cargado: {model.name}")
    st.info("Sube una imagen frontal, con buena iluminación y el rostro visible.")

# ---------------------------------------------------------
# Encabezado
# ---------------------------------------------------------
st.title("Detector de emociones faciales")
st.write("Sube una imagen y el modelo estimará la emoción predominante.")

# ---------------------------------------------------------
# Layout principal
# ---------------------------------------------------------
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    uploaded_file = st.file_uploader(
        "Selecciona una imagen",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Imagen cargada", use_container_width=True)
    else:
        st.info("Esperando imagen...")

with col2:
    if uploaded_file is not None:
        image_batch = prepare_image(image, IMG_SIZE)
        pred_class, pred_conf, df_probs = predict_emotion(model, image_batch, class_names)

        st.subheader("Resultado")
        st.metric(
            label="Emoción predicha",
            value=pred_class,
            delta=f"{pred_conf:.2f}% de confianza"
        )

        st.subheader("Probabilidades por clase")
        chart_df = df_probs.set_index("Emoción")
        st.bar_chart(chart_df)

        st.subheader("Tabla de probabilidades")
        st.dataframe(df_probs, use_container_width=True, hide_index=True)
    else:
        st.subheader("Resultado")
        st.write("Aquí aparecerá la predicción.")

st.caption("La app asume que el preprocesamiento ya está integrado dentro del modelo guardado.")
