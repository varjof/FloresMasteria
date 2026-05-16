
import streamlit as st
import joblib
import numpy as np
import os

# --- Configuración de la página y tema (UX/Color Theory) ---
st.set_page_config(
    page_title="Predicción de Especie de Flor Iris 🌸",
    page_icon="🌱",
    layout="centered",
    initial_sidebar_state="auto",
    menu_items={
        'About': "Esta es una aplicación de predicción de la especie de la flor Iris usando un modelo KNN."
    }
)

# --- CSS personalizado para imagen de fondo y estilos ---
st.markdown(
    """
    <style>
    .reportview-container .main {
        background: url("https://images.unsplash.com/photo-1549419131-7b0b2e8a1d7f?ixlib=rb-1.2.1&auto=format&fit=crop&w=1950&q=80"); /* Imagen de Iris genérica */
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    /* Asegura que el contenido sea legible sobre el fondo */
    .main .block-container {
        background-color: rgba(255, 255, 255, 0.85); /* Fondo blanco semitransparente para el contenido */
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
    }
    h1, h2, h3, h4, h5, h6, .stMarkdown, label, .stSlider label, .stSelectbox label {
        color: #333333; /* Color de texto oscuro para legibilidad */
    }
    .stButton>button {
        background-color: #4CAF50; 
        color: white; 
        font-weight: bold; 
        border-radius: 8px; 
        border: none; 
        padding: 10px 20px; 
        cursor: pointer;
        transition: background-color 0.3s ease;
    }
    .stButton>button:hover {background-color: #45a049;}
    </style>
    """, unsafe_allow_html=True
)

# Ensure the current directory is set correctly for model loading
# This assumes the script is run from the directory where models are stored
# If not, adjust the path: os.chdir('/content/drive/MyDrive/Despliegue IRIS')

# Load the models
try:
    best_knn_model = joblib.load('best_knn_model.pkl')
    label_encoder_species = joblib.load('label_encoder_species.pkl')
    st.success("✅ Modelos cargados exitosamente!")
except Exception as e:
    st.error(f"❌ Error al cargar los modelos: {e}")
    st.stop() # Stop the app if models cannot be loaded

# --- Título y descripción (UX) ---
st.title('🌸 Predicción de Especie de Flor Iris')
st.markdown('### Ingrese las características de la flor para predecir su especie.')
st.write('Utilizamos un modelo de K-Nearest Neighbors (KNN) para clasificar la especie de Iris.')

# --- Widgets de entrada en columnas para una mejor organización (UX) ---
st.markdown("**Medidas de la Flor (en cm):**")
col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider('Largo del Sépal', 0.0, 10.0, 5.0, 0.1, help='Longitud del sépalo en centímetros')
    sepal_width = st.slider('Ancho del Sépal', 0.0, 5.0, 3.0, 0.1, help='Ancho del sépalo en centímetros')

with col2:
    petal_length = st.slider('Largo del Pétalo', 0.0, 7.0, 4.0, 0.1, help='Longitud del pétalo en centímetros')
    petal_width = st.slider('Ancho del Pétalo', 0.0, 3.0, 1.0, 0.1, help='Ancho del pétalo en centímetros')

st.markdown('---')

# --- Botón de predicción ---
if st.button('🚀 Predecir Especie'):
    # Prepare input data for prediction
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    # Make prediction
    predicted_label = best_knn_model.predict(input_data)

    # Decode the predicted label
    predicted_species = label_encoder_species.inverse_transform(predicted_label)

    # --- Mostrar resultado de predicción (UX/Visual Appeal) ---
    st.success(f'✨ La especie predicha es: **{predicted_species[0].capitalize()}**')
    st.balloons()

st.markdown('---')
st.info('💡 **Sugerencia:** Ajusta los valores de los sliders y haz clic en "Predecir Especie" para ver cómo cambia la predicción.')
