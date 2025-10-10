# app.py
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image # type: ignore
import numpy as np
from PIL import Image
import io

# Nombre del archivo del modelo guardado
MODEL_NAME = 'cifar10_cnn_model.keras' 
IMG_SIZE = (32, 32)
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

# Cargar el modelo
@st.cache_resource
def load_model():
    """Función para cargar el modelo pre-entrenado y cachearlo."""
    try:
        model = tf.keras.models.load_model(MODEL_NAME)
        st.success("Modelo cargado exitosamente.")
        return model
    except Exception as e:
        st.error(f"Error al cargar el modelo: {e}. Asegúrate de ejecutar 'python modelo.py' primero.")
        return None

model = load_model()

st.title("Clasificador de Imágenes CIFAR-10 con CNN")
st.markdown("Sube una imagen (32x32) para ver la clasificación de la red neuronal.")

# Subida del archivo por el usuario
uploaded_file = st.file_uploader("Elige una imagen...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    # 1. Leer y Preprocesar la Imagen
    try:
        # Abrir la imagen
        img = Image.open(uploaded_file)
        
        # --- SOLUCIÓN CRUCIAL ---
        # 1. Convertir a RGB explícitamente (elimina el canal alfa si existe)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Mostrar la imagen subida (ajustada para Streamlit)
        st.image(img, caption='Imagen Subida.', use_container_width=False, width=150)
        
        # Redimensionar la imagen a 32x32 (tamaño de entrada del modelo)
        img_resized = img.resize(IMG_SIZE)
        
        # 2. Convertir la imagen a un array de numpy
        # Usamos tf.keras.utils.img_to_array para una conversión estándar
        img_array = tf.keras.utils.img_to_array(img_resized) 
        
        # Normalizar los píxeles: [0, 255] -> [0, 1]
        img_array = img_array.astype('float32') / 255.0
        
        # Asegurarse de que la imagen tiene la forma correcta (1, 32, 32, 3)
        img_array = np.expand_dims(img_array, axis=0)

        # 2. Realizar la Predicción
        st.write("Realizando predicción...")
        prediction = model.predict(img_array)

        # 3. Interpretar la Predicción
        predicted_class_index = np.argmax(prediction[0])
        confidence = np.max(prediction[0]) * 100
        predicted_class_name = CLASS_NAMES[predicted_class_index]
        
        # 4. Mostrar Resultados
        st.markdown(f"**Predicción:** <span style='font-size: 24px; color: green;'>{predicted_class_name.capitalize()}</span>", unsafe_allow_html=True)
        st.write(f"**Confianza:** {confidence:.2f}%")

        # Mostrar todas las probabilidades
        st.subheader("Distribución de Probabilidades:")
        prob_df = {
            'Clase': CLASS_NAMES,
            'Probabilidad (%)': (prediction[0] * 100).round(2)
        }
        st.bar_chart(prob_df, x='Clase', y='Probabilidad (%)')

    except Exception as e:
        st.error(f"Ocurrió un error al procesar la imagen: {e}")