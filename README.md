🧠 Proyecto de Deep Learning: Clasificación de Imágenes con CNNs
Este proyecto desarrolla un clasificador de imágenes robusto utilizando Redes Neuronales Convolucionales (CNN) con TensorFlow/Keras. El objetivo es clasificar las 10 categorías de objetos del dataset CIFAR-10.

🎯 Metodología del Proyecto
1. Dataset: CIFAR-10
Descripción: 60,000 imágenes a color (RGB) de 32×32 píxeles, distribuidas en 10 clases (ej. gato, avión, camión).

Preprocesamiento:

Normalización: Los valores de píxeles se escalaron a [0, 1] (dividiendo por 255).

Codificación One-Hot: Las etiquetas categóricas se convirtieron a formato binario.

2. Arquitectura de la CNN
Se diseñó una arquitectura secuencial con énfasis en la extracción de características y la regularización:

Capa	Tipo	Parámetros Clave	Propósito
Input	Data Augmentation	Flip, Rotation, Zoom	Mitigación de Overfitting y aumento de la diversidad.
Conv + Pool	Conv2D(32), MaxPooling2D	Kernel (3,3), ReLU	Extracción inicial de features de bajo nivel.
Conv + Pool	Conv2D(64), MaxPooling2D	Kernel (3,3), ReLU	Extracción de features de nivel intermedio.
Conv	Conv2D(64)	Kernel (3,3), ReLU	Refinamiento de features.
Clasificación	Flatten, Dense(64), Dropout(0.5), Dense(10)	Activación Softmax (salida)	Dropout para regularización. Clasificación final de las 10 clases.

Exportar a Hojas de cálculo
3. Estrategias de Regularización y Evaluación
Data Augmentation: Se aplicaron transformaciones en tiempo real (volteo horizontal, rotación, zoom) a las imágenes de entrenamiento para simular mayor diversidad de datos y reducir el Overfitting.

Dropout (0.5): Se aplicó una tasa de Dropout del 50% antes de la capa densa final para evitar que las neuronas codependan durante el entrenamiento.

Early Stopping: Se utilizó un callback para monitorear el val_loss y detener el entrenamiento si no se observaba mejoría después de 10 épocas (patience=10), asegurando la mejor convergencia sin sobreajuste.

🛠️ Archivos y Ejecución
Requisitos
Asegúrate de tener instalado el siguiente entorno de Python:

Bash

pip install tensorflow keras numpy streamlit Pillow
1. Entrenamiento del Modelo
El script modelo.py se encarga de todo el ciclo de Deep Learning: carga de datos, preprocesamiento, construcción del modelo, entrenamiento y guardado.

Bash

python modelo.py
Salida: Se generará el archivo cifar10_cnn_model.keras.

2. Despliegue de la Aplicación
La aplicación Streamlit permite interactuar con el modelo entrenado, subiendo nuevas imágenes para su clasificación.

Bash

streamlit run app.py
Accede a http://localhost:8501 en tu navegador para interactuar con el clasificador.