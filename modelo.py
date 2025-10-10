# modelo.py
import tensorflow as tf
from tensorflow.keras import layers, models, datasets, utils # type: ignore
import numpy as np

# Definición de constantes
NUM_CLASSES = 10
INPUT_SHAPE = (32, 32, 3)
MODEL_NAME = 'cifar10_cnn_model.keras'

def build_and_train_model():
    # 1. Cargar y Preprocesar Datos
    print("Cargando y preprocesando el dataset CIFAR-10...")
    (x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data()

    # Normalización de píxeles: [0, 255] -> [0, 1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # Codificación One-Hot de las etiquetas
    y_train = utils.to_categorical(y_train, NUM_CLASSES)
    y_test = utils.to_categorical(y_test, NUM_CLASSES)

    # 2. Definición de Data Augmentation
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"), # Volteo horizontal aleatorio
        layers.RandomRotation(0.1),      # Rotación aleatoria de hasta 10%
        layers.RandomZoom(0.1),          # Zoom aleatorio de hasta 10%
    ])

    # 3. Construcción del Modelo CNN
    model = models.Sequential([
        # Data Augmentation (Aplicada solo durante el entrenamiento)
        data_augmentation,
        
        # Capa 1
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=INPUT_SHAPE),
        layers.MaxPooling2D((2, 2)),
        
        # Capa 2
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Capa 3
        layers.Conv2D(64, (3, 3), activation='relu'),
        
        # Aplanamiento de la salida para las capas densas
        layers.Flatten(),
        
        # Regularización con Dropout
        layers.Dropout(0.5), # 50% de las neuronas apagadas aleatoriamente
        
        # Capa Densa (Clasificador)
        layers.Dense(64, activation='relu'),
        
        # Capa de Salida
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])

    # 4. Compilación del Modelo
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    # 5. Entrenamiento del Modelo
    print("\nEntrenando el modelo...")
    # Early Stopping: Detiene el entrenamiento si el loss de validación no mejora
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    history = model.fit(x_train, y_train, 
                        epochs=50, 
                        batch_size=64, 
                        validation_data=(x_test, y_test),
                        callbacks=[early_stop])

    # 6. Evaluación Final
    print("\nEvaluación final del modelo en el conjunto de prueba:")
    loss, acc = model.evaluate(x_test, y_test, verbose=2)
    print(f"\nAccuracy Final: {acc*100:.2f}%")

    # 7. Guardar el Modelo
    model.save(MODEL_NAME)
    print(f"\nModelo guardado exitosamente como '{MODEL_NAME}'")
    
    return history

if __name__ == '__main__':
    build_and_train_model()