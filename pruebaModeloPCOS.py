import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt

# 1. CONFIGURACIÓN
MODELO_PATH = 'modelo_pcos_local.keras'
NOMBRE_IMAGEN = 'infprueba3.jpg' 

# 2. CARGAR EL MODELO
print(f"Cargando cerebro digital desde {MODELO_PATH}...")
try:
    model = tf.keras.models.load_model(MODELO_PATH)
    print("Modelo cargado.")
except:
    print("Error: No encuentro el archivo .keras")
    exit()

def predecir(ruta_img):
    # 3. PREPROCESAMIENTO (Igual que en el entrenamiento)
    # Cargamos la imagen a 224x224
    img = image.load_img(ruta_img, target_size=(224, 224))
    
    # Convertimos a array de números
    img_array = image.img_to_array(img)
    
    # Normalizamos (dividir por 255) -> IMPORTANTE
    img_array = img_array / 255.0
    
    # Expandimos dimensiones (la red espera un lote de imágenes, no una sola)
    # De (224, 224, 3) pasa a (1, 224, 224, 3)
    img_expanded = np.expand_dims(img_array, axis=0)
    
    # 4. PREDICCIÓN
    # El modelo devuelve un número entre 0 y 1
    prediccion = model.predict(img_expanded)[0][0]
    
    # 5. INTERPRETACIÓN (Recordando: 0=Infected, 1=Non-infected)
    print("\n" + "="*30)
    print(f"Valor crudo de la neurona: {prediccion:.4f}")
    
    if prediccion < 0.5:
        # Está más cerca del 0 (Infected)
        confianza = (1 - prediccion) * 100
        print(f"Diagnóstico: PCOS DETECTADO (Infected)")
        print(f"Confianza: {confianza:.2f}%")
    else:
        # Está más cerca del 1 (Non-infected)
        confianza = prediccion * 100
        print(f"Diagnóstico: OVARIO SANO (Non-infected)")
        print(f"Confianza: {confianza:.2f}%")
    print("="*30 + "\n")
    
    # Mostrar la imagen (Opcional)
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"Predicción: {'PCOS' if prediccion < 0.5 else 'SANO'}")
    plt.show()

# Ejecutar
predecir(NOMBRE_IMAGEN)