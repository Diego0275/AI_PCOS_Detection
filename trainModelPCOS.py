import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.utils import class_weight

# --- 1. CONFIGURACIÓN (AJUSTAR RUTAS) ---
# Asegúrate de que esta ruta coincida con tu carpeta descomprimida
# Si descomprimiste en la misma carpeta, suele ser algo así:
RUTA_DATASET = './PCOS' 

IMG_SIZE = (224, 224)
BATCH_SIZE = 16  # Bajamos a 16 para no saturar tu RAM en local

print(f"Buscando datos en: {os.path.abspath(RUTA_DATASET)}")

if not os.path.exists(RUTA_DATASET):
    print("❌ ERROR: No encuentro la carpeta. Verifica la ruta.")
    exit()

# --- 2. GENERADORES DE DATOS ---
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=15,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

print("Cargando imágenes de entrenamiento...")
train_generator = datagen.flow_from_directory(
    RUTA_DATASET,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training',
    shuffle=True
)

print("Cargando imágenes de validación...")
val_generator = datagen.flow_from_directory(
    RUTA_DATASET,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

# --- 3. MODELO ---
def crear_modelo():
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = True 
    
    # Congelamos las capas base para que sea más ligero entrenar en CPU
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(1, activation='sigmoid')
    ])
    return model

model = crear_modelo()

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# --- 4. CALLBACKS Y PESOS ---
# Guardaremos el modelo en la misma carpeta del script
checkpoint = ModelCheckpoint(
    'modelo_pcos_local.keras',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

# Calcular pesos para balancear
train_labels = train_generator.classes
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_labels),
    y=train_labels
)
mis_pesos = dict(enumerate(class_weights))

# --- 5. ENTRENAMIENTO ---
print("\n🚀 Iniciando entrenamiento LOCAL...")
print("NOTA: Esto puede tardar mucho si no tienes GPU. Ten paciencia.")

try:
    history = model.fit(
        train_generator,
        epochs=5, # Probamos con pocas épocas primero
        validation_data=val_generator,
        callbacks=[checkpoint, early_stop],
        class_weight=mis_pesos
    )
    print("✅ Entrenamiento finalizado. Modelo guardado como 'modelo_pcos_local.keras'")

except KeyboardInterrupt:
    print("\n⚠️ Entrenamiento detenido manualmente.")
    model.save('modelo_pcos_local_interrumpido.keras')
    print("Progreso guardado.")