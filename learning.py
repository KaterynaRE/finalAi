import os
import json
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models, datasets
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model

MODEL_PATH = 'model.h5'
HISTORY_PATH = 'history.json'

def build_model():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax'),
    ])
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def history_model(h):
    if h is None:
        print("Історія навчання відсутня.")
        return
    if hasattr(h, 'history'):
        hist = h.history
    else:
        hist = h
    if 'accuracy' in hist and 'val_accuracy' in hist:
        plt.figure(figsize=(8,5))
        plt.plot(hist['accuracy'], label='Тренування')
        plt.plot(hist['val_accuracy'], label='Валідація')
        plt.xlabel('Епоха')
        plt.ylabel('Точність')
        plt.legend()
        plt.title('Динаміка точності')
        plt.show()
    else:
        print("В історії відсутні ключі 'accuracy' та 'val_accuracy'.")

def train_save():
    # Завантаження CIFAR-10
    (X_train, y_train), (X_test, y_test) = datasets.cifar10.load_data()
    X_train, X_test = X_train / 255.0, X_test / 255.0

    # Аугментація
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )
    datagen.fit(X_train)

    model = build_model()
    history = model.fit(datagen.flow(X_train, y_train, batch_size=64),
                        epochs=25,
                        validation_data=(X_test, y_test))

    # Збереження моделі та історії
    print("Поточна директорія:", os.getcwd())
    print("Шлях моделі:", os.path.abspath(MODEL_PATH))

    model.save(MODEL_PATH)
    with open(HISTORY_PATH, 'w') as f:
        json.dump(history.history, f)
    print(f"Модель збережена в {MODEL_PATH}, історія в {HISTORY_PATH}")
    return history

def load_history():
    print("Перевірка файлу:", os.getcwd())
    print("Файл існує?:", os.path.exists(MODEL_PATH))

    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH, 'r') as f:
            return json.load(f)
    return None

def main():
    if os.path.exists(MODEL_PATH):
        print("Модель вже існує")
        # model = load_model(MODEL_PATH)
        history = load_history()
        history_model(history)
    else:
        print("Модель відсутня")
        history = train_save()
        history_model(history)

if __name__ == "__main__":
    main()
