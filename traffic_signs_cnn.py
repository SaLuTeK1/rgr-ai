import os
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50, MobileNetV2
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report


# =======================
#  НАЛАШТУВАННЯ
# =======================

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS_BASE = 5      # базове навчання (заморожена база)
EPOCHS_FT = 5        # fine-tuning

BASE_DIR = "data/gtsrb"
TRAIN_DIR = os.path.join(BASE_DIR, "Train")
TEST_DIR = os.path.join(BASE_DIR, "Test")
VAL_DIR = None

RUN_FINE_TUNING = True
RUN_ENSEMBLE = True
RUN_QUANTIZATION = True
RUN_ROBUSTNESS_TEST = True

def create_generators():
    """Створює train / val генератори з однієї папки Train (GTSRB)."""

    if not os.path.isdir(TRAIN_DIR):
        raise FileNotFoundError(f"Папку з тренувальними даними не знайдено: {TRAIN_DIR}")

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=False,
        validation_split=0.2   # 80% train, 20% val
    )

    # TRAIN
    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training"
    )

    # VAL
    val_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False
    )

    # Test із GTSRB ми поки можемо не чіпати (бо там немає папок по класах),
    # тому повертаємо None і оцінюємо по val_gen.
    test_gen = None

    return train_gen, val_gen, test_gen


def build_model(base_model, num_classes):
    """Будуємо модель зверху на базовій CNN (ResNet/MobileNet)."""
    base_model.trainable = False  # на першому етапі заморожена

    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=optimizers.Adam(1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def plot_history(history, title_prefix=""):
    """Графіки навчання (accuracy/loss)."""
    if history is None:
        return

    hist = history.history

    plt.figure(figsize=(10, 4))
    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(hist.get("accuracy", []), label="train_acc")
    plt.plot(hist.get("val_accuracy", []), label="val_acc")
    plt.title(f"{title_prefix} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(hist.get("loss", []), label="train_loss")
    plt.plot(hist.get("val_loss", []), label="val_loss")
    plt.title(f"{title_prefix} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.show()


def evaluate_and_confusion(model, data_gen, title="Confusion matrix"):
    """Рахуємо accuracy + будуємо confusion matrix + classification report."""
    y_true = data_gen.classes
    class_indices = data_gen.class_indices
    idx_to_class = {v: k for k, v in class_indices.items()}
    class_labels = [idx_to_class[i] for i in range(len(idx_to_class))]

    start = time.time()
    y_pred_proba = model.predict(data_gen)
    end = time.time()

    y_pred = np.argmax(y_pred_proba, axis=1)
    acc = (y_true == y_pred).mean()
    inference_time = (end - start) / len(y_true)

    print(f"{title} – Accuracy: {acc:.4f}")
    print(f"Середній час інференсу на 1 зображення: {inference_time:.6f} с")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=False,
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.show()

    print("Classification report:")
    print(classification_report(y_true, y_pred, target_names=class_labels))

    return acc, cm


def fine_tune_model(model, base_model, train_gen, val_gen,
                    trainable_layers=20, epochs=EPOCHS_FT, lr=1e-5, name=""):
    """Розморожуємо верхні шари та донавчаємо модель."""
    # Розморожуємо останні trainable_layers шарів
    for layer in base_model.layers[-trainable_layers:]:
        layer.trainable = True

    model.compile(
        optimizer=optimizers.Adam(lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    print(f"\nПочинаємо fine-tuning для {name} (останні {trainable_layers} шарів)...")
    callbacks = [EarlyStopping(patience=2, restore_best_weights=True)]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks
    )
    return history


def ensemble_predict(models, data_gen):
    """Усереднюємо ймовірності з кількох моделей."""
    preds = [m.predict(data_gen) for m in models]
    avg_probs = np.mean(preds, axis=0)
    y_pred = np.argmax(avg_probs, axis=1)
    return y_pred, avg_probs


def add_gaussian_noise(images, std=0.1):
    noise = np.random.normal(0, std, images.shape)
    noisy = np.clip(images + noise, 0., 1.)
    return noisy


def add_salt_pepper_noise(images, amount=0.05):
    noisy = images.copy()
    n_samples, h, w, c = noisy.shape
    num_pixels = int(h * w * amount)

    for i in range(n_samples):
        # сіль
        coords = (
            np.random.randint(0, h, num_pixels),
            np.random.randint(0, w, num_pixels)
        )
        noisy[i, coords[0], coords[1], :] = 1.0

        # перець
        coords = (
            np.random.randint(0, h, num_pixels),
            np.random.randint(0, w, num_pixels)
        )
        noisy[i, coords[0], coords[1], :] = 0.0

    return noisy


# =======================
#  ОСНОВНИЙ СКРИПТ
# =======================

if __name__ == "__main__":
    # 1. Генератори даних
    train_gen, val_gen, test_gen = create_generators()
    num_classes = train_gen.num_classes

    # 2. Базові моделі (ResNet50, MobileNetV2)
    resnet_base = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
    )

    mobilenet_base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
    )

    resnet_model = build_model(resnet_base, num_classes)
    mobilenet_model = build_model(mobilenet_base, num_classes)

    # 3. Базове навчання (feature extraction)
    print("\n=== Навчання ResNet (заморожена база) ===")
    resnet_hist_base = resnet_model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_BASE,
        callbacks=[EarlyStopping(patience=2, restore_best_weights=True)]
    )

    print("\n=== Навчання MobileNetV2 (заморожена база) ===")
    mobilenet_hist_base = mobilenet_model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_BASE,
        callbacks=[EarlyStopping(patience=2, restore_best_weights=True)]
    )

    # 4. Fine-tuning (донавчання верхніх шарів)
    if RUN_FINE_TUNING:
        resnet_hist_ft = fine_tune_model(
            resnet_model,
            resnet_base,
            train_gen,
            val_gen,
            trainable_layers=20,
            epochs=EPOCHS_FT,
            lr=1e-5,
            name="ResNet50"
        )

        mobilenet_hist_ft = fine_tune_model(
            mobilenet_model,
            mobilenet_base,
            train_gen,
            val_gen,
            trainable_layers=30,
            epochs=EPOCHS_FT,
            lr=1e-5,
            name="MobileNetV2"
        )
    else:
        resnet_hist_ft = None
        mobilenet_hist_ft = None

    # 5. Графіки навчання
    plot_history(resnet_hist_base, "ResNet (base)")
    plot_history(resnet_hist_ft, "ResNet (fine-tuning)")
    plot_history(mobilenet_hist_base, "MobileNetV2 (base)")
    plot_history(mobilenet_hist_ft, "MobileNetV2 (fine-tuning)")

    # 6. Оцінка на валідації (або тесті)
    eval_gen = test_gen if test_gen is not None else val_gen

    print("\n=== Оцінка ResNet50 ===")
    resnet_acc, resnet_cm = evaluate_and_confusion(
        resnet_model,
        eval_gen,
        title="ResNet50 – Confusion matrix"
    )

    print("\n=== Оцінка MobileNetV2 ===")
    mobilenet_acc, mobilenet_cm = evaluate_and_confusion(
        mobilenet_model,
        eval_gen,
        title="MobileNetV2 – Confusion matrix"
    )

    # 7. Ансамбль моделей (усереднення ймовірностей)
    if RUN_ENSEMBLE:
        print("\n=== Ансамбль ResNet50 + MobileNetV2 ===")
        y_true = eval_gen.classes
        y_ens, y_ens_proba = ensemble_predict(
            [resnet_model, mobilenet_model],
            eval_gen
        )
        ens_acc = (y_true == y_ens).mean()
        print(f"Ensemble accuracy: {ens_acc:.4f}")

        class_indices = eval_gen.class_indices
        idx_to_class = {v: k for k, v in class_indices.items()}
        class_labels = [idx_to_class[i] for i in range(len(idx_to_class))]

        cm_ens = confusion_matrix(y_true, y_ens)
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm_ens,
            annot=False,
            cmap="Greens",
            xticklabels=class_labels,
            yticklabels=class_labels
        )
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title("Ensemble ResNet50 + MobileNetV2")
        plt.tight_layout()
        plt.show()

    # 8. Квантизація MobileNet (TFLite)
    if RUN_QUANTIZATION:
        import tensorflow as tf

        print("\n=== Квантизація MobileNetV2 ===")
        mobilenet_model.save("mobilenet_traffic_ft.h5")

        converter = tf.lite.TFLiteConverter.from_keras_model(mobilenet_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()

        with open("mobilenet_traffic_ft_quant.tflite", "wb") as f:
            f.write(tflite_model)

        size_before = os.path.getsize("mobilenet_traffic_ft.h5") / (1024 * 1024)
        size_after = os.path.getsize("mobilenet_traffic_ft_quant.tflite") / (1024 * 1024)
        print(f"Розмір до квантизації: {size_before:.2f} MB")
        print(f"Розмір після квантизації: {size_after:.2f} MB")

    # 9. Дослідження стійкості (шум)
    if RUN_ROBUSTNESS_TEST:
        print("\n=== Дослідження стійкості до шуму (ResNet50) ===")
        # беремо одну батчу з eval_gen
        x_batch, y_batch = next(eval_gen)
        # eval_gen вже відмасштабований (0-1)

        x_gauss = add_gaussian_noise(x_batch, std=0.15)
        x_sp = add_salt_pepper_noise(x_batch, amount=0.05)

        pred_clean = np.argmax(resnet_model.predict(x_batch), axis=1)
        pred_gauss = np.argmax(resnet_model.predict(x_gauss), axis=1)
        pred_sp = np.argmax(resnet_model.predict(x_sp), axis=1)

        same_gauss = (pred_clean == pred_gauss).mean()
        same_sp = (pred_clean == pred_sp).mean()

        print(f"Збіг передбачень (чисті vs Gaussian шум): {same_gauss:.2f}")
        print(f"Збіг передбачень (чисті vs salt-and-pepper): {same_sp:.2f}")

    print("\nГотово ✅")
