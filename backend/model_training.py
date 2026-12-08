import os
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from backend.config import (
    BASE_DIR,
    MODEL_PATH,
    CLASS_NAMES_PATH
)


# Dataset path
DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "Plant_leave_diseases_dataset_with_augmentation"
)


# Training settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
VALIDATION_SPLIT = 0.20
SEED = 42


def load_dataset():

    if not os.path.isdir(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"
    )

    class_names = train_ds.class_names

    with open(
        CLASS_NAMES_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(class_names))

    return train_ds, val_ds, class_names


def prepare_dataset(train_ds, val_ds):

    AUTOTUNE = tf.data.AUTOTUNE

    data_augmentation = tf.keras.Sequential([

        layers.RandomFlip("horizontal"),

        layers.RandomRotation(0.15),

        layers.RandomZoom(0.15)

    ])

    def preprocess_train(images, labels):

        images = data_augmentation(images)

        images = preprocess_input(images)

        return images, labels

    def preprocess_validation(images, labels):

        images = preprocess_input(images)

        return images, labels

    train_ds = train_ds.map(
        preprocess_train,
        num_parallel_calls=AUTOTUNE
    )

    val_ds = val_ds.map(
        preprocess_validation,
        num_parallel_calls=AUTOTUNE
    )

    train_ds = train_ds.prefetch(AUTOTUNE)

    val_ds = val_ds.prefetch(AUTOTUNE)

    return train_ds, val_ds


def build_model(number_of_classes):

    base_model = MobileNetV2(

        input_shape=(224, 224, 3),

        include_top=False,

        weights="imagenet"

    )

    base_model.trainable = False

    inputs = layers.Input(
        shape=(224, 224, 3)
    )

    x = base_model(
        inputs,
        training=False
    )

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        number_of_classes,
        activation="softmax"
    )(x)

    model = models.Model(
        inputs,
        outputs
    )

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]

    )

    return model, base_model


def train_model():

    print("Loading dataset...")

    train_ds, val_ds, class_names = load_dataset()

    print("Total classes:", len(class_names))

    print("Preparing images...")

    train_ds, val_ds = prepare_dataset(
        train_ds,
        val_ds
    )

    print("Building MobileNetV2 model...")

    model, base_model = build_model(
        len(class_names)
    )

    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=2,
            factor=0.2
        )

    ]

    print("Starting initial training...")

    model.fit(

        train_ds,

        validation_data=val_ds,

        epochs=EPOCHS,

        callbacks=callbacks

    )

    print("Fine tuning MobileNetV2...")

    base_model.trainable = True

    # Keep most layers frozen
    for layer in base_model.layers[:-30]:

        layer.trainable = False

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.00001
        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]

    )

    model.fit(

        train_ds,

        validation_data=val_ds,

        epochs=5,

        callbacks=callbacks

    )

    print("Training completed.")

    print("Best model saved at:", MODEL_PATH)

    print("Classes saved at:", CLASS_NAMES_PATH)


if __name__ == "__main__":

    train_model()