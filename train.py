import tensorflow as tf
import tensorflow_datasets as tfds

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

(train_ds, validation_ds, test_ds), info = tfds.load(
    "cats_vs_dogs",
    data_dir="./data/tfds",
    split=["train[:80%]", "train[80%:90%]","train[90%:]"],
    with_info =True,
    as_supervised=True
)


IMG_SIZE = (224,224)



def preprocess(image,label):
    image = tf.image.resize(image, IMG_SIZE)
    return image,label



train_ds = train_ds.map(preprocess)
validation_ds = validation_ds.map(preprocess)
test_ds = test_ds.map(preprocess)

BATCH_SIZE =32

train_ds = train_ds.batch(BATCH_SIZE)
validation_ds = validation_ds.batch(BATCH_SIZE)
test_ds = test_ds.batch(BATCH_SIZE)




base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224,224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable= False

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history=model.fit(
    train_ds,
    validation_data=validation_ds,
    epochs=5
)

model.save("cat_dog_model.keras")

test_loss, test_accuracy = model.evaluate(test_ds)
print("Test Accuracy:", test_accuracy)




y_true = []
y_pred = []

for images, labels in test_ds:
    predictions = model.predict(images, verbose=0)
    y_true.extend(labels.numpy())
    y_pred.extend((predictions >= 0.5).astype(int).flatten())

cm = confusion_matrix(y_true, y_pred)
print("Confusion Matrix:")
print(cm)

plt.figure(figsize=(6, 5))
plt.imshow(cm)
plt.title("Cat vs Dog Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks([0, 1], ["Cat", "Dog"])
plt.yticks([0, 1], ["Cat", "Dog"])

for i in range (2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.savefig("confusion_matrix.png")
plt.show()



plt.figure(figsize=(6, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("accuracy_graph.png")
plt.show()



plt.figure(figsize=(6, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig("loss_graph.png")
plt.show()
