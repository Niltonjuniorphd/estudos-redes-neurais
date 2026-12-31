#%%


# esconder logs internos do TensorFlow (precisa vir antes do import)
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
import keras
import numpy as np
# Report the detected device; TensorFlow falls back to the CPU when no GPU is found
gpus = tf.config.list_physical_devices('GPU')
print('Device:', 'GPU' if gpus else 'CPU')

#%%
print(tf.__version__)
print(keras.__version__)
import matplotlib.pyplot as plt

#%%
fashon_mnist = keras.datasets.fashion_mnist
(X_train_full, y_train_full), (x_test, y_test) = fashon_mnist.load_data()
print(X_train_full.shape)
print(y_train_full.shape)

# %%
x_valid, x_train = X_train_full[:5000] / 255.0, X_train_full[5000:] / 255.0
y_valid, y_train = y_train_full[:5000], y_train_full[5000:]
x_test = x_test / 255.0  # mesma escala do treino e da validação

# %%

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

fig, axes = plt.subplots(3, 5, figsize=(10, 7))
for ax, image, label in zip(axes.flat, x_train[:15], y_train[:15]):
    ax.imshow(image, cmap="gray")
    ax.set_title(class_names[label])
    ax.axis("off")

plt.tight_layout()
plt.show()

#%%
keras.utils.set_random_seed(42)  # resultados reproduzíveis
model = keras.models.Sequential([
    keras.Input(shape=(28, 28)),
    keras.layers.Flatten(),
#    keras.layers.Dense(300, activation="relu"),
    keras.layers.Dense(100, activation="relu"),
    keras.layers.Dense(10, activation="softmax")
])
model.summary()

#%%
hidden1 = model.layers[1]
print(hidden1.name)

weights, biases = hidden1.get_weights()
print(weights.shape)
print(biases.shape)
weights[:5]

# %%
model.compile(loss="sparse_categorical_crossentropy",
              optimizer= keras.optimizers.SGD(learning_rate=0.01),
              metrics=["accuracy"])

#%%

history = model.fit(x_train, y_train, epochs=30,
                    validation_data=(x_valid, y_valid))


# %%
import pandas as pd

df = pd.DataFrame(history.history)
df.index = df.index + 1  # épocas a partir de 1

treino = df[["loss", "accuracy"]]
valid = df[["val_loss", "val_accuracy"]]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(treino.index - 0.5, treino, label=treino.columns)  # meia época para a esquerda
ax.plot(valid.index, valid, "--", label=valid.columns)

ax.set_xlim(0, len(df))
ax.set_ylim(0, 1)
ax.set_xlabel("Época")
ax.grid(True)
ax.legend()
plt.show()

# %%
tr = model.evaluate(x_train, y_train, return_dict=True)
val = model.evaluate(x_valid, y_valid, return_dict=True)
test = model.evaluate(x_test, y_test, return_dict=True)
pd.DataFrame([tr, val, test],
             index=["Treino", "Validação", "Teste"]).round(2)


# %%
x_new = x_test[:15]
y_proba = model.predict(x_new)
print(y_proba.round(2))

y_cls = np.argmax(y_proba, axis=1)
print(y_cls)

# %%
colunas = min(5, len(x_new))
linhas = int(np.ceil(len(x_new) / colunas))

fig, axes = plt.subplots(linhas, colunas, squeeze=False,
                         figsize=(2.6 * colunas, 3.4 * linhas))
for ax in axes.flat:
    ax.axis("off")

for ax, image, proba, pred, real in zip(axes.flat, x_new, y_proba, y_cls, y_test):
    ax.imshow(image, cmap="gray")
    ax.set_title(f"Prev.: {class_names[pred]} ({proba[pred]:.0%})\nReal: {class_names[real]}",
                 color="green" if pred == real else "red", fontsize=10)

plt.tight_layout()
plt.show()

# %%
