#%%
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import matplotlib.pyplot as plt
import keras
import tensorflow as tf

# Report the detected device; TensorFlow falls back to the CPU when no GPU is found
gpus = tf.config.list_physical_devices('GPU')
print('Device:', 'GPU' if gpus else 'CPU')

#%%
housing = fetch_california_housing()
X_train_full, X_test, y_train_full, y_test = train_test_split(housing.data, housing.target, random_state=42)
X_train, X_valid, y_train, y_valid = train_test_split(X_train_full, y_train_full, random_state=42)

pd.DataFrame(X_train[:10], columns=housing.feature_names)
#%%

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_valid = scaler.transform(X_valid)
X_test = scaler.transform(X_test)

#%%
keras.utils.set_random_seed(42)  # resultados reproduzíveis
model = keras.models.Sequential([
    keras.Input(shape=X_train.shape[1:]),
    keras.layers.Dense(50, activation="relu"),
    keras.layers.Dense(1)
])

#%%
model.compile(
    loss="mean_squared_error", 
    optimizer="sgd",
    metrics=["mse"]
)

#%%
history = model.fit(
                    X_train, 
                    y_train, 
                    epochs=50, 
                    validation_data=(X_valid, y_valid)
                )

#%%
df = pd.DataFrame(history.history)
df.index = df.index + 1  # épocas a partir de 1

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(df.index - 0.5, df["mse"], label="mse")  # meia época para a esquerda
ax.plot(df.index, df["val_mse"], "--", label="val_mse")
ax.set_xlim(0, len(df))
ax.set_xlabel("Época")
ax.grid(True)
ax.legend()
plt.show()

#%%
X_new = X_test[:3]
y_pred = model.predict(X_new)
pd.DataFrame({"real": y_test[:3], "previsto": y_pred.ravel()}).round(3)

#%%
tr = model.evaluate(X_train, y_train, return_dict=True)
val = model.evaluate(X_valid, y_valid, return_dict=True)
test = model.evaluate(X_test, y_test, return_dict=True)
pd.DataFrame([tr, val, test],
             index=["Treino", "Validação", "Teste"])[["mse"]].round(3)
