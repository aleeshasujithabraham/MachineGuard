
import numpy as np
import tensorflow as tf
import joblib

from data_generator import generate_dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

# Generate data
X, y = generate_dataset()

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Normalize the sensor values
scaler = StandardScaler()

scaler.fit(X_train.reshape(-1, 4))

def scale_data(data):
    shape = data.shape
    data = scaler.transform(data.reshape(-1, 4))
    return data.reshape(shape).astype(np.float32)

X_train = scale_data(X_train)
X_test = scale_data(X_test)

joblib.dump(scaler, "scaler.pkl")

# Create the LSTM model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(30, 4)),
    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(3, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train
model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# Evaluate
predictions = np.argmax(
    model.predict(X_test, verbose=0),
    axis=1
)

print("\nModel evaluation:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Normal", "Anomaly", "Failure risk"]
))

# Save the trained model
model.save("machine_lstm.keras")

print("\nModel saved successfully!")
