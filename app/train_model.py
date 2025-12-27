import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import tensorflow as tf
from tensorflow.keras import layers, models
import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "teen_phone_addiction_dataset.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data():
    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())

    # Features that match your logic (screen time, social, gaming, education, checks, night use)
    feature_cols = [
        "Daily_Usage_Hours",      # total daily screen time
        "Time_on_Social_Media",   # social media / entertainment
        "Time_on_Gaming",         # gaming
        "Time_on_Education",      # productive time
        "Phone_Checks_Per_Day",   # unlock count
        "Screen_Time_Before_Bed"  # night-time usage
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]
    print("Using features:", feature_cols)

    X = df[feature_cols].fillna(0).values

    # 1–10 addiction level → 3 classes (0=Low,1=Medium,2=High)
    addiction_raw = df["Addiction_Level"].fillna(0).values

    low_thr = 4.0
    high_thr = 7.0
    y = np.zeros_like(addiction_raw, dtype=int)
    y[(addiction_raw >= low_thr) & (addiction_raw < high_thr)] = 1
    y[addiction_raw >= high_thr] = 2

    print(f"Cut-offs: Low < {low_thr}, Medium [{low_thr},{high_thr}), High ≥ {high_thr}")
    print("Label distribution [Low, Med, High]:", np.bincount(y))
    print("Classes:", np.unique(y))

    return X, y

def build_model(input_dim, num_classes):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    print("Loading data...")
    X, y = load_data()

    print("Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    num_classes = len(np.unique(y))
    print(f"Training model with {num_classes} classes...")
    model = build_model(X_train.shape[1], num_classes)

    # Handle possible class imbalance with simple weights
    class_counts = np.bincount(y_train)
    total = class_counts.sum()
    class_weight = {i: float(total / (len(class_counts) * class_counts[i]))
                    for i in range(len(class_counts))}
    print("Class weights:", class_weight)

    print("Training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=60,
        batch_size=32,
        class_weight=class_weight,
        verbose=1
    )

    print("Evaluating...")
    y_pred = np.argmax(model.predict(X_test), axis=1)
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    print("Saving model and scaler...")
    model.save(os.path.join(MODEL_DIR, "addiction_model.h5"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    print("✅ Model training complete. Saved to 'model/'.")

if __name__ == "__main__":
    main()
