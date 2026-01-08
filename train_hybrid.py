import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score
import joblib
import os

# 1. LOAD DATA
if not os.path.exists("X_features.npy"):
    print("Error: X_features.npy not found. Run extract_features.py first!")
    exit()

X = np.load("X_features.npy")
y = np.load("y_labels.npy")

# Split data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. DEFINE MODELS
models = {
    "CNN + SOFTMAX": MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42),
    "CNN + SVM": SVC(kernel='linear', probability=True, random_state=42),
    "CNN + RANDOM FOREST": RandomForestClassifier(n_estimators=100, random_state=42),
    "CNN + DECISION TREE": DecisionTreeClassifier(random_state=42)
}

# 3. TRAIN AND EVALUATE
results = {}

print(f"[INFO] Training on {len(X_train)} samples...")

for name, clf in models.items():
    print(f"Processing {name}...")
    
    # Train the model
    clf.fit(X_train, y_train)
    
    # --- CALCULATE METRICS ---
    
    # 1. Train Accuracy
    train_acc = accuracy_score(y_train, clf.predict(X_train))
    
    # 2. Validation (Test) Accuracy
    val_acc = accuracy_score(y_test, clf.predict(X_test))
    
    # 3. F1 Score
    y_pred = clf.predict(X_test)
    f1 = f1_score(y_test, y_pred)
    
    # 4. AUC Score & Average Precision Score
    y_prob = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    avg_precision = average_precision_score(y_test, y_prob)
    
    # Store results in a dictionary format matching your image
    results[name] = [
        round(train_acc, 3),
        round(val_acc, 3),
        round(f1, 3),
        round(auc, 3),
        round(avg_precision, 3)
    ]
    
    # Save the model
    save_path = f"model_data/{name.lower().replace(' ', '_')}.pkl"
    joblib.dump(clf, save_path)

# 4. FORMAT AND DISPLAY TABLE
metrics_labels = [
    "TRAIN ACCURACY", 
    "VALIDATION ACCURACY", 
    "F1 SCORE", 
    "AUC SCORE", 
    "AVERAGE PRECISION SCORE"
]

# Create DataFrame
df = pd.DataFrame(results, index=metrics_labels)

print("\n" + "="*80)
print("                    FINAL PERFORMANCE COMPARISON")
print("="*80)
print(df)
print("="*80)