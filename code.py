
"""
Photoplethysmography (PPG) Based Detection of Social Stress
Simplified Python script inspired by the methodology in the paper.
"""

import numpy as np
import scipy.io as sio
from scipy.signal import welch
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score

# ---------------------------
# Feature Extraction Functions
# ---------------------------

def extract_features(signal, fs=100):
    """Extract simple statistical and frequency-domain features from a PPG signal."""
    features = {}
    features["mean"] = np.mean(signal)
    features["std"] = np.std(signal)
    features["var"] = np.var(signal)
    features["skew"] = np.mean((signal - np.mean(signal))**3) / (np.std(signal)**3 + 1e-6)
    features["kurtosis"] = np.mean((signal - np.mean(signal))**4) / (np.std(signal)**4 + 1e-6)
    features["max"] = np.max(signal)
    features["min"] = np.min(signal)

    # Frequency features using Welch’s method
    f, Pxx = welch(signal, fs=fs, nperseg=256)
    features["mean_freq"] = np.mean(f)
    features["median_freq"] = f[np.argsort(Pxx)[len(Pxx)//2]]

    return np.array(list(features.values()))

# ---------------------------
# Example Training
# ---------------------------

def main():
    # Load dataset (replace with your actual .mat or .txt file)
    # Example: mat_data = sio.loadmat("ppg_sample.mat")
    # signal = mat_data["ppg"][0]
    
    # Fake dataset for demonstration
    np.random.seed(42)
    normal_signals = [np.sin(np.linspace(0, 10, 1000)) + 0.05*np.random.randn(1000) for _ in range(50)]
    stress_signals = [np.sin(np.linspace(0, 10, 1000)) + 0.5*np.random.randn(1000) for _ in range(50)]

    X = []
    y = []

    for sig in normal_signals:
        X.append(extract_features(sig))
        y.append(0)  # 0 = normal

    for sig in stress_signals:
        X.append(extract_features(sig))
        y.append(1)  # 1 = stress

    X = np.array(X)
    y = np.array(y)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Classifier (Bagged Trees)
    clf = BaggingClassifier(base_estimator=DecisionTreeClassifier(), n_estimators=50, random_state=42)
    scores = cross_val_score(clf, X_train, y_train, cv=10)
    print(f"Cross-validation accuracy: {scores.mean()*100:.2f}%")

    # Final fit
    clf.fit(X_train, y_train)
    print(f"Test accuracy: {clf.score(X_test, y_test)*100:.2f}%")

if __name__ == "__main__":
    main()
