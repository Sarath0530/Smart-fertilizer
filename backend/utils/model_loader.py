# backend/utils/model_loader.py
import os
import pickle

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def load_models():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base, "models")
    clf_path = os.path.join(models_dir, "classifier.pkl")
    reg_path = os.path.join(models_dir, "regressor.pkl")
    scaler_path = os.path.join(models_dir, "scaler.pkl")

    if not os.path.exists(clf_path) or not os.path.exists(reg_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError("Model files not found in backend/models. Make sure classifier.pkl, regressor.pkl, scaler.pkl exist.")

    clf = load_pickle(clf_path)
    reg = load_pickle(reg_path)
    scaler = load_pickle(scaler_path)
    return clf, reg, scaler
