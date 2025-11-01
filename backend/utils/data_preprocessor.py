import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess_data(data_dict, scaler=None):
    """
    Convert incoming JSON data into numeric array for model.
    data_dict keys: N, P, K, temperature, humidity, ph, rainfall
    """
    try:
        N = float(data_dict.get("N", 0))
        P = float(data_dict.get("P", 0))
        K = float(data_dict.get("K", 0))
        temperature = float(data_dict.get("temperature", 25))
        humidity = float(data_dict.get("humidity", 60))
        ph = float(data_dict.get("ph", 6.5))
        rainfall = float(data_dict.get("rainfall", 100))
        arr = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        if scaler:
            arr = scaler.transform(arr)
        return arr
    except Exception as e:
        raise ValueError(f"Preprocessing failed: {e}")
