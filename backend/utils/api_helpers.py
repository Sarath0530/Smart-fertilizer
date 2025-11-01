# backend/utils/api_helpers.py
# backend/utils/api_helpers.py
import os
import requests
from dotenv import load_dotenv

load_dotenv()

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "c48adb371fdd63cddd9a56241424459e")

def get_weather(lat, lon):
    try:
        url = "https://api.openweathermap.org/data/2.5/weather"
        params = {
            "lat": lat,
            "lon": lon,
            "appid": OPENWEATHER_API_KEY,
            "units": "metric"
        }
        resp = requests.get(url, params=params, timeout=8)
        resp.raise_for_status()
        data = resp.json()
        temp = data["main"]["temp"]
        humidity = data["main"]["humidity"]
        return float(temp), int(humidity)
    except Exception as e:
        print("get_weather error:", e)
        return None, None
