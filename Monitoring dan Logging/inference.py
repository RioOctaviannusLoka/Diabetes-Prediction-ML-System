import requests
import json

url = "http://127.0.0.1:5005/invocations"
headers = {"Content-Type": "application/json"}

data = {
    "dataframe_split": {
        "columns": ["gender","age","hypertension","heart_disease","smoking_history","bmi","HbA1c_level","blood_glucose_level"],
        "data": [[-0.8306342455516472,1.0644312089993266,0.0,0.0,2.5948774102024665,2.0310446020919413,1.1354368929550194,1.9624547498792742]]
    }
}

response = requests.post(url, headers=headers, data=json.dumps(data))
print("Prediction:", response.json())