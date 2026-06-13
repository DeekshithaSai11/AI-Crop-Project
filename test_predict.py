from app import app

def run_test():
    client = app.test_client()
    data = {
        "N": "90",
        "P": "40",
        "K": "40",
        "temperature": "25",
        "humidity": "80",
        "ph": "6.5",
        "rainfall": "300",
    }
    resp = client.post("/predict_crop", data=data)
    print("Status:", resp.status_code)
    try:
        print("JSON:", resp.get_json())
    except Exception as e:
        print("Response text:", resp.data)

if __name__ == '__main__':
    run_test()
