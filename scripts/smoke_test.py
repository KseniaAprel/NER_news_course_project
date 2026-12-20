import json
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"

def request(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + path, data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="GET" if data is None else "POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()

status, health = request("/health")
assert status == 200, health
print("health:", health)

status, prediction = request("/predict", {"text": "Сергей Лавров посетил Москву."})
assert status == 200, prediction
print("predict:", prediction)

status, error = request("/predict", {"text": " "})
assert status in (422, 413), error
print("invalid request:", status, error)
