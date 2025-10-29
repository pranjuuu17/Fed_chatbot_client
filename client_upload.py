import requests

# ---------------- CONFIG ----------------
server_url = "https://scaldic-unexcised-darin.ngrok-free.dev/php1/upload1.php"
client_id = "client2"

# ---------------- FILE PATHS ----------------
weights_path = "client_client2_model.h5"
tokenizer_path = "client_client2_tokenizer.pkl"

# ---------------- UPLOAD ----------------
files = {
    "weights": open(weights_path, "rb"),
    "tokenizer": open(tokenizer_path, "rb"),
}

data = {
    "client_id": client_id
}

response = requests.post(server_url, files=files, data=data)

print("Server Response:", response.text)