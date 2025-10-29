import os
import subprocess
import numpy as np
import tensorflow as tf

# Global model builder (same as in client.py)
def build_model(input_dim=20, num_classes=5):
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation="relu", input_shape=(input_dim,)),
        tf.keras.layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

# Aggregate client weights by averaging
def aggregate_weights(weight_files, global_model):
    weights = []
    for wf in weight_files:
        model = build_model()
        model.load_weights(wf)
        weights.append(model.get_weights())

    # Average weights
    new_weights = []
    for weights_list_tuple in zip(*weights):
        new_weights.append(np.mean(weights_list_tuple, axis=0))

    global_model.set_weights(new_weights)
    return global_model


def run_round(round_num, num_clients=2, epochs=2, batch_size=4):
    print(f"\n=== Round {round_num} ===")

    weight_files = []

    # Run each client as subprocess
    for cid in range(1, num_clients + 1):
        print(f"\n--- Running client {cid} ---")
        subprocess.check_call([
            "python",
            "simulate/client.py",   # ✅ path fixed (client.py is inside simulate folder)
            "--client_id", str(cid),
            "--epochs", str(epochs),
            "--batch_size", str(batch_size)
        ])

        weight_files.append(f"client_{cid}_weights.h5")

    # Aggregate into global model
    global_model = build_model()
    global_model = aggregate_weights(weight_files, global_model)

    # Save global model weights
    global_model.save_weights("global_model_weights.h5")
    print("Global model updated and saved as global_model_weights.h5")


if __name__ == "__main__":
    # Run 3 federated rounds for demo
    for r in range(1, 4):
        run_round(r)
