import argparse
import numpy as np
import pandas as pd
import os
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# -------- Parse command line arguments --------
parser = argparse.ArgumentParser()
parser.add_argument("--client_id", type=str, required=True, help="Unique client identifier")
parser.add_argument("--csv_file", type=str, required=True, help="Path to CSV file")
parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
parser.add_argument("--batch_size", type=int, default=32, help="Training batch size")
args = parser.parse_args()

client_id = args.client_id
csv_file = args.csv_file
epochs = args.epochs
batch_size = args.batch_size

# -------- Model Hyperparameters (MUST MATCH AGGREGATOR!) --------
VOCAB_SIZE = 5000
EMBEDDING_DIM = 50
LSTM_UNITS = 64
MAX_LEN = 128

# -------- Load dataset --------
csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", csv_file)
if not os.path.exists(csv_path):
    # Try current directory if parent doesn't work
    csv_path = csv_file
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_file} not found!")

data = pd.read_csv(csv_path)
print("\n" + "="*60)
print(f"📊 CSV Loaded Successfully for Client {client_id}")
print("="*60)
print(data.head())
print(f"\nDataset size: {len(data)} samples")

# -------- Preprocess text data --------
X = data['question'].values
y = data['answer'].values

# -------- Encode answers (labels) --------
label_encoder = LabelEncoder()
y_enc = label_encoder.fit_transform(y)
NUM_CLASSES = len(label_encoder.classes_)

print(f"\n📝 Found {NUM_CLASSES} unique answer classes")

# Save label encoder
label_encoder_file = f"client_{client_id}_label_encoder.pkl"
with open(label_encoder_file, "wb") as f:
    pickle.dump(label_encoder, f)
print(f"✅ Label encoder saved: {label_encoder_file}")

# -------- Tokenize questions --------
tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(X)

# Convert text to sequences
X_seq = tokenizer.texts_to_sequences(X)
X_pad = pad_sequences(X_seq, maxlen=MAX_LEN, padding='post', truncating='post')

print(f"\n🔤 Tokenization complete")
print(f"   Vocabulary size: {min(len(tokenizer.word_index) + 1, VOCAB_SIZE)}")
print(f"   Sequence length: {MAX_LEN}")

# Save tokenizer
tokenizer_file = f"client_{client_id}_tokenizer.pkl"
with open(tokenizer_file, "wb") as f:
    pickle.dump(tokenizer, f)
print(f"✅ Tokenizer saved: {tokenizer_file}")

# -------- Split data --------
X_train, X_val, y_train, y_val = train_test_split(
    X_pad, y_enc, test_size=0.2, random_state=42
)

print(f"\n📊 Data split:")
print(f"   Training samples: {len(X_train)}")
print(f"   Validation samples: {len(X_val)}")
print(f"   Batch size: {batch_size}")

# -------- Build Keras LSTM Model --------
def build_model(vocab_size, max_len, num_classes):
    """Builds a Keras LSTM model (MUST MATCH AGGREGATOR!)"""
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(
            input_dim=vocab_size, 
            output_dim=EMBEDDING_DIM, 
            input_length=max_len
        ),
        tf.keras.layers.LSTM(LSTM_UNITS),
        tf.keras.layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer="adam", 
        loss="sparse_categorical_crossentropy", 
        metrics=["accuracy"]
    )
    return model

print(f"\n🏗  Building LSTM model...")
model = build_model(VOCAB_SIZE, MAX_LEN, NUM_CLASSES)
model.summary()

# -------- Train model --------
print(f"\n🚀 Training model for {epochs} epochs...")
print("="*60)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=epochs,
    batch_size=batch_size,
    verbose=1
)

# -------- Training Summary --------
print("\n" + "="*60)
print(f"📈 Training Summary for Client {client_id}")
print("="*60)
print(f"Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"Final Training Loss: {history.history['loss'][-1]:.4f}")
print(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
print(f"Final Validation Loss: {history.history['val_loss'][-1]:.4f}")

# -------- Save model weights (HDF5 format) --------
weights_file = f"client_{client_id}.weights.h5"

# Remove old file if exists
if os.path.exists(weights_file):
    os.remove(weights_file)

# Save weights in HDF5 format (NOT pickle!)
model.save_weights(weights_file)

# Verify file was saved correctly
if os.path.exists(weights_file):
    file_size = os.path.getsize(weights_file)
    if file_size > 0:
        print(f"\n✅ Model weights saved: {weights_file}")
        print(f"   File size: {file_size / 1024:.2f} KB")
        
        # Verify the file can be loaded
        test_model = build_model(VOCAB_SIZE, MAX_LEN, NUM_CLASSES)
        test_model.build(input_shape=(None, MAX_LEN))
        try:
            test_model.load_weights(weights_file)
            print(f"✅ Verified: Weights file is valid HDF5 format")
        except Exception as e:
            print(f"❌ ERROR: Could not load saved weights: {e}")
    else:
        print(f"❌ ERROR: Weights file is empty!")
else:
    print(f"❌ ERROR: Failed to save weights file!")

# -------- Optional: Save full model --------
full_model_file = f"client_{client_id}_model.h5"
model.save(full_model_file)
print(f"✅ Full model saved: {full_model_file}")

print("\n" + "="*60)
print(f"🎉 Client {client_id} training complete!")
print("="*60)