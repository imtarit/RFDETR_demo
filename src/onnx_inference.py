import onnxruntime as ort
import numpy as np
from PIL import Image

# Load the ONNX model
session = ort.InferenceSession(r"weights/RFDETRMedium_dog/inference_model.onnx")

# Prepare input image
image = Image.open(r"inference/1433886-3724107326.jpg").convert("RGB")
image = image.resize((576, 576))  # Resize to model's input resolution
image_array = np.array(image).astype(np.float32) / 255.0

# Normalize
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])
image_array = (image_array - mean) / std

# Convert to NCHW format
image_array = np.transpose(image_array, (2, 0, 1))
image_array = np.expand_dims(image_array, axis=0)

# Run inference
image_array = image_array.astype(np.float32)
outputs = session.run(None, {"input": image_array})
boxes, labels = outputs

print(labels)