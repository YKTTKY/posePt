import onnxruntime as ort
import cv2
import numpy as np

# Load model
session = ort.InferenceSession('yolo_model_weights/yolo11n-pose.onnx')

# Load image
frame = cv2.imread('vol/lwk-0013.jpg')
input_size = 640
scale = min(input_size / frame.shape[0], input_size / frame.shape[1])
new_shape = (int(frame.shape[1] * scale), int(frame.shape[0] * scale))
resized = cv2.resize(frame, new_shape)
input_img = np.zeros((input_size, input_size, 3), dtype=np.uint8)
input_img[(input_size - new_shape[1]) // 2:(input_size - new_shape[1]) // 2 + new_shape[1], (input_size - new_shape[0]) // 2:(input_size - new_shape[0]) // 2 + new_shape[0]] = resized
input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB) / 255.0
input_img = input_img.transpose(2, 0, 1)[np.newaxis, :, :, :].astype(np.float32)

# Inference
outputs = session.run(None, {session.get_inputs()[0].name: input_img})
output = outputs[0]  # [1, 56, 8400]

# Print shape and top detections for comparison
print("Output shape:", output.shape)
output = output[0].transpose(1, 0)  # [8400, 56]
conf = output[:, 4]
high_conf = np.where(conf > 0.25)[0]
print("Detections above 0.25 conf:", len(high_conf))
print("Top detection conf:", conf.max())