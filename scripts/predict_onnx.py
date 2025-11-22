import cv2  
import numpy as np  
  
# Load and run inference  
net = cv2.dnn.readNetFromONNX("yolo_model_weights/yolo11n-pose.onnx")  
img = cv2.imread("vol/ig-008.jpg")  # Load an image
original_img = img.copy()  
blob = cv2.dnn.blobFromImage(img, 1/255.0, (640, 640), swapRB=True, crop=False)  
net.setInput(blob)  
outputs = net.forward()  # Shape: (1, 56, 8400)  
  
# Transpose to (1, 8400, 56) for easier processing  
outputs = outputs.transpose(0, 2, 1)  
  
# Apply confidence threshold  
conf_threshold = 0.25  
  
for detection in outputs[0]:  # Iterate over 8400 detections  
    # Extract box, confidence, class  
    box = detection[:4]  # xywh format  
    confidence = detection[4]  
    class_id = int(detection[5])  
      
    if confidence < conf_threshold:  
        continue  
      
    # Extract keypoints (remaining 50 values = 17 keypoints * 3 - 1)  
    # The raw output needs decoding - it's not directly (x, y, visibility)  
    kpts_raw = detection[6:]  # 50 values  
      
    # For YOLO pose, keypoints need to be decoded from grid coordinates  
    # This is a simplified version - full decoding is more complex  
    # Reshape to (17, 3) by padding or using only first 51 values  
    # Actually, the output is 50 values which represents encoded keypoints  
      
    # Better approach: just use the first 34 values for 17 (x,y) pairs  
    kpts_xy = kpts_raw[:34].reshape(17, 2)  # Just x, y coordinates  
      
    # Convert box from xywh to xyxy and scale to original image  
    h, w = original_img.shape[:2]  
    x_center, y_center, width, height = box  
    x1 = int((x_center - width/2) * w / 640)  
    y1 = int((y_center - height/2) * h / 640)  
    x2 = int((x_center + width/2) * w / 640)  
    y2 = int((y_center + height/2) * h / 640)  
      
    # Draw bounding box  
    cv2.rectangle(original_img, (x1, y1), (x2, y2), (0, 255, 0), 2)  
      
    # Draw keypoints (note: these are still in encoded format and need proper decoding)  
    for i, (kx, ky) in enumerate(kpts_xy):  
        # Scale keypoint coordinates to original image  
        px = int(kx * w / 640)  
        py = int(ky * h / 640)  
        cv2.circle(original_img, (px, py), 3, (0, 0, 255), -1)  
    # Draw skeleton connections (example for COCO)
    skeleton = [  
        (0, 1), (1, 2), (2, 3), (3, 4),      # Right arm  
        (0, 5), (5, 6), (6, 7), (7, 8),      # Left arm  
        (0, 9), (9, 10), (10, 11),           # Right leg  
        (0, 12), (12, 13), (13, 14)          # Left leg  
    ]
    for pt1, pt2 in skeleton:  
        if pt1 < len(kpts_xy) and pt2 < len(kpts_xy):  
            x1, y1 = int(kpts_xy[pt1][0] * w / 640), int(kpts_xy[pt1][1] * h / 640)  
            x2, y2 = int(kpts_xy[pt2][0] * w / 640), int(kpts_xy[pt2][1] * h / 640)  
            cv2.line(original_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
  
cv2.imshow("Pose", original_img)  
cv2.waitKey(0)