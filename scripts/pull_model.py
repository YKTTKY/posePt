from pathlib import Path
from ultralytics import YOLO, settings

current_dir = Path(__file__).parent
parent_directory = current_dir.parent
destination = parent_directory/"yolo_model_weights"

# Update the weights directory  
settings.update({"weights_dir": str(destination)})


model = YOLO(f"{destination}/yolo11n-pose.pt")
# Export to ONNX
success = model.export(format="onnx",   # Target format
                       imgsz=640,       # Input image size (default: 640; adjust if needed)
                       half=False,      # Use FP16 for smaller/faster model (GPU-only; set True if desired)
                       dynamic=False,   # Enable dynamic input shapes (e.g., varying batch/image sizes)
                       simplify=True,   # Simplify the ONNX graph for better performance/compatibility
                       opset=12,        # ONNX opset version (12 is stable; use 11-18 based on your runtime)
                       nms=False)       # Add end-to-end NMS (experimental; set True for post-processed outputs, but test compatibility)

print(f"Exported model to: {success}")
