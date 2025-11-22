from onnxruntime.quantization import quantize_dynamic, QuantType
from pathlib import Path 
from typing import Union
import argparse
def quantize_onnx_model(
        onnx_model_path     : Union[str, Path],
        quantized_model_path: Union[str, Path],
        per_channel         : bool = False,
):  
    """
    Quantize an ONNX model to reduce its size and potentially improve inference speed.
    This function uses dynamic quantization, which quantizes weights to int8.
    Args:
        onnx_model_path (str or Path): Path to the input ONNX model file.
        quantized_model_path (str or Path): Path to save the quantized ONNX model
        per_channel (bool): Whether to use per-channel quantization. Default is False. 
        Per-channel quantization can improve model accuracy by allowing each output channel
            to have its own scale and zero-point, which better captures the distribution of weights.
            This is especially beneficial for complex models with many channels or varying value ranges.
            Use this option when:
            - The model is complex (e.g., deep convolutional networks).
            - You observe accuracy degradation with per-layer quantization.
    """
    quantize_dynamic(
        model_input=onnx_model_path,
        model_output=quantized_model_path,
        per_channel=per_channel,
        weight_type=QuantType.QUInt8,  # Use QInt8 for better compatibility
    )
    print(f"Quantized model saved to: {quantized_model_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantize an ONNX model.")
    parser.add_argument("input_model"  , type=str, help="Path to the input ONNX model file.")
    parser.add_argument("output_model" , type=str, help="Path to save the quantized ONNX model.")
    parser.add_argument("--per_channel", action="store_true", help="Use per-channel quantization.")
    args = parser.parse_args()
    quantize_onnx_model(args.input_model, args.output_model, args.per_channel)
    