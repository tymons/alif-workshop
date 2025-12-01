from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import operator
import torch
import numpy as np
import ai_edge_torch

from ai_edge_torch.quantize.pt2e_quantizer import PT2EQuantizer, get_symmetric_quantization_config
from ai_edge_torch.quantize.pt2e_quantizer_utils import QuantizationConfig
from ai_edge_torch.quantize.quant_config import QuantConfig
from torch.ao.quantization import move_exported_model_to_eval
from torch.ao.quantization.quantize_pt2e import convert_pt2e, prepare_pt2e
from torch.fx import GraphModule
from torch.nn.utils import prune

def _as_dataloader(
    data: torch.Tensor | torch.utils.data.Dataset | torch.utils.data.DataLoader,
    batch_size: int = 8,
) -> torch.utils.data.DataLoader:
    """Torch DataLoader util generator.

    Args:
        data: data to be converted
        batch_size: batchsize for tensors. Defaults to 8.

    Raises:
        ValueError: if data is not supported

    Returns:
        dataloader
    """
    if isinstance(data, torch.utils.data.DataLoader):
        return data
    if isinstance(data, torch.utils.data.Dataset):
        return torch.utils.data.DataLoader(data, batch_size=batch_size)
    if isinstance(data, torch.Tensor):
        dataset = torch.utils.data.TensorDataset(data, torch.zeros(size=(data.shape[0],)))
        return torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    raise ValueError("Calibration dataset format not supported! Use torch.Tensor, torch.utils.data.Dataset, or torch.utils.data.DataLoader.")


def convert2tflite(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    quantize: bool = False,
    qcalibration_data: torch.Tensor | torch.utils.data.DataLoader | torch.utils.data.Dataset | None = None,
    qcalibration_batch_size: int = 8,
) -> tuple[ai_edge_torch.model.TfLiteModel, tuple[float, int] | None]:
    """Model converter function.

    This function converts a PyTorch model to a TFLite model using the AI Edge Torch library.
    Once the model is converted, it is ready for inference with the TFLite runtime.

    Args:
        model: PyTorch model to convert.
        sample_input: Sample input tensor for the model conversion. It should be in batched format with just one sample: (1, ...)
        quantize: Whether to quantize to int8 the model or not.
        qcalibration_data: Calibration dataset for quantization.
        qcalibration_batch_size: batch size used when qcalibration_data is Dataset or Tensor.

    Raises:
        ValueError: If the model is in training mode or quantization is enabled without calibration data.

    Returns:
        Converted TFLite model.
    """
    if sample_input.shape[0] != 1:
        raise ValueError("Sample input should be constructed from only one sample!")

    if model.training:
        raise ValueError("Model must be in evaluation mode for conversion.")

    quant_config = None
    quant_info = None
    if quantize:
        if qcalibration_data is None:
            raise ValueError("Calibration dataset is required for quantization.")

        data_loader = _as_dataloader(qcalibration_data, batch_size=qcalibration_batch_size)
        model, quant_config = quantize_model(model, qtype="static", sample_input=(sample_input,), calibration_dataloader=data_loader)
        quant_info = get_quantization_scale_and_zero_point(model, "input")

    litert_model = ai_edge_torch.convert(model, (sample_input,), quant_config=quant_config)

    return litert_model, quant_info

def export(model: ai_edge_torch.model.TfLiteModel, model_name: str, output_path: Path) -> Path:
    """Export TFLite model to disk.

    Args:
        model: TFLite model to export.
        model_name: Name of the model.
        output_path: Output path to save the TFLite model.
        metadata: Metadata for the TFLite model.

    Returns:
        Path to the exported TFLite model.
    """
    model_name = f"{model_name}.tflite"
    model_path = output_path / model_name

    model.export(model_path)

    return model_path

def convert_tensor_to_c(tensor: torch.Tensor, output_path: Path, var_name: str = "data") -> None:
    """Convert a PyTorch tensor to a C-compatible int8 array and writes it to a header file.

    This function takes a PyTorch tensor, detaches it, converts it to a NumPy array, flattens it,
    and serializes it as bytes. It then generates a C header file containing the data as a
    const int8_t array with 16-byte alignment (optimized for Ethos-U55 / Helium). The header
    includes metadata such as the original tensor shape, data type, and platform information.
    A header guard is used to prevent multiple inclusions, and stdint.h is included for int8_t.

    Notes:
        - The output is tailored for little-endian platforms like Alif Ensemble E7.
        - The array is written in hexadecimal format, with line breaks every 16 bytes for readability.
        - The length of the data is also stored as a const uint32_t variable.

    Args:
        tensor: The input PyTorch tensor to be converted. It should be a tensor
            that can be converted to int8 values.
        output_path: The file path where the generated C header file will be written.
        var_name: The name of the variable in the C header file. Defaults to "data".

    Return:
        This function does not return any value; it writes directly to the specified file.
    """
    if tensor.dtype == torch.qint8:
        np_array = tensor.int_repr().detach().numpy().flatten()
        c_dtype = "int8_t"
        dtype_desc = "int8 (Signed, Quantized)"
    elif tensor.dtype == torch.int8:
        np_array = tensor.detach().numpy().flatten()
        c_dtype = "int8_t"
        dtype_desc = "int8 (Signed)"
    elif tensor.dtype in (torch.float32, torch.float64):
        np_array = tensor.detach().numpy().astype(np.float32).flatten()
        c_dtype = "float"
        dtype_desc = "float32"
    else:
        raise ValueError(f"Unsupported tensor dtype: {tensor.dtype}. Expected int8, qint8, float32, or float64.")

    byte_data = np_array.tobytes()

    with output_path.open("w") as f:
        header_guard = var_name.upper() + "_H"
        f.write(f"#ifndef {header_guard}\n")
        f.write(f"#define {header_guard}\n\n")
        f.write("#include <stdint.h>\n\n")

        f.write("// Platform: Alif Ensemble E7 (Little Endian)\n")
        f.write(f"// Original Shape: {tuple(tensor.shape)}\n")
        f.write(f"// Dtype: {dtype_desc}\n\n")

        # Write array with alignment attribute
        f.write(f"const {c_dtype} {var_name}[] = {{\n    ")

        # Format data appropriately
        if c_dtype == "int8_t":
            # Hex format for int8
            hex_values = [f"0x{b:02x}" for b in byte_data]
            for i, hex_val in enumerate(hex_values):
                f.write(hex_val)
                if i < len(hex_values) - 1:
                    f.write(", ")
                if (i + 1) % 16 == 0:
                    f.write("\n    ")
        else:
            # Decimal format for float
            for i, val in enumerate(np_array):
                f.write(f"{val:.8f}f")
                if i < len(np_array) - 1:
                    f.write(", ")
                if (i + 1) % 16 == 0:
                    f.write("\n    ")

        f.write("\n};\n\n")
        f.write(f"const uint32_t {var_name}_len = {len(np_array)};\n")
        f.write(f"#endif // {header_guard}\n")


def export_to_tflm(model_name: str, input_tflite_path: str, output_header_path: str) -> None:
    """Convert a TFLite model to a C array that can be used in TFLM applications. Afterwards the C array is stored in a header file.

    Usally the Unix command "xxd -i" is used to convert a TFLite model to a C array that can be used in TFLM applications.
    This functions does the same in Python.
    In addition, an include guard is added and the C array is named according to the specified model name.

    Args:
        model_name: Name of the generated C array
        input_tflite_path: Path to TFlite model
        output_header_path: Path to generated header file
    """
    with open(input_tflite_path, "rb") as tflite_file:
        tflite_content = tflite_file.read()

    # To get same format as "xxd -i"
    tflite_len = len(tflite_content)
    hex_list = [", ".join([f"0x{byte:02x}" for byte in tflite_content[i : i + HEX_PER_ROW]]) for i in range(0, tflite_len, HEX_PER_ROW)]
    hex_array = ",\n  ".join(hex_list)

    # Store the converted model as C array with include guard to specified header file
    with open(output_header_path, "w") as header_file:
        header_file.write(PRAGMA_ONCE)
        header_file.write(f"const unsigned char {model_name}[] __attribute__((aligned(16))) = {{ \n  ")
        header_file.write(f"{hex_array}\n")
        header_file.write("};\n")
        header_file.write(f"const unsigned int {model_name}_len = {tflite_len};")


def _get_aiedgetorch_symmetric_quantization_config(dynamic: bool = False, per_channel: bool = False) -> QuantizationConfig:
    """The AI Edge Torch quantization configuration getter method.

    Args:
        dynamic: If True, dynamic quantization will be used. Defaults to False.
        per_channel: If True, per channel quantization will be used. Defaults to False.

    Returns:
        Basic AI Edge Torch quantization configuration.
    """
    return get_symmetric_quantization_config(is_qat=False, is_dynamic=dynamic, is_per_channel=per_channel)


def quantize_model(
    model: torch.nn.Module,
    qtype: str,
    sample_input: tuple[torch.Tensor],
    calibration_dataloader: torch.utils.data.DataLoader[Any] | None = None,
) -> tuple[GraphModule, QuantConfig]:
    """Quantize the model using PT2E quantization, per channel static or dynamic.

    Use static quantization whenever possible as it is more performant. Dynamic is recommended
    only for testing purposes.We use per channel quantization for more accuracy.

    Static calibration parameters can be found with:
    print(dir(q_config.pt2e_quantizer.global_config.fixed_qparams))

    Args:
        model: PyTorch model to quantize.
        qtype: static or dynamic quantization.
        sample_input: Sample input tensor for the model conversion.
        calibration_dataloader: (Optional) DataLoader with calibration data for static quantization.

    Raises:
        ValueError: if invalid qmode is provided, or no data loader for static quant.
    Returns:
        Tuple of Quantized PyTorch GraphModule and Quantization configuration.
    """
    print("Quantizing model using dynamic PT2E quantization with per channel quantization.")
    if qtype == "dynamic":
        is_dynamic = True
    elif qtype == "static":
        is_dynamic = False
    else:
        raise ValueError("only dynamic or static quantization is supported")
    quantizer = PT2EQuantizer().set_global(_get_aiedgetorch_symmetric_quantization_config(per_channel=True, dynamic=is_dynamic))

    model2convert: GraphModule = torch.export.export_for_training(model, sample_input).module()
    model2convert = prepare_pt2e(model2convert, quantizer)
    if is_dynamic:
        # run the model with sample input data to ensure that internal observers are populated with correct values
        model2convert(*sample_input)
    else:
        print("Running calibration data through the model to calculate zero point and scale")
        if calibration_dataloader is None:
            raise ValueError("dataloader must be provided for static quantization")

        for batch_idx, batch_data in enumerate(calibration_dataloader):
            model2convert(batch_data[0])

    converted_model = convert_pt2e(model2convert, fold_quantize=False)
    converted_model = move_exported_model_to_eval(converted_model)
    return converted_model, QuantConfig(pt2e_quantizer=quantizer)


def get_quantization_scale_and_zero_point(qmodel: torch.fx.GraphModule, layer: str) -> tuple[float, int]:
    """Retrieves the quantization scale and zero point for the specified layer in a quantized model.

    This function searches the graph of a quantized PyTorch FX GraphModule to find the
    quantization parameters (scale and zero point) for either the input or output layer.
    For the input layer, it locates the first occurrence of a quantize_per_tensor operation.
    For the output layer, it locates the last occurrence.

    Args:
        qmodel: The quantized PyTorch FX GraphModule containing the model graph.
        layer: The layer type to retrieve quantization parameters for. Must be either "input" or "output".

    Returns:
        A tuple containing the quantization scale (float) and zero point (int).

    Raises:
        ValueError: If the layer type is not "input" or "output".
        AttributeError: If no quantization node is found in the graph.
    """
    node = None
    if layer == "input":
        for _node_id, node in enumerate(qmodel.graph.nodes):
            if node.op == "call_function" and node.target == torch.ops.quantized_decomposed.quantize_per_tensor.default:
                break
    elif layer == "output":
        op_count = len(list(qmodel.graph.nodes))
        for _node_id, node in enumerate(list(qmodel.graph.nodes)[::-1]):
            if node.op == "call_function" and node.target == torch.ops.quantized_decomposed.quantize_per_tensor.default:
                _node_id = op_count - _node_id - 1
                break
    else:
        raise ValueError("invalid layer type, use input or output")
    if not node:
        raise AttributeError("quantization values not found")

    print(f"{layer} quantization")
    print(f"node_id: {_node_id}. op: {node.op}, target: {node.target}, args: {node.args}")
    print(f"{layer} scale: {node.args[1]}, zero point: {node.args[2]}, qmin/qmax: {node.args[3]}/{node.args[4]}")
    return (node.args[1], node.args[2])

_SUPPORTED_PRUNING_LAYERS = [
    torch.nn.Conv2d,
    torch.nn.Conv1d,
    torch.nn.Linear,
]


def _get_prunable_config(model: torch.nn.Module, param_name: Literal["weight", "bias"] = "weight") -> list[tuple[torch.nn.Module, str]]:
    """Get the prunable configuration for the model.

    Args:
        model: Model for which config should be created.
        param_name: Parameter name to prune. Defaults to "weight".

    Returns:
        List of prunable torch modules
    """
    parameters_to_prune: list[tuple[torch.nn.Module, str]] = []

    for name, _ in model.named_parameters():
        if name.endswith(param_name):
            base_module_name = name.rsplit(".", 1)[0]
            block: torch.nn.Module = operator.attrgetter(base_module_name)(model)
            if any(isinstance(block, layer) for layer in _SUPPORTED_PRUNING_LAYERS):
                parameters_to_prune.append((block, param_name))
            else:
                _logger.warning(f"Pruning config will skip layer {block.__class__.__name__}")

    return parameters_to_prune


def prune_global_unstructured(model: torch.nn.Module, ratio: float = 0.2, param_name: Literal["weight", "bias"] = "weight") -> torch.nn.Module:
    """Prun method for torch module.

    This method will prune model's weights only.

    Args:
        model: Model to prune.
        ratio: Pruning ratio.
        param_name: Parameter name to prune.

    Returns:
        torch.nn.Module: Pruned model
    """
    # Ensure model is in contiguous format for pruning (channels_last breaks view ops)
    original_format = next(model.parameters()).is_contiguous(memory_format=torch.channels_last)
    if original_format:
        _logger.debug("Converting model from channels_last to contiguous for pruning")
        model = model.to(memory_format=torch.contiguous_format)

    # Get all the parameters to prune from the model
    parameters_to_prune = _get_prunable_config(model, param_name)
    
    # Prune the model
    prune.global_unstructured(parameters_to_prune, pruning_method=prune.L1Unstructured, amount=ratio)

    # Remove (permanently store) the pruned parameters
    for block, _ in parameters_to_prune:
        prune.remove(block, param_name)

    # Restore channels_last if it was set originally
    if original_format:
        _logger.debug("Restoring channels_last memory format after pruning")
        model = model.to(memory_format=torch.channels_last)

    return model

def convert_nchw2nhwc(model: torch.nn.Module) -> torch.nn.Module:
    """Switch channels from first position to last both for input and output.

    Args:
        model: model to be converted

    Returns:
        converter model
    """
    # return ai_edge_torch.to_channel_last_io(model, args=[0], outputs=[0])
    return ai_edge_torch.to_channel_last_io(model, args=[0])

