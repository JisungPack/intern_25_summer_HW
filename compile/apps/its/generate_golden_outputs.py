import tensorflow as tf
import numpy as np
import math

# --- Configuration ---
TFLITE_MODEL_PATH = "kws_model.tflite"

# --- Helper Functions ---
def format_c_declaration(name, arr, dtype="int8_t"):
    """Formats a C header declaration for a multi-dimensional array."""
    c_str = f"extern const {dtype} {name}"
    for dim in arr.shape:
        c_str += f"[{dim}]"
    c_str += ";\n"
    return c_str

def format_c_definition(name, arr, dtype="int8_t"):
    """Formats a C source definition for a multi-dimensional array."""
    c_str = f"const {dtype} {name}"
    for dim in arr.shape:
        c_str += f"[{dim}]"
    c_str += " = "

    def format_recursive(sub_array, indent_level):
        indent = "  " * indent_level
        if sub_array.ndim == 1:
            # Innermost dimension, print on one line
            return indent + "{ " + ", ".join(map(str, sub_array)) + " }"
        
        # For higher dimensions, use nested braces and newlines
        lines = []
        for item in sub_array:
            lines.append(format_recursive(item, indent_level + 1))
        
        return indent + "{\n" + ",\n".join(lines) + "\n" + indent + "}"

    c_str += format_recursive(arr, 0)
    c_str += ";\n"
    return c_str

# --- Main Script ---
def main():
    # Load the TFLite model
    interpreter = tf.lite.Interpreter(
        model_path=TFLITE_MODEL_PATH,
        experimental_preserve_all_tensors=True
    )
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    tensor_details = interpreter.get_tensor_details()
    
    # --- Use the EXACT same input data as the C code ---
    conv2d1_input_flat = np.array([
        31, 80, 90, 88, 77, 86, 77, 86, 78, 83, 33, 82, 88, 87, 77, 85, 
        76, 85, 81, 84, 39, 83, 87, 85, 78, 86, 80, 85, 79, 85, 35, 81, 
        85, 87, 79, 85, 79, 85, 78, 83, 39, 83, 88, 89, 77, 84, 79, 86, 
        79, 87, 40, 81, 87, 87, 78, 84, 76, 86, 80, 86, 40, 81, 84, 86, 
        75, 82, 78, 86, 81, 85, 41, 82, 85, 86, 76, 82, 78, 82, 80, 84, 
        39, 83, 83, 87, 76, 83, 77, 83, 80, 85, 37, 80, 82, 87, 79, 86, 
        80, 85, 80, 84, 37, 78, 84, 86, 79, 85, 78, 86, 81, 84, 40, 81, 
        85, 86, 78, 86, 78, 86, 81, 84, 39, 80, 85, 85, 76, 84, 77, 86, 
        81, 84, 43, 83, 85, 85, 80, 85, 77, 86, 82, 82, 43, 84, 85, 85, 
        79, 84, 76, 86, 83, 82, 42, 82, 84, 86, 79, 82, 75, 86, 82, 83, 
        40, 81, 85, 87, 81, 82, 75, 87, 82, 81, 41, 82, 83, 84, 80, 84, 
        74, 84, 78, 81, 41, 85, 84, 86, 80, 83, 76, 83, 81, 81, 41, 84, 
        82, 84, 78, 84, 77, 82, 78, 82, 39, 81, 83, 83, 77, 86, 76, 83, 
        81, 84, 39, 82, 85, 85, 79, 86, 75, 85, 81, 83, 42, 84, 85, 84, 
        80, 84, 76, 87, 82, 84, 38, 81, 82, 82, 79, 83, 76, 86, 81, 84, 
        38, 84, 83, 85, 80, 84, 76, 85, 82, 83, 38, 82, 85, 85, 79, 84, 
        77, 85, 80, 81, 88, 93, 86, 70, 85, 86, 79, 81, 81, 83, 97, 95, 
        83, 69, 88, 85, 79, 81, 80, 83, 99, 94, 83, 70, 88, 86, 81, 81, 
        81, 82, 100, 93, 83, 71, 88, 87, 82, 79, 82, 82, 100, 93, 82, 70, 
        89, 87, 81, 80, 81, 83, 99, 94, 82, 70, 90, 87, 79, 82, 81, 82, 
        101, 94, 82, 71, 88, 86, 80, 81, 81, 82, 99, 96, 82, 70, 88, 85, 
        79, 81, 82, 82, 100, 96, 81, 71, 88, 83, 81, 82, 81, 81, 100, 96, 
        83, 72, 87, 82, 80, 84, 80, 80, 94, 95, 84, 76, 86, 83, 79, 82, 
        81, 82, 93, 96, 84, 74, 86, 84, 79, 82, 82, 82, 95, 96, 84, 76, 
        84, 84, 78, 81, 84, 81, 89, 96, 81, 79, 85, 86, 81, 80, 82, 81, 
        81, 96, 81, 78, 86, 87, 80, 81, 84, 80, 80, 97, 82, 81, 84, 86, 
        78, 80, 85, 81, 77, 94, 83, 81, 84, 89, 77, 82, 83, 82, 74, 93, 
        83, 79, 81, 89, 79, 83, 82, 83, 70, 92, 80, 78, 83, 89, 79, 81, 
        81, 82, 70, 92, 79, 76, 81, 89, 79, 83, 84, 83, 61, 89, 78, 75, 
        79, 86, 78, 81, 82, 83, 58, 89, 78, 75, 79, 86, 78, 81, 81, 82, 
        56, 89, 79, 75, 78, 87, 80, 83, 81, 82
    ], dtype=np.int8)
    
    input_data = conv2d1_input_flat.reshape(input_details['shape'])
    interpreter.set_tensor(input_details['index'], input_data)
    interpreter.invoke()

    # --- Auto-detect constant tensor indices ---
    expected_sizes = { 'L0_weights': 2560, 'L0_bias': 64 }
    const_tensors = {i: interpreter.get_tensor(i) for i, d in enumerate(tensor_details) if 'tfl.pseudo_qconst' in d['name']}
    
    TENSOR_MAP_CONST = {}
    matched_indices = set()
    for name, size in expected_sizes.items():
        found = False
        for idx, tensor in const_tensors.items():
            if idx not in matched_indices and tensor.size == size:
                TENSOR_MAP_CONST[name + '_idx'] = idx
                matched_indices.add(idx)
                found = True
                break
        if not found: raise ValueError(f"Could not find a constant tensor with size {size} for '{name}'")

    # --- Manually calculate golden accumulator for L0, (oh=0, ow=0) ---
    print("--- Debugging Golden Accumulators (L0, oh=0, ow=0) ---")
    input_offset = input_details['quantization_parameters']['zero_points'][0]
    
    l0_weights_idx = TENSOR_MAP_CONST['L0_weights_idx']
    l0_bias_idx = TENSOR_MAP_CONST['L0_bias_idx']
    l0_weights = interpreter.get_tensor(l0_weights_idx)
    l0_bias = interpreter.get_tensor(l0_bias_idx)
    
    l0_weights = l0_weights.reshape(64, 10, 4, 1)
    
    in_h, in_w, in_ch = 49, 10, 1
    kernel_h, kernel_w = 10, 4
    stride_h, stride_w = 2, 2
    pad_h_before, pad_w_before = 4, 1
    
    for oc in range(64): # Loop through all output channels
        golden_accumulator = 0
        for kh in range(kernel_h):
            for kw in range(kernel_w):
                for ic in range(in_ch):
                    ih = 0 * stride_h + kh - pad_h_before
                    iw = 0 * stride_w + kw - pad_w_before
                    
                    input_val = 0
                    if (ih < 0 or ih >= in_h or iw < 0 or iw >= in_w):
                        input_val = input_offset
                    else:
                        input_val = input_data[0, ih, iw, ic]
                    
                    weight_val = l0_weights[oc, kh, kw, ic]
                    golden_accumulator += (int(input_val) - input_offset) * int(weight_val)
                    
        golden_accumulator += l0_bias[oc]
        print(f"Python Golden Accumulator (L0, ch {oc}): {golden_accumulator}")
    print("\n")
    # --- End manually calculate accumulator

    # --- TENSOR_MAP of output indices ---
    TENSOR_MAP = {
        'L0_output': 22, 'L1_output': 23, 'L2_output': 24,
        'L3_output': 25, 'L4_output': 26, 'L5_output': 27,
        'L6_output': 28, 'L7_output': 29, 'L8_output': 30,
        'L9_output': 31, 'L11_output': 33,
    }

    # --- Generate C Code ---
    header_code = "#ifndef GOLDEN_OUTPUTS_H\n#define GOLDEN_OUTPUTS_H\n\n#include <stdint.h>\n\n"
    source_code = "#include \"golden_outputs.h\"\n\n"
    
    for name, index in TENSOR_MAP.items():
        tensor_data = interpreter.get_tensor(index)
        header_code += format_c_declaration(f"golden_{name}", tensor_data)
        source_code += format_c_definition(f"golden_{name}", tensor_data)
        
    header_code += "\n#endif // GOLDEN_OUTPUTS_H\n"
    
    print("\n--- Generated C Code for golden_outputs.h ---\n")
    print(header_code)
    print("\n--- Generated C Code for golden_outputs.c ---\n")
    print(source_code)

if __name__ == '__main__':
    main()
