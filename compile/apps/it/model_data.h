#ifndef MODEL_DATA_H
#define MODEL_DATA_H

#include "tensor.h" // To use the Tensor struct

// --- Layer 0: Conv2D + ReLU ---
extern Tensor L0_weights_tensor;
extern Tensor L0_bias_tensor;
extern const int32_t L0_INPUT_OFFSET;
extern const int32_t L0_OUTPUT_OFFSET;
extern int32_t L0_per_channel_multiplier[64];
extern int32_t L0_per_channel_shift[64];

// --- Depthwise + Pointwise block 1
// --- Layer 1: DepthwiseConv2D + ReLU ---
extern Tensor L1_dw_weights_tensor;
extern Tensor L1_dw_bias_tensor;
extern const int32_t L1_INPUT_OFFSET;
extern const int32_t L1_OUTPUT_OFFSET;
extern int32_t L1_per_channel_multiplier[64];
extern int32_t L1_per_channel_shift[64];

// --- Layer 2: PointwiseConv2D + ReLU ---
extern Tensor L2_pw_weights_tensor;
extern Tensor L2_pw_bias_tensor;
extern const int32_t L2_INPUT_OFFSET;
extern const int32_t L2_OUTPUT_OFFSET;
extern int32_t L2_per_channel_multiplier[64];
extern int32_t L2_per_channel_shift[64];

// --- Depthwise + Pointwise block 2
// --- Layer 3: DepthwiseConv2D + ReLU ---
extern Tensor L3_dw_weights_tensor;
extern Tensor L3_dw_bias_tensor;
extern const int32_t L3_INPUT_OFFSET;
extern const int32_t L3_OUTPUT_OFFSET;
extern int32_t L3_per_channel_multiplier[64];
extern int32_t L3_per_channel_shift[64];

// --- Layer 4: PointwiseConv2D + ReLU ---
extern Tensor L4_pw_weights_tensor;
extern Tensor L4_pw_bias_tensor;
extern const int32_t L4_INPUT_OFFSET;
extern const int32_t L4_OUTPUT_OFFSET;
extern int32_t L4_per_channel_multiplier[64];
extern int32_t L4_per_channel_shift[64];

// --- Depthwise + Pointwise block 3
// --- Layer 5: DepthwiseConv2D + ReLU ---
extern Tensor L5_dw_weights_tensor;
extern Tensor L5_dw_bias_tensor;
extern const int32_t L5_INPUT_OFFSET;
extern const int32_t L5_OUTPUT_OFFSET;
extern int32_t L5_per_channel_multiplier[64];
extern int32_t L5_per_channel_shift[64];

// --- Layer 6: PointwiseConv2D + ReLU ---
extern Tensor L6_pw_weights_tensor;
extern Tensor L6_pw_bias_tensor;
extern const int32_t L6_INPUT_OFFSET;
extern const int32_t L6_OUTPUT_OFFSET;
extern int32_t L6_per_channel_multiplier[64];
extern int32_t L6_per_channel_shift[64];

// --- Depthwise + Pointwise block 4
// --- Layer 7: DepthwiseConv2D + ReLU ---
extern Tensor L7_dw_weights_tensor;
extern Tensor L7_dw_bias_tensor;
extern const int32_t L7_INPUT_OFFSET;
extern const int32_t L7_OUTPUT_OFFSET;
extern int32_t L7_per_channel_multiplier[64];
extern int32_t L7_per_channel_shift[64];

// --- Layer 8: PointwiseConv2D + ReLU ---
extern Tensor L8_pw_weights_tensor;
extern Tensor L8_pw_bias_tensor;
extern const int32_t L8_INPUT_OFFSET;
extern const int32_t L8_OUTPUT_OFFSET;
extern int32_t L8_per_channel_multiplier[64];
extern int32_t L8_per_channel_shift[64];

// --- Layer 11: Fully Connected ---
extern Tensor L11_fc_weights_tensor;
extern Tensor L11_fc_bias_tensor;
extern const int32_t L11_INPUT_OFFSET;
extern const int32_t L11_OUTPUT_OFFSET;
extern int32_t L11_per_channel_multiplier[12];
extern int32_t L11_per_channel_shift[12];

#endif // MODEL_DATA_H
