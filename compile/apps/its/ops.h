#ifndef _OPS_H
#define _OPS_H

#include <math.h>
#include "common.h"
#include "tensor.h"
#include <stdint.h>

/**
 * @brief Performs a fused 8-bit quantized 2D convolution, adds bias, and applies ReLU activation.
 */
void fused_conv2d_relu_s8(
    Tensor *in_ts, Tensor *w_ts, Tensor *b_ts, Tensor *out_ts,
    int stride_h, int stride_w,
    int32_t input_offset, int32_t output_offset,
    int32_t *per_channel_multiplier, int32_t *per_channel_shift);

/**
 * @brief Performs a fused 8-bit quantized 2D depthwise convolution, adds bias, and applies ReLU activation.
 */
void fused_dw_conv2d_relu_s8(
    Tensor *in_ts, Tensor *w_ts, Tensor *b_ts, Tensor *out_ts,
    int stride_h, int stride_w,
    int32_t input_offset, int32_t output_offset,
    int32_t *per_channel_multiplier, int32_t *per_channel_shift);

/**
 * @brief Performs an 8-bit quantized 2D average pooling.
 */
void avg_pool_s8(
    Tensor *in_ts, Tensor *out_ts,
    int filter_h, int filter_w,
    int stride_h, int stride_w);

/**
 * @brief Performs an 8-bit quantized 2D convolution without an activation function.
 */
void conv2d_s8(
    Tensor *in_ts, Tensor *w_ts, Tensor *b_ts, Tensor *out_ts,
    int stride_h, int stride_w,
    int32_t input_offset, int32_t output_offset,
    int32_t *per_channel_multiplier, int32_t *per_channel_shift);

/**
 * @brief Performs an 8-bit quantized fully connected operation (per-tensor quantization).
 */
void fc_s8(
    Tensor *in_ts, Tensor *w_ts, Tensor *b_ts, Tensor *out_ts,
    int32_t input_offset, int32_t output_offset,
    int32_t multiplier, int32_t shift);

int argmax(
    const void *input_tensor,
    unsigned *output_index,
    unsigned W);

#endif // _OPS_H