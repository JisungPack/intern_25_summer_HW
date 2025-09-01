#include "tensor.h"
#include <stdint.h>
#include <stdbool.h>

/**
 * @brief Multiplies a value by a quantized multiplier.
 * @details This is the core function for requantization, updated to use the
 * standard TFLite rounding method.
 */
/*static inline int32_t multiply_by_quantized_multiplier(int32_t x, int32_t quantized_multiplier, int shift) {

    // --- for debugging
    if(x == 50) {
        printf("multiplier: %d, shift: %d\n", quantized_multiplier, shift);
    }
    // --------------------

    int64_t x_64 = x;
    int64_t quantized_multiplier_64 = quantized_multiplier;
    
    int64_t product = x_64 * quantized_multiplier_64;
    
    // The TFLM reference implementation uses a nudge that is equivalent to
    // adding 0.5 before the final division. This is "round half up".
    int64_t rounding = (int64_t)1 << 30;
    int64_t result_64 = product + rounding;
    
    // The 'shift' from the Python script is an exponent. The right shift
    // amount is calculated from it.
    int total_shift = 31 - shift;
    result_64 = result_64 >> total_shift;
    if(x == 50) {
        printf("result_64: %ld\n", result_64);
    }
    // Clamp the result to the int32 range. This is a crucial saturation step.
    if (result_64 > 2147483647LL) {
        result_64 = 2147483647LL;
    }
    if (result_64 < -2147483648LL) {
        result_64 = -2147483648LL;
    }
    if(x == 50) {
        printf("clamped result_64: %ld\n", result_64);
    }
    return (int32_t)result_64;
}
*/
static inline int32_t multiply_by_quantized_multiplier(int32_t x, int32_t quantized_multiplier, int shift) {
    int64_t product = (int64_t)x * quantized_multiplier;
    
    int total_shift = 31 - shift;
    
    // Robust rounding for both positive and negative numbers (round half away from zero)
    if (total_shift > 0) {
        const int64_t round = (1LL << (total_shift - 1));
        if (product >= 0) {
            product += round;
        } else {
            product -= round;
        }
    }
    
    int64_t shifted_product = product >> total_shift;
    
    // Saturate (clamp) the result to the int32 range.
    if (shifted_product > 2147483647LL) {
        shifted_product = 2147483647LL;
    }
    if (shifted_product < -2147483648LL) {
        shifted_product = -2147483648LL;
    }
    
    return (int32_t)shifted_product;
}
/**
 * @brief Performs a fused 8-bit quantized 2D convolution, adds bias, and applies ReLU activation.
 */
void fused_conv2d_relu_s8(
    Tensor *in_ts, Tensor *w_ts, Tensor *b_ts, Tensor *out_ts,
    int stride_h, int stride_w,
    int32_t input_offset, int32_t output_offset,
    int32_t *per_channel_multiplier, int32_t *per_channel_shift) {

    const int in_h = in_ts->dims[1];
    const int in_w = in_ts->dims[2];
    const int in_ch = in_ts->dims[3];
    const int out_h = out_ts->dims[1];
    const int out_w = out_ts->dims[2];
    const int out_ch = out_ts->dims[3];
    const int kernel_h = w_ts->dims[1];
    const int kernel_w = w_ts->dims[2];
    const int32_t output_activation_min = -128;
    const int32_t output_activation_max = 127;
    int8_t *in_data = (int8_t *)in_ts->data;
    int8_t *w_data = (int8_t *)w_ts->data;
    int32_t *b_data = (int32_t *)b_ts->data;
    int8_t *out_data = (int8_t *)out_ts->data;
    const int pad_h_total = (out_h - 1) * stride_h + kernel_h - in_h;
    const int pad_w_total = (out_w - 1) * stride_w + kernel_w - in_w;
    const int pad_h_before = pad_h_total / 2;
    const int pad_w_before = pad_w_total / 2;

    for (int oh = 0; oh < out_h; ++oh) {
        for (int ow = 0; ow < out_w; ++ow) {
            for (int oc = 0; oc < out_ch; ++oc) {
                int32_t accumulator = 0;
                for (int kh = 0; kh < kernel_h; ++kh) {
                    for (int kw = 0; kw < kernel_w; ++kw) {
                        for (int ic = 0; ic < in_ch; ++ic) {
                            int ih = oh * stride_h + kh - pad_h_before;
                            int iw = ow * stride_w + kw - pad_w_before;
                            
                            int32_t input_val;
                            if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) {
                                input_val = input_offset;
                            } else {
                                input_val = in_data[(ih * in_w + iw) * in_ch + ic];
                            }
                            
                            int32_t weight_val = w_data[((oc * kernel_h + kh) * kernel_w + kw) * in_ch + ic];
                            accumulator += (input_val - input_offset) * weight_val;
                        }
                    }
                }
                if (b_data) accumulator += b_data[oc];

                // --- DEBUGGING: Print accumulator for the first pixel ---
                //if (oh == 0 && ow == 0) {
                //    printf("C Accumulator (L0, ch %d): %d\n\r", oc, accumulator);
                //}
                // --- END DEBUGGING ---
                
                int32_t requantized_val = multiply_by_quantized_multiplier(
                    accumulator, per_channel_multiplier[oc], per_channel_shift[oc]
                );
                
                requantized_val += output_offset;
                if (requantized_val < output_offset) requantized_val = output_offset;
                if (requantized_val < output_activation_min) requantized_val = output_activation_min;
                if (requantized_val > output_activation_max) requantized_val = output_activation_max;
                
                out_data[(oh * out_w + ow) * out_ch + oc] = (int8_t)requantized_val;
            }
        }
    }
}

/**
 * @brief Performs a fused 8-bit quantized 2D depthwise convolution, adds bias, and applies ReLU activation.
 */
void fused_dw_conv2d_relu_s8(
    Tensor *in_ts, Tensor *w_ts, Tensor *b_ts, Tensor *out_ts,
    int stride_h, int stride_w,
    int32_t input_offset, int32_t output_offset,
    int32_t *per_channel_multiplier, int32_t *per_channel_shift) {

    const int in_h = in_ts->dims[1];
    const int in_w = in_ts->dims[2];
    const int in_ch = in_ts->dims[3];
    const int out_h = out_ts->dims[1];
    const int out_w = out_ts->dims[2];
    const int out_ch = out_ts->dims[3];
    const int kernel_h = w_ts->dims[1];
    const int kernel_w = w_ts->dims[2];
    const int32_t output_activation_min = -128;
    const int32_t output_activation_max = 127;
    int8_t *in_data = (int8_t *)in_ts->data;
    int8_t *w_data = (int8_t *)w_ts->data;
    int32_t *b_data = (int32_t *)b_ts->data;
    int8_t *out_data = (int8_t *)out_ts->data;
    const int pad_h_total = (out_h - 1) * stride_h + kernel_h - in_h;
    const int pad_w_total = (out_w - 1) * stride_w + kernel_w - in_w;
    const int pad_h_before = pad_h_total / 2;
    const int pad_w_before = pad_w_total / 2;

    for (int oh = 0; oh < out_h; ++oh) {
        for (int ow = 0; ow < out_w; ++ow) {
            for (int ch = 0; ch < out_ch; ++ch) {
                int32_t accumulator = 0;
                for (int kh = 0; kh < kernel_h; ++kh) {
                    for (int kw = 0; kw < kernel_w; ++kw) {
                        int ih = oh * stride_h + kh - pad_h_before;
                        int iw = ow * stride_w + kw - pad_w_before;
                        
                        int32_t input_val;
                        if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) {
                            input_val = input_offset;
                        } else {
                            input_val = in_data[(ih * in_w + iw) * in_ch + ch];
                        }
                        
                        int32_t weight_val = w_data[(kh * kernel_w + kw) * out_ch + ch];
                        accumulator += (input_val - input_offset) * weight_val;
                        //if (oh == 0 && ow == 0 && ch == 3) {
                        //    printf("C input (L1, ch %d): %d\n\r", ch, input_val);
                        //    printf("C weight (L1, ch %d): %d\n\r", ch, weight_val);
                        //}
                    }
                }
                if (b_data) accumulator += b_data[ch];

                // --- DEBUGGING: Print accumulator for the first pixel ---
                //if (oh == 0 && ow == 0 && ch == 3) {
                //    printf("C Accumulator (L1, ch %d): %d\n\r", ch, accumulator);
                //}
                // --- END DEBUGGING ---

                int32_t requantized_val = multiply_by_quantized_multiplier(
                    accumulator, per_channel_multiplier[ch], per_channel_shift[ch]
                );

                //if (oh == 0 && ow == 0 && ch == 3) {
                //    printf("C requantized (L1, ch %d): %d\n\r", ch, requantized_val);
                //}

                requantized_val += output_offset;
                if (requantized_val < output_offset) requantized_val = output_offset;
                if (requantized_val < output_activation_min) requantized_val = output_activation_min;
                if (requantized_val > output_activation_max) requantized_val = output_activation_max;
                
                out_data[(oh * out_w + ow) * out_ch + ch] = (int8_t)requantized_val;
            }
        }
    }
}

/**
 * @brief Performs an 8-bit quantized 2D average pooling.
 */
void avg_pool_s8(
    Tensor *in_ts, Tensor *out_ts,
    int filter_h, int filter_w,
    int stride_h, int stride_w) {

    const int in_h = in_ts->dims[1];
    const int in_w = in_ts->dims[2];
    const int in_ch = in_ts->dims[3];
    const int out_h = out_ts->dims[1];
    const int out_w = out_ts->dims[2];
    const int out_ch = out_ts->dims[3];
    const int32_t output_activation_min = -128;
    const int32_t output_activation_max = 127;
    int8_t *in_data = (int8_t *)in_ts->data;
    int8_t *out_data = (int8_t *)out_ts->data;

    const int pool_size = filter_h * filter_w;

    for (int oh = 0; oh < out_h; ++oh) {
        for (int ow = 0; ow < out_w; ++ow) {
            for (int ch = 0; ch < out_ch; ++ch) {
                int32_t accumulator = 0;
                const int start_h = oh * stride_h;
                const int start_w = ow * stride_w;
                const int end_h = start_h + filter_h;
                const int end_w = start_w + filter_w;

                for (int ih = start_h; ih < end_h; ++ih) {
                    for (int iw = start_w; iw < end_w; ++iw) {
                        accumulator += in_data[(ih * in_w + iw) * in_ch + ch];
                    }
                }

                // *** FIX: Correct rounding for both positive and negative numbers ***
                int32_t avg_val;
                if (accumulator >= 0) {
                    avg_val = (accumulator + pool_size / 2) / pool_size;
                } else {
                    avg_val = (accumulator - pool_size / 2) / pool_size;
                }
                
                // Clamp to int8 range
                if (avg_val < output_activation_min) avg_val = output_activation_min;
                if (avg_val > output_activation_max) avg_val = output_activation_max;

                out_data[(oh * out_w + ow) * out_ch + ch] = (int8_t)avg_val;
            }
        }
    }
}

/**
 * @brief Performs an 8-bit quantized 2D convolution without an activation function.
 */
void conv2d_s8(
    Tensor *in_ts, Tensor *w_ts, Tensor *b_ts, Tensor *out_ts,
    int stride_h, int stride_w,
    int32_t input_offset, int32_t output_offset,
    int32_t *per_channel_multiplier, int32_t *per_channel_shift) {
    
    const int in_h = in_ts->dims[1];
    const int in_w = in_ts->dims[2];
    const int in_ch = in_ts->dims[3];
    const int out_h = out_ts->dims[1];
    const int out_w = out_ts->dims[2];
    const int out_ch = out_ts->dims[3];
    const int kernel_h = w_ts->dims[1];
    const int kernel_w = w_ts->dims[2];
    const int32_t output_activation_min = -128;
    const int32_t output_activation_max = 127;
    int8_t *in_data = (int8_t *)in_ts->data;
    int8_t *w_data = (int8_t *)w_ts->data;
    int32_t *b_data = (int32_t *)b_ts->data;
    int8_t *out_data = (int8_t *)out_ts->data;
    const int pad_h_total = (out_h - 1) * stride_h + kernel_h - in_h;
    const int pad_w_total = (out_w - 1) * stride_w + kernel_w - in_w;
    const int pad_h_before = pad_h_total / 2;
    const int pad_w_before = pad_w_total / 2;

    for (int oh = 0; oh < out_h; ++oh) {
        for (int ow = 0; ow < out_w; ++ow) {
            for (int oc = 0; oc < out_ch; ++oc) {
                int32_t accumulator = 0;
                for (int kh = 0; kh < kernel_h; ++kh) {
                    for (int kw = 0; kw < kernel_w; ++kw) {
                        for (int ic = 0; ic < in_ch; ++ic) {
                            int ih = oh * stride_h + kh - pad_h_before;
                            int iw = ow * stride_w + kw - pad_w_before;

                            int32_t input_val;
                            if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) {
                                input_val = input_offset;
                            } else {
                                input_val = in_data[(ih * in_w + iw) * in_ch + ic];
                            }
                            
                            int32_t weight_val = w_data[((oc * kernel_h + kh) * kernel_w + kw) * in_ch + ic];
                            accumulator += (input_val - input_offset) * weight_val;
                        }
                    }
                }
                if (b_data) accumulator += b_data[oc];
                
                int32_t requantized_val = multiply_by_quantized_multiplier(
                    accumulator, per_channel_multiplier[oc], per_channel_shift[oc]
                );
                
                requantized_val += output_offset;
                if (requantized_val < output_activation_min) requantized_val = output_activation_min;
                if (requantized_val > output_activation_max) requantized_val = output_activation_max;
                
                out_data[(oh * out_w + ow) * out_ch + oc] = (int8_t)requantized_val;
            }
        }
    }
}

int argmax(const void *input_tensor,
           unsigned *output_index,
           unsigned W)
{
    def_type *in_ts = (def_type*)input_tensor;

    int pos;
    def_type val;

    val = in_ts[0];
    pos = 0;
    for (int i = 1; i < W; i++)
    {
        if (val < in_ts[i])
        {
            val = in_ts[i];
            pos = i;
        }
    }
    *output_index = pos;
    return 0;
}
