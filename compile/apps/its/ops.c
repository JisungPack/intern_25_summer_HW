#include "tensor.h"
#include <stdint.h>
#include <stdbool.h>

static inline int32_t multiply_by_quantized_multiplier(int32_t x, int32_t quantized_multiplier, int shift) {
    int64_t product = (int64_t)x * quantized_multiplier;
    
    int total_shift = 31 - shift;
    
    if (total_shift > 0) {
        const int64_t round = (1LL << (total_shift - 1));
        if (product >= 0) {
            product += round;
        } else {
            product -= round;
        }
    }
    
    int64_t shifted_product = product >> total_shift;
    
    if (shifted_product > 2147483647LL) {
        shifted_product = 2147483647LL;
    }
    if (shifted_product < -2147483648LL) {
        shifted_product = -2147483648LL;
    }
    
    return (int32_t)shifted_product;
}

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
                        int ih = oh * stride_h + kh - pad_h_before;
                        int iw = ow * stride_w + kw - pad_w_before;

                        const int unroll_factor = 8;
                        int ic = 0;
                        if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
                            for (; ic <= in_ch - unroll_factor; ic += unroll_factor) {
                                const int base_idx = (ih * in_w + iw) * in_ch + ic;
                                const int weight_base_idx = ((oc * kernel_h + kh) * kernel_w + kw) * in_ch + ic;

                                accumulator += (in_data[base_idx + 0] - input_offset) * w_data[weight_base_idx + 0];
                                accumulator += (in_data[base_idx + 1] - input_offset) * w_data[weight_base_idx + 1];
                                accumulator += (in_data[base_idx + 2] - input_offset) * w_data[weight_base_idx + 2];
                                accumulator += (in_data[base_idx + 3] - input_offset) * w_data[weight_base_idx + 3];
                                accumulator += (in_data[base_idx + 4] - input_offset) * w_data[weight_base_idx + 4];
                                accumulator += (in_data[base_idx + 5] - input_offset) * w_data[weight_base_idx + 5];
                                accumulator += (in_data[base_idx + 6] - input_offset) * w_data[weight_base_idx + 6];
                                accumulator += (in_data[base_idx + 7] - input_offset) * w_data[weight_base_idx + 7];
                            }
                        }

                        for (; ic < in_ch; ++ic) {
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
                if (requantized_val < output_offset) requantized_val = output_offset;
                if (requantized_val < output_activation_min) requantized_val = output_activation_min;
                if (requantized_val > output_activation_max) requantized_val = output_activation_max;

                out_data[(oh * out_w + ow) * out_ch + oc] = (int8_t)requantized_val;
            }
        }
    }
}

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
            const int unroll_factor = 8;
            int ch = 0;

            for (; ch <= out_ch - unroll_factor; ch += unroll_factor) {
                int32_t accumulators[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int kh = 0; kh < kernel_h; ++kh) {
                    for (int kw = 0; kw < kernel_w; ++kw) {
                        int ih = oh * stride_h + kh - pad_h_before;
                        int iw = ow * stride_w + kw - pad_w_before;
                        
                        const int weight_base_idx = (kh * kernel_w + kw) * out_ch + ch;

                        if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) {
                            for(int i = 0; i < unroll_factor; ++i) {
                                accumulators[i] += (input_offset - input_offset) * w_data[weight_base_idx + i];
                            }
                        } else {
                            const int base_idx = (ih * in_w + iw) * in_ch + ch;
                            accumulators[0] += (in_data[base_idx + 0] - input_offset) * w_data[weight_base_idx + 0];
                            accumulators[1] += (in_data[base_idx + 1] - input_offset) * w_data[weight_base_idx + 1];
                            accumulators[2] += (in_data[base_idx + 2] - input_offset) * w_data[weight_base_idx + 2];
                            accumulators[3] += (in_data[base_idx + 3] - input_offset) * w_data[weight_base_idx + 3];
                            accumulators[4] += (in_data[base_idx + 4] - input_offset) * w_data[weight_base_idx + 4];
                            accumulators[5] += (in_data[base_idx + 5] - input_offset) * w_data[weight_base_idx + 5];
                            accumulators[6] += (in_data[base_idx + 6] - input_offset) * w_data[weight_base_idx + 6];
                            accumulators[7] += (in_data[base_idx + 7] - input_offset) * w_data[weight_base_idx + 7];
                        }
                    }
                }

                for(int i = 0; i < unroll_factor; ++i) {
                    if (b_data) accumulators[i] += b_data[ch + i];
                    int32_t requantized_val = multiply_by_quantized_multiplier(
                        accumulators[i], per_channel_multiplier[ch + i], per_channel_shift[ch + i]
                    );
                    requantized_val += output_offset;
                    if (requantized_val < output_offset) requantized_val = output_offset;
                    if (requantized_val < output_activation_min) requantized_val = output_activation_min;
                    if (requantized_val > output_activation_max) requantized_val = output_activation_max;
                    out_data[(oh * out_w + ow) * out_ch + ch + i] = (int8_t)requantized_val;
                }
            }

            for (; ch < out_ch; ++ch) {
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
                    }
                }
                if (b_data) accumulator += b_data[ch];

                int32_t requantized_val = multiply_by_quantized_multiplier(
                    accumulator, per_channel_multiplier[ch], per_channel_shift[ch]
                );
                
                requantized_val += output_offset;
                if (requantized_val < output_offset) requantized_val = output_offset;
                if (requantized_val < output_activation_min) requantized_val = output_activation_min;
                if (requantized_val > output_activation_max) requantized_val = output_activation_max;
                
                out_data[(oh * out_w + ow) * out_ch + ch] = (int8_t)requantized_val;
            }
        }
    }
}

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

                int32_t avg_val;
                if (accumulator >= 0) {
                    avg_val = (accumulator + pool_size / 2) / pool_size;
                } else {
                    avg_val = (accumulator - pool_size / 2) / pool_size;
                }
                
                if (avg_val < output_activation_min) avg_val = output_activation_min;
                if (avg_val > output_activation_max) avg_val = output_activation_max;

                out_data[(oh * out_w + ow) * out_ch + ch] = (int8_t)avg_val;
            }
        }
    }
}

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
                        int ih = oh * stride_h + kh - pad_h_before;
                        int iw = ow * stride_w + kw - pad_w_before;

                        const int unroll_factor = 8;
                        int ic = 0;
                        if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
                            for (; ic <= in_ch - unroll_factor; ic += unroll_factor) {
                                const int base_idx = (ih * in_w + iw) * in_ch + ic;
                                const int weight_base_idx = ((oc * kernel_h + kh) * kernel_w + kw) * in_ch + ic;

                                accumulator += (in_data[base_idx + 0] - input_offset) * w_data[weight_base_idx + 0];
                                accumulator += (in_data[base_idx + 1] - input_offset) * w_data[weight_base_idx + 1];
                                accumulator += (in_data[base_idx + 2] - input_offset) * w_data[weight_base_idx + 2];
                                accumulator += (in_data[base_idx + 3] - input_offset) * w_data[weight_base_idx + 3];
                                accumulator += (in_data[base_idx + 4] - input_offset) * w_data[weight_base_idx + 4];
                                accumulator += (in_data[base_idx + 5] - input_offset) * w_data[weight_base_idx + 5];
                                accumulator += (in_data[base_idx + 6] - input_offset) * w_data[weight_base_idx + 6];
                                accumulator += (in_data[base_idx + 7] - input_offset) * w_data[weight_base_idx + 7];
                            }
                        }

                        for (; ic < in_ch; ++ic) {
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
    int8_t *in_ts = (int8_t*)input_tensor;

    int pos;
    int8_t val;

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
