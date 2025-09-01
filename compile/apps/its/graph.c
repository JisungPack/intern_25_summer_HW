#include "common.h"
#include "graph.h"
#include "tensor.h"
#include "ops.h"
#include "usermem.h"
#include "model_data.h"
#include "golden_outputs.h"
#include <stdlib.h>
#include <unistd.h>

#define UAISS_PLAYGROUND_SIZE (4 * 16556)
unsigned char uaiss_playground[UAISS_PLAYGROUND_SIZE];

#define ASSERT(a)   \
    do {\
        if (!(a))\
        {\
            printf("ERROR:%d\n", __LINE__);\
        }\
    } while (0)

//From libgcc/memcpy.c
void *memcpy (void *dest, const void *src, size_t len)
{
  char *d = dest;
  const char *s = src;
  while (len--)
    *d++ = *s++;
  return dest;
}

//Only support 2d tensor input
int calc_nn(def_type *input_tensor, def_type *output_tensor)
{
    // global initialization
    def_type *in_ts_data, *out_ts_data;
    userMallocInitialize(uaiss_playground, UAISS_PLAYGROUND_SIZE, 0);

    // parameter initialization
    unsigned IN_W, IN_H, IN_CH;
    unsigned K_W, K_H;
    unsigned OUT_W, OUT_H, OUT_CH;

    int errors;

    //------------------------------------------------------//
    //               Layer0 Conv2D + ReLU                   //
    //------------------------------------------------------//
    in_ts_data = (def_type *)input_tensor;

    // Tensor shape
    IN_H = 49; IN_W = 10; IN_CH = 1;
    K_H = 10; K_W = 4;
    OUT_H = 25; OUT_W = 5; OUT_CH = 64;

    out_ts_data = (def_type *)userMalloc(1 * OUT_H * OUT_W * OUT_CH * sizeof(def_type));

    // Temporary tensor structure 
    int dims_l0_in[] = {1, IN_H, IN_W, IN_CH};
    Tensor L0_input_tensor = { .data = in_ts_data, .dims = dims_l0_in, .num_dims = 4 };

    int dims_l0_out[] = {1, OUT_H, OUT_W, OUT_CH};
    Tensor L0_output_tensor = { .data = out_ts_data, .dims = dims_l0_out, .num_dims = 4 };

    fused_conv2d_relu_s8(
        &L0_input_tensor,              // input tensor structure
        &L0_weights_tensor,            // Layer 0 weight structure
        &L0_bias_tensor,               // Layer 0 bias structure
        &L0_output_tensor,             // Layer 0 output tensor structure
        2, 2,                          // Stride H, W
        L0_INPUT_OFFSET,               // input zero-point
        L0_OUTPUT_OFFSET,              // output zero-point
        L0_per_channel_multiplier,     // Requantization multipliers
        L0_per_channel_shift           // Requantization shifts
    );

    in_ts_data = out_ts_data; 

    write(1, "Layer0 done ", 12);
    write(1, "\n", 1);

    // --- DS-CNN Block 1 ---
    //------------------------------------------------------//
    //           Layer1 Depthwise Conv2D + ReLU             //
    //------------------------------------------------------//
    
    // The new input shape is the output shape of the previous layer.
    IN_H = OUT_H; IN_W = OUT_W; IN_CH = OUT_CH;
    // For this layer (DW, stride 1, SAME padding), the output shape is the same as the input.

    out_ts_data = (def_type *)userMalloc(1 * OUT_H * OUT_W * OUT_CH * sizeof(def_type));

    // Temporary tensor structure 
    int dims_l1_in[] = {1, IN_H, IN_W, IN_CH};
    Tensor L1_input_tensor = { .data = in_ts_data, .dims = dims_l1_in, .num_dims = 4 };

    int dims_l1_out[] = {1, OUT_H, OUT_W, OUT_CH};
    Tensor L1_output_tensor = { .data = out_ts_data, .dims = dims_l1_out, .num_dims = 4 };

    fused_dw_conv2d_relu_s8(
        &L1_input_tensor, 
        &L1_dw_weights_tensor, 
        &L1_dw_bias_tensor, 
        &L1_output_tensor,
        1, 1,                   // Stride H, W
        L1_INPUT_OFFSET, L1_OUTPUT_OFFSET,
        L1_per_channel_multiplier, L1_per_channel_shift
    );

    userFree(in_ts_data);
    in_ts_data = out_ts_data;

    write(1, "Layer1 done ", 12);
    write(1, "\n", 1);

    //------------------------------------------------------//
    //           Layer2 Pointwise Conv2D + ReLU             //
    //------------------------------------------------------//

    IN_H = OUT_H; IN_W = OUT_W; IN_CH = OUT_CH;

    out_ts_data = (def_type *)userMalloc(1 * OUT_H * OUT_W * OUT_CH * sizeof(def_type));

    int dims_l2_in[] = {1, IN_H, IN_W, IN_CH}; 
    Tensor L2_input_tensor = { .data = in_ts_data, .dims = dims_l2_in, .num_dims = 4 };
    int dims_l2_out[] = {1, OUT_H, OUT_W, OUT_CH}; 
    Tensor L2_output_tensor = { .data = out_ts_data, .dims = dims_l2_out, .num_dims = 4 };

    fused_conv2d_relu_s8(
        &L2_input_tensor, 
        &L2_pw_weights_tensor, 
        &L2_pw_bias_tensor, 
        &L2_output_tensor, 
        1, 1, 
        L2_INPUT_OFFSET, L2_OUTPUT_OFFSET, 
        L2_per_channel_multiplier, L2_per_channel_shift
    );

    userFree(in_ts_data);
    in_ts_data = out_ts_data;   

    write(1, "Layer2 done ", 12);
    write(1, "\n", 1); 

    // --- DS-CNN Block 2 ---
    //------------------------------------------------------//
    //            Layer 3 Depthwise Conv2D + ReLU           //
    //------------------------------------------------------//
    IN_H = OUT_H; IN_W = OUT_W; IN_CH = OUT_CH; 

    out_ts_data = (def_type *)userMalloc(1 * OUT_H * OUT_W * OUT_CH * sizeof(def_type));

    int dims_l3_in[] = {1, IN_H, IN_W, IN_CH}; 
    Tensor L3_input_tensor = { .data = in_ts_data, .dims = dims_l3_in, .num_dims = 4 };
    int dims_l3_out[] = {1, OUT_H, OUT_W, OUT_CH}; 
    Tensor L3_output_tensor = { .data = out_ts_data, .dims = dims_l3_out, .num_dims = 4 };

    fused_dw_conv2d_relu_s8(
        &L3_input_tensor, 
        &L3_dw_weights_tensor, 
        &L3_dw_bias_tensor, 
        &L3_output_tensor, 
        1, 1, 
        L3_INPUT_OFFSET, L3_OUTPUT_OFFSET, 
        L3_per_channel_multiplier, L3_per_channel_shift
    );
    
    userFree(in_ts_data); 
    in_ts_data = out_ts_data;

    write(1, "Layer3 done ", 12);
    write(1, "\n", 1);

    //------------------------------------------------------//
    //            Layer 4 Pointwise Conv2D + ReLU           //
    //------------------------------------------------------//

    IN_H = OUT_H; IN_W = OUT_W; IN_CH = OUT_CH; 

    out_ts_data = (def_type *)userMalloc(1 * OUT_H * OUT_W * OUT_CH * sizeof(def_type));
    
    int dims_l4_in[] = {1, IN_H, IN_W, IN_CH}; 
    Tensor L4_input_tensor = { .data = in_ts_data, .dims = dims_l4_in, .num_dims = 4 };
    int dims_l4_out[] = {1, OUT_H, OUT_W, OUT_CH}; 
    Tensor L4_output_tensor = { .data = out_ts_data, .dims = dims_l4_out, .num_dims = 4 };

    fused_conv2d_relu_s8(
        &L4_input_tensor, 
        &L4_pw_weights_tensor, 
        &L4_pw_bias_tensor, 
        &L4_output_tensor, 
        1, 1, 
        L4_INPUT_OFFSET, L4_OUTPUT_OFFSET, 
        L4_per_channel_multiplier, L4_per_channel_shift
    );

    userFree(in_ts_data); 
    in_ts_data = out_ts_data;

    write(1, "Layer4 done ", 12);
    write(1, "\n", 1);

    // --- DS-CNN Block 3 ---
    //------------------------------------------------------//
    //            Layer 5 Depthwise Conv2D + ReLU           //
    //------------------------------------------------------//
    IN_H = OUT_H; IN_W = OUT_W; IN_CH = OUT_CH; 

    out_ts_data = (def_type *)userMalloc(1 * OUT_H * OUT_W * OUT_CH * sizeof(def_type));

    int dims_l5_in[] = {1, IN_H, IN_W, IN_CH}; 
    Tensor L5_input_tensor = { .data = in_ts_data, .dims = dims_l5_in, .num_dims = 4 };
    int dims_l5_out[] = {1, OUT_H, OUT_W, OUT_CH}; 
    Tensor L5_output_tensor = { .data = out_ts_data, .dims = dims_l5_out, .num_dims = 4 };

    fused_dw_conv2d_relu_s8(
        &L5_input_tensor, 
        &L5_dw_weights_tensor, 
        &L5_dw_bias_tensor, 
        &L5_output_tensor, 
        1, 1, 
        L5_INPUT_OFFSET, L5_OUTPUT_OFFSET, 
        L5_per_channel_multiplier, L5_per_channel_shift
    );

    userFree(in_ts_data); 
    in_ts_data = out_ts_data;

    write(1, "Layer5 done ", 12);
    write(1, "\n", 1);

    //------------------------------------------------------//
    //            Layer 6 Pointwise Conv2D + ReLU           //
    //------------------------------------------------------//

    IN_H = OUT_H; IN_W = OUT_W; IN_CH = OUT_CH; 

    out_ts_data = (def_type *)userMalloc(1 * OUT_H * OUT_W * OUT_CH * sizeof(def_type));

    int dims_l6_in[] = {1, IN_H, IN_W, IN_CH}; 
    Tensor L6_input_tensor = { .data = in_ts_data, .dims = dims_l6_in, .num_dims = 4 };
    int dims_l6_out[] = {1, OUT_H, OUT_W, OUT_CH}; 
    Tensor L6_output_tensor = { .data = out_ts_data, .dims = dims_l6_out, .num_dims = 4 };

    fused_conv2d_relu_s8(
        &L6_input_tensor, 
        &L6_pw_weights_tensor, 
        &L6_pw_bias_tensor, 
        &L6_output_tensor, 
        1, 1, 
        L6_INPUT_OFFSET, L6_OUTPUT_OFFSET, 
        L6_per_channel_multiplier, L6_per_channel_shift
    );

    userFree(in_ts_data); 
    in_ts_data = out_ts_data;

    write(1, "Layer6 done ", 12);
    write(1, "\n", 1);

    // --- DS-CNN Block 4 ---
    //------------------------------------------------------//
    //            Layer 7 Depthwise Conv2D + ReLU           //
    //------------------------------------------------------//

    IN_H = OUT_H; IN_W = OUT_W; IN_CH = OUT_CH; 

    out_ts_data = (def_type *)userMalloc(1 * OUT_H * OUT_W * OUT_CH * sizeof(def_type));

    int dims_l7_in[] = {1, IN_H, IN_W, IN_CH}; 
    Tensor L7_input_tensor = { .data = in_ts_data, .dims = dims_l7_in, .num_dims = 4 };
    int dims_l7_out[] = {1, OUT_H, OUT_W, OUT_CH}; 
    Tensor L7_output_tensor = { .data = out_ts_data, .dims = dims_l7_out, .num_dims = 4 };

    fused_dw_conv2d_relu_s8(
        &L7_input_tensor, 
        &L7_dw_weights_tensor, 
        &L7_dw_bias_tensor, 
        &L7_output_tensor, 
        1, 1, 
        L7_INPUT_OFFSET, L7_OUTPUT_OFFSET, 
        L7_per_channel_multiplier, L7_per_channel_shift
    );

    userFree(in_ts_data); 
    in_ts_data = out_ts_data;

    write(1, "Layer7 done ", 12);
    write(1, "\n", 1);

    //------------------------------------------------------//
    //            Layer 8 Pointwise Conv2D + ReLU           //
    //------------------------------------------------------//

    IN_H = OUT_H; IN_W = OUT_W; IN_CH = OUT_CH; 

    out_ts_data = (def_type *)userMalloc(1 * OUT_H * OUT_W * OUT_CH * sizeof(def_type));

    int dims_l8_in[] = {1, IN_H, IN_W, IN_CH}; 
    Tensor L8_input_tensor = { .data = in_ts_data, .dims = dims_l8_in, .num_dims = 4 };
    int dims_l8_out[] = {1, OUT_H, OUT_W, OUT_CH}; 
    Tensor L8_output_tensor = { .data = out_ts_data, .dims = dims_l8_out, .num_dims = 4 };
    
    fused_conv2d_relu_s8(
        &L8_input_tensor, 
        &L8_pw_weights_tensor, 
        &L8_pw_bias_tensor, 
        &L8_output_tensor, 
        1, 1, 
        L8_INPUT_OFFSET, L8_OUTPUT_OFFSET, 
        L8_per_channel_multiplier, L8_per_channel_shift
    );

    userFree(in_ts_data); 
    in_ts_data = out_ts_data;

    write(1, "Layer8 done ", 12);
    write(1, "\n", 1);


    //------------------------------------------------------//
    //              Layer 9 Average Pooling                 //
    //------------------------------------------------------//

    IN_H = OUT_H; IN_W = OUT_W; IN_CH = OUT_CH;
    K_H = IN_H; K_W = IN_W; 
    OUT_H = 1; OUT_W = 1;

    out_ts_data = (def_type *)userMalloc(1 * OUT_H * OUT_W * OUT_CH * sizeof(def_type));

    int dims_l9_in[] = {1, IN_H, IN_W, IN_CH};
    Tensor L9_input_tensor = { .data = in_ts_data, .dims = dims_l9_in, .num_dims = 4 };
    int dims_l9_out[] = {1, OUT_H, OUT_W, OUT_CH};
    Tensor L9_output_tensor = { .data = out_ts_data, .dims = dims_l9_out, .num_dims = 4 };

    avg_pool_s8(
        &L9_input_tensor, 
        &L9_output_tensor,
        K_H, K_W, 
        25, 5      // stride H, W
    );
    userFree(in_ts_data); 
    in_ts_data = out_ts_data;

    write(1, "Layer9 done ", 12);
    write(1, "\n", 1);

    //------------------------------------------------------//
    //                   Layer 10 Reshape                   //
    //------------------------------------------------------//
    IN_H = OUT_H; IN_W = OUT_W; IN_CH = OUT_CH;


    //------------------------------------------------------//
    //           Layer 11 Fully Connected (Conv2D)          //
    //------------------------------------------------------//

    IN_H = OUT_H; IN_W = OUT_W; IN_CH = OUT_CH; 
    K_H = 1; K_W = 1;
    OUT_H = 1; OUT_W = 1; OUT_CH = 12; // # of class

    out_ts_data = (def_type *)userMalloc(1 * OUT_H * OUT_W * OUT_CH * sizeof(def_type));

    int dims_l11_in[] = {1, IN_H, IN_W, IN_CH}; 
    Tensor L11_input_tensor = { .data = in_ts_data, .dims = dims_l11_in, .num_dims = 4 };
    int dims_l11_out[] = {1, OUT_H, OUT_W, OUT_CH}; 
    Tensor L11_output_tensor = { .data = out_ts_data, .dims = dims_l11_out, .num_dims = 4 };
    
    conv2d_s8(
        &L11_input_tensor, 
        &L11_fc_weights_tensor, 
        &L11_fc_bias_tensor, 
        &L11_output_tensor,
        1, 1, // Stride is 1x1 for FC layer
        L11_INPUT_OFFSET, L11_OUTPUT_OFFSET,
        L11_per_channel_multiplier, L11_per_channel_shift);

    userFree(in_ts_data); 
    in_ts_data = out_ts_data;

    write(1, "Layer11 done ", 12);
    write(1, "\n", 1);

    // --- Final Output Copy ---
    memcpy(output_tensor, in_ts_data, 1 * OUT_H * OUT_W * OUT_CH * sizeof(def_type));
    userFree(in_ts_data);

    return 0;
}