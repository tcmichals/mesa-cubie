/*
 * Copyright (c) 2023-2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include <string.h>

#include "pipe/p_state.h"
#include "util/macros.h"
#include "util/u_inlines.h"

#include "etnaviv_context.h"
#include "etnaviv_debug.h"
#include "etnaviv_emit.h"
#include "etnaviv_ml.h"
#include "etnaviv_ml_nn.h"
#include "etnaviv_resource.h"

#define ETNA_NN_INT8 0

#define SRAM_CACHE_MODE_NO_CACHE 0x0
#define SRAM_CACHE_MODE_FULL_CACHE 0x1
#define SRAM_CACHE_MODE_PARTIAL_CACHE 0x2

enum pooling_type {
    ETNA_NN_POOLING_NON,
    ETNA_NN_POOLING_MAX,
    ETNA_NN_POOLING_AVG,
    ETNA_NN_POOLING_FIRST_PIXEL
};

/* Word 31 (further6) of the HW_V83 descriptor, see etna_ml_nn_plan_overlap() */
#define NN_FURTHER6_V83          0x00000004
#define NN_FURTHER6_WAIT_OLDER   BITFIELD_BIT(11)
#define NN_FURTHER6_WAIT_PREV    BITFIELD_BIT(12)
#define NN_FURTHER6_SRAM         (BITFIELD_BIT(13) | BITFIELD_BIT(14))

#define FIELD(field, bits) uint32_t field : bits;

struct etna_nn_params {

   FIELD(layer_type, 1) /* conv: 0 fully_connected: 1 */
   FIELD(no_z_offset, 1)
   FIELD(kernel_xy_size, 4)
   FIELD(kernel_z_size, 14) /* & 0x3FFF */
   FIELD(kernels_per_core, 7)
   FIELD(pooling, 2)
   FIELD(pooling_xy_size, 1)
   FIELD(prelu, 1)
   FIELD(nn_layer_flush, 1)

   /* 1 */
   FIELD(kernel_data_type, 2) /* UINT8 0x2 INT8 0x0 */
   FIELD(in_image_data_type, 2) /* UINT8 0x2 INT8 0x0 */
   FIELD(out_image_data_type, 2) /* UINT8 0x2 INT8 0x0 */
   FIELD(in_image_x_size, 13)
   FIELD(in_image_y_size, 13)

   /* 2 */
   FIELD(in_image_x_offset, 3)
   FIELD(in_image_y_offset, 3)
   FIELD(unused0, 1)
   FIELD(brick_mode, 1)
   FIELD(brick_distance, 16)
   FIELD(relu, 1)
   FIELD(unused1, 1)
   FIELD(post_multiplier, 1)
   FIELD(post_shift, 5)

   /* 3 */
   FIELD(unused2, 3)
   FIELD(no_flush, 1)
   FIELD(unused3, 2)
   FIELD(out_image_x_size, 13)
   FIELD(out_image_y_size, 13)

   /* 4 */
   /* Changes based on gcFEATURE_VALUE_NN_INIMAGE_OFFSET_BITS == 4 */
   FIELD(out_image_z_size, 14)
   FIELD(rounding_mode, 2)
   FIELD(in_image_x_offset_bit_3, 1) /*  >> 3 & 0x1 */
   FIELD(in_image_y_offset_bit_3, 1) /*  >> 3 & 0x1 */
   FIELD(out_image_tile_x_size, 7)
   FIELD(out_image_tile_y_size, 7)

   /* 5 */
   FIELD(kernel_address, 26) /* >> 6 */
   FIELD(kernel_z_size2, 6) /* >> 14 & 0x3F */

   /* 6 */
   FIELD(in_image_address, 32)

   /* 7 */
   FIELD(out_image_address, 32)

   /* 8 */
   FIELD(image_caching_mode, 2)
   FIELD(kernel_caching_mode, 2)
   FIELD(partial_cache_data_unit, 2)
   FIELD(kernel_pattern_msb, 6)
   FIELD(kernel_y_size, 4)
   FIELD(out_image_y_stride, 16)

   /* 9 */
   FIELD(kernel_pattern_low, 32)

   /* 10 */
   FIELD(kernel_pattern_high, 32)

   /* 11 */
   FIELD(kernel_cache_start_address, 32)

   /* 12 */
   FIELD(kernel_cache_end_address, 32)

   /* 13 */
   FIELD(image_cache_start_address, 32)

   /* 14 */
   FIELD(image_cache_end_address, 32)

   /* 15 */
   FIELD(in_image_border_mode, 2)
   FIELD(in_image_border_const, 16)
   FIELD(unused4, 1)
   FIELD(kernel_data_type_bit_2, 1)
   FIELD(in_image_data_type_bit_2, 1)
   FIELD(out_image_data_type_bit_2, 1)
   FIELD(post_multiplier_1_to_6, 6)
   FIELD(post_shift_bit_5_6, 2)
   FIELD(post_shift_bit_7, 1)
   FIELD(unused5, 1)

   /* 16 */
   FIELD(in_image_x_stride, 16)
   FIELD(in_image_y_stride, 16)

   /* 17 */
   FIELD(out_image_x_stride, 16)
   FIELD(unused6, 8)
   FIELD(post_multiplier_7_to_14, 8)

   /* 18 */
   FIELD(out_image_circular_buf_size, 26) /* >> 6 */
   FIELD(per_channel_post_mul, 1)
   FIELD(unused7_0, 1)
   FIELD(unused7_1, 1)
   FIELD(unused7_2, 1)
   FIELD(unused7_3, 2)

   /* 19 */
   FIELD(out_image_circular_buf_end_addr_plus_1, 26) /* >> 6 */
   FIELD(unused8, 6)

   /* 20 */
   FIELD(in_image_circular_buf_size, 26) /* >> 6 */
   FIELD(unused9, 6)

   /* 21 */
   FIELD(in_image_circular_buf_end_addr_plus_1, 26) /* >> 6 */
   FIELD(unused10, 6)

   /* 22 */
   FIELD(coef_zero_point, 8)
   FIELD(out_zero_point, 8)
   FIELD(kernel_direct_stream_from_VIP_sram, 1)
   FIELD(depthwise, 1)
   FIELD(post_multiplier_15_to_22, 8)
   FIELD(unused11, 6)

   /* 23, from here they aren't set on  */
   FIELD(unused12, 32)

   /* 24 */
   FIELD(unused13, 4)
   FIELD(unused14, 28)  /* 0 >> 4 */

   /* 25 */
   FIELD(unused15, 4)
   FIELD(unused16, 28)  /* 0 >> 4 */

   /* 26 */
   FIELD(further1, 32)
   FIELD(further2, 32)
   FIELD(further3, 32)
   FIELD(further4, 32)
   FIELD(further5, 32)
   FIELD(further6, 32)
   FIELD(further7, 32)
   FIELD(further8, 32)
   uint32_t ext_pad[14];
};

static void
calc_quant_params(float min, float max, float *out_scale, uint8_t *out_zero_point)
{
   if (max < min)
      SWAP(max, min);

   float diff = max - MIN2(min, 0.0);
   *out_scale = diff / 255.0f;
   *out_zero_point = round(-(min / *out_scale));
}

static void
calc_quantization(struct etna_ml_subgraph *subgraph, const struct pipe_ml_operation *poperation,
                  struct etna_operation *operation, float *out_scale, uint8_t *out_zero_point)
{
   const struct pipe_tensor *weight_tensor = poperation->conv.weight_tensor;
   void *map = operation->weight_tensor;
   unsigned input_channels = operation->input_channels;

   if (poperation->conv.depthwise)
      input_channels = 1;

   uint8_t (*weights)[operation->weight_width][operation->weight_height][input_channels] = map;

   float max = .0, min = FLT_MAX;
   for (unsigned oc = 0; oc < operation->output_channels; oc++) {
      for (unsigned w = 0; w < operation->weight_width; w++) {
         for (unsigned h = 0; h < operation->weight_height; h++) {
            for (unsigned ic = 0; ic < input_channels; ic++) {
               float dequant;
               if (operation->weight_signed) {
                  int8_t val = weights[oc][w][h][ic];
                  dequant = weight_tensor->scales[oc] * (val - weight_tensor->zero_points[oc]);
               } else {
                  uint8_t val = weights[oc][w][h][ic];
                  dequant = weight_tensor->scales[oc] * (val - weight_tensor->zero_points[oc]);
               }
               max = MAX2(max, dequant);
               min = MIN2(min, dequant);
            }
         }
      }
   }

   calc_quant_params(min, max, out_scale, out_zero_point);
}

static void
requantize_weights(struct etna_ml_subgraph *subgraph,
                   const struct pipe_ml_operation *poperation,
                   struct etna_operation *operation)
{
   const struct pipe_tensor *weight_tensor = poperation->conv.weight_tensor;
   void *input = operation->weight_tensor;
   unsigned input_channels = operation->input_channels;

   if (poperation->conv.depthwise)
      input_channels = 1;

   unsigned new_size = operation->output_channels * operation->weight_width * operation->weight_height * input_channels;
   uint8_t *output = malloc(new_size);
   uint8_t (*map_in)[operation->weight_width][operation->weight_height][input_channels] = input;
   uint8_t (*map_out)[operation->weight_width][operation->weight_height][input_channels] = (void *)output;

   for (unsigned oc = 0; oc < operation->output_channels; oc++) {
      for (unsigned w = 0; w < operation->weight_width; w++) {
         for (unsigned h = 0; h < operation->weight_height; h++) {
            for (unsigned ic = 0; ic < input_channels; ic++) {
               if (operation->weight_signed) {
                  int8_t val = map_in[oc][w][h][ic];
                  double dequantized = weight_tensor->scales[oc] * (val - weight_tensor->zero_points[oc]);
                  int8_t requantized = round(dequantized / operation->weight_scale);
                  map_out[oc][w][h][ic] = requantized + operation->weight_zero_point - 0x80;
               } else {
                  uint8_t val = map_in[oc][w][h][ic];
                  double dequantized = weight_tensor->scales[oc] * (val - weight_tensor->zero_points[oc]);
                  uint8_t requantized = round(dequantized / operation->weight_scale);
                  map_out[oc][w][h][ic] = requantized + operation->weight_zero_point;
               }
            }
         }
      }
   }

   free(operation->weight_tensor);
   operation->weight_tensor = output;
   operation->weight_tensor_size = new_size;
}

static void
requantize_bias(struct etna_ml_subgraph *subgraph,
                const struct pipe_ml_operation *poperation,
                struct etna_operation *operation)
{
   const struct pipe_tensor *bias_tensor = poperation->conv.bias_tensor;
   uint32_t *input = (uint32_t *)operation->bias_tensor;
   unsigned new_size = operation->output_channels * sizeof(*input);
   uint32_t *output = malloc(new_size);
   float bias_scale = operation->weight_scale * operation->input_scale;

   for (unsigned oc = 0; oc < operation->output_channels; oc++) {
      int32_t quantized = input[oc];
      double dequantized = bias_tensor->scales[oc] * quantized;
      int32_t requantized = round(dequantized / bias_scale);
      output[oc] = requantized;
   }

   free(operation->bias_tensor);
   operation->bias_tensor = (uint8_t *)output;
   operation->bias_tensor_size = new_size;
}

static void
pointwise_to_2x2(struct etna_ml_subgraph *subgraph, struct etna_operation *operation)
{
   /* Fill a Nx2x2xN tensor with zero_points */
   uint8_t *input = operation->weight_tensor;
   unsigned new_size = operation->output_channels * 2 * 2 * operation->input_channels;
   uint8_t *output = malloc(new_size);

   for (unsigned channel = 0; channel < operation->output_channels; channel++) {
      uint8_t *map_in = input + channel * 1 * 1 * operation->input_channels;
      uint8_t *map_out = output + channel * 2 * 2 * operation->input_channels;

      map_out[0] = map_in[0];
      if (operation->weight_signed) {
         map_out[1] = operation->weight_zero_point - 128;
         map_out[2] = operation->weight_zero_point - 128;
         map_out[3] = operation->weight_zero_point - 128;
      } else {
         map_out[1] = operation->weight_zero_point;
         map_out[2] = operation->weight_zero_point;
         map_out[3] = operation->weight_zero_point;
      }
   }

   free(operation->weight_tensor);
   operation->weight_tensor = output;
   operation->weight_tensor_size = new_size;

   operation->weight_width = operation->weight_height = 2;
   operation->pointwise = false;
}

static void
expand_depthwise(struct etna_ml_subgraph *subgraph, struct etna_operation *operation)
{
   uint8_t *input = operation->weight_tensor;
   unsigned new_size = operation->output_channels * operation->weight_width * operation->weight_height * operation->input_channels;
   uint8_t *output = malloc(new_size);

   /* Lower depthwise convolution to regular convolution, as the hardware doesn't support those */
   for (unsigned channel = 0; channel < operation->output_channels; channel++) {
      unsigned in_channel = channel / operation->output_channels;
      unsigned in_depth = channel % operation->output_channels;

      uint8_t *map_in = input + in_channel * operation->weight_width * operation->weight_height * operation->input_channels;
      uint8_t *map_out = output + channel * operation->weight_width * operation->weight_height * operation->input_channels;

      for (unsigned i = 0; i < operation->weight_width * operation->weight_height * operation->input_channels; i++) {
         if (i % operation->input_channels == in_depth)
            map_out[i] = map_in[i];
         else if (operation->weight_signed)
            map_out[i] = operation->weight_zero_point - 128;
         else
            map_out[i] = operation->weight_zero_point;
      }
   }

   free(operation->weight_tensor);
   operation->weight_tensor = output;
   operation->weight_tensor_size = new_size;
}

static void
reorder_for_hw_depthwise(struct etna_ml_subgraph *subgraph, struct etna_operation *operation)
{
   uint8_t *input = operation->weight_tensor;
   unsigned cur_size = operation->weight_tensor_size;
   uint8_t *new_buf = malloc(cur_size);
   uint8_t (*output)[operation->weight_width * operation->weight_height] = (void *)new_buf;

   for (int i = 0; i < operation->weight_height * operation->weight_width * operation->output_channels; i++) {
      unsigned out_channel = i % operation->output_channels;

      output[out_channel][i / operation->output_channels] = input[i];
   }

   free(operation->weight_tensor);
   operation->weight_tensor = new_buf;
   operation->weight_tensor_size = cur_size;
}

static void
transpose(struct etna_ml_subgraph *subgraph, struct etna_operation *operation)
{
   unsigned nn_core_version = subgraph->screen->specs.nn_core_version;
   void *map = operation->weight_tensor;
   unsigned new_size;
   uint8_t *output;
   unsigned output_channels = operation->output_channels;
   unsigned input_channels;

   if (nn_core_version == 8 && operation->depthwise)
      input_channels = 1;
   else
      input_channels = operation->input_channels;

   if (operation->addition) {
      output_channels = 1;
      input_channels = 2;
   }

   new_size = operation->output_channels * operation->weight_width * \
                     operation->weight_height * input_channels;
   output = malloc(new_size);

   uint8_t (*input)[operation->weight_width][operation->weight_height][input_channels] = map;
   unsigned i = 0;
   for (unsigned d0 = 0; d0 < output_channels; d0++)
      for (unsigned d3 = 0; d3 < input_channels; d3++)
         for (unsigned d1 = 0; d1 < operation->weight_width; d1++)
            for (unsigned d2 = 0; d2 < operation->weight_height; d2++)
               ((uint8_t*)output)[i++] = input[d0][d1][d2][d3];

   free(operation->weight_tensor);
   operation->weight_tensor = output;
   operation->weight_tensor_size = new_size;
}

static void
subsample(uint8_t *map_in, unsigned in_width, unsigned in_height, unsigned in_depth, unsigned out_width, unsigned out_height, unsigned in_z, unsigned offset_x, unsigned offset_y, unsigned stride, uint8_t *map_out, int in_zp)
{
   uint8_t (*in)[in_height][in_depth] = (uint8_t(*)[in_height][in_depth])map_in;
   uint8_t (*out)[out_height] = (uint8_t(*)[out_height])map_out;

   for(unsigned x = 0; x < out_width; x++)
      for(unsigned y = 0; y < out_height; y++) {
         unsigned in_x = x * stride + offset_x;
         unsigned in_y = y * stride + offset_y;
         if (in_x < in_width && in_y < in_height)
            out[x][y] = in[in_x][in_y][in_z];
         else
            out[x][y] = in_zp;
      }
}

/* TODO: Do the reshaping in the TP units, for big enough buffers */
static void
reshape(uint8_t *input, uint8_t *output, unsigned stride, int in_zp, unsigned dims_in[4], unsigned dims_out[4])
{
   for (unsigned out_channel = 0; out_channel < dims_in[0]; out_channel++) {
      void *map_in = input + out_channel * dims_in[1] * dims_in[2] * dims_in[3];
      void *map_out = output + out_channel * dims_out[1] * dims_out[2] * dims_out[3];

      /* See Figure 3 in https://arxiv.org/abs/1712.02502 */
      /* This is only valid for stride == 2 */
      assert(stride == 2);
      uint8_t (*out)[dims_out[1]][dims_out[2]] = (uint8_t(*)[dims_out[1]][dims_out[2]])map_out;
      for (unsigned z = 0; z < dims_in[3]; z++) {
         subsample(map_in, dims_in[1], dims_in[2], dims_in[3], dims_out[1], dims_out[2], z, 0, 0, stride, (uint8_t *)out[0 + z * stride * stride], in_zp);
         subsample(map_in, dims_in[1], dims_in[2], dims_in[3], dims_out[1], dims_out[2], z, 0, 1, stride, (uint8_t *)out[1 + z * stride * stride], in_zp);
         subsample(map_in, dims_in[1], dims_in[2], dims_in[3], dims_out[1], dims_out[2], z, 1, 0, stride, (uint8_t *)out[2 + z * stride * stride], in_zp);
         subsample(map_in, dims_in[1], dims_in[2], dims_in[3], dims_out[1], dims_out[2], z, 1, 1, stride, (uint8_t *)out[3 + z * stride * stride], in_zp);
      }
   }
}

static void
strided_to_normal(struct etna_ml_subgraph *subgraph, struct etna_operation *operation)
{
   uint8_t *input = operation->weight_tensor;
   unsigned new_size;
   uint8_t *output;

   /* The hardware doesn't support strides natively, so we "lower" them as
      * described in this paper:
      *
      * "Take it in your stride: Do we need striding in CNNs?" https://arxiv.org/abs/1712.02502
      */

   /* TODO: Support more strides */
   assert(operation->stride == 2);

   unsigned wdims_in[4] = {operation->output_channels,
                           operation->weight_width,
                           operation->weight_height,
                           operation->input_channels};

   operation->input_channels = operation->input_channels * operation->stride * operation->stride;
   operation->input_width = DIV_ROUND_UP(operation->input_width, operation->stride);
   operation->input_height = DIV_ROUND_UP(operation->input_height, operation->stride);

   if (operation->padding_same) {
      if (operation->weight_width == 5) {
         operation->input_width += 2;
         operation->input_height += 2;
      } else {
         operation->input_width += 1;
         operation->input_height += 1;
      }
   }

   operation->weight_width = DIV_ROUND_UP(operation->weight_width, operation->stride);
   operation->weight_height = DIV_ROUND_UP(operation->weight_height, operation->stride);

   new_size = operation->output_channels * operation->weight_width * operation->weight_height * operation->input_channels;
   output = malloc(new_size);

   unsigned wdims_out[4] = {operation->output_channels, operation->weight_width, operation->weight_height, operation->input_channels};
   int weight_zero_point = operation->weight_signed ? (operation->weight_zero_point - 128) : operation->weight_zero_point;
   reshape(input, output, operation->stride, weight_zero_point, wdims_in, wdims_out);

   free(operation->weight_tensor);
   operation->weight_tensor = output;
   operation->weight_tensor_size = new_size;
}

static bool
calc_pooling_first_pixel(struct etna_ml_subgraph *subgraph,
                         const struct pipe_ml_operation *poperation)
{
   unsigned nn_core_version = subgraph->screen->specs.nn_core_version;
   unsigned input_width = poperation->input_tensors[0]->dims[1];
   unsigned input_channels = poperation->input_tensors[0]->dims[3];

   if (poperation->conv.stride_x == 1)
      return false;

   if (poperation->conv.depthwise)
      return true;

   if (nn_core_version < 8) {
      if (poperation->conv.pointwise)
         return true;
   } else {
      if (poperation->conv.pointwise && input_width >= 3 && input_channels > 1)
         return true;

      if (poperation->conv.pointwise &&
          (poperation->conv.padding_top > 0 || poperation->conv.padding_bottom > 0 ||
           poperation->conv.padding_left > 0 || poperation->conv.padding_right > 0))
         return true;
   }

   return false;
}

/*
 * HW_V83 cores (NN_NATIVE_STRIDE_TWO) run a stride 2 convolution on the
 * original input and weights, without the space-to-depth reshuffle that
 * strided_to_normal() needs. Depthwise and 1x1 kernels keep using the
 * first-pixel pooling.
 *
 * ETNA_ML_NO_NATIVE_S2=1 goes back to the reshuffle, for debugging.
 */
bool
etna_ml_conv_native_stride2(struct etna_screen *screen,
                            const struct pipe_ml_operation *poperation)
{
   struct etna_core_info *info = etna_gpu_get_core_info(screen->npu);
   const struct pipe_tensor *weights = poperation->conv.weight_tensor;
   const char *disabled = getenv("ETNA_ML_NO_NATIVE_S2");

   if (disabled && disabled[0] && strcmp(disabled, "0") != 0)
      return false;

   if (screen->specs.nn_core_version != 8 ||
       !etna_core_has_feature(info, ETNA_FEATURE_FP_INIMAGE_POST_SCALE))
      return false;

   if (poperation->conv.depthwise || poperation->conv.pointwise ||
       poperation->conv.stride_x != 2 || poperation->conv.stride_y != 2)
      return false;

   /* The input buffer must hold the rows for a tile that is 2 pixels high. */
   return weights->dims[1] == weights->dims[2] &&
          weights->dims[1] >= 2 &&
          weights->dims[1] < info->npu.nn_input_buffer_depth &&
          poperation->conv.padding_top <= 8 &&
          poperation->conv.padding_left <= 8;
}

static bool
is_same_padding(unsigned input_size, unsigned filter_size, unsigned stride,
                unsigned before, unsigned after)
{
   unsigned total = (DIV_ROUND_UP(input_size, stride) - 1) * stride + filter_size;

   total = total > input_size ? total - input_size : 0;

   return before == total / 2 && after == total - total / 2;
}

/*
 * Whether the NN lowering handles the shape of this convolution. Anything
 * declined here would be lowered to a job with wrong output or one that hangs.
 */
bool
etna_ml_conv_shape_supported(struct etna_screen *screen,
                             const struct pipe_ml_operation *poperation)
{
   const struct pipe_tensor *input = poperation->input_tensors[0];
   const struct pipe_tensor *output = poperation->output_tensors[0];
   const struct pipe_tensor *weights = poperation->conv.weight_tensor;
   unsigned kernel_size = weights->dims[1];
   bool is_v8 = screen->specs.nn_core_version >= 8;

   if (input->dims[0] != 1)
      return false;

   /* The lowering only keeps one kernel size and one stride. */
   if (weights->dims[1] != weights->dims[2] ||
       poperation->conv.stride_x != poperation->conv.stride_y ||
       poperation->conv.stride_x > 2)
      return false;

   if (poperation->conv.depthwise) {
      /* No depth multiplier. */
      if (output->dims[3] != input->dims[3])
         return false;

      if (is_v8 && (kernel_size == 1 ||
                    (poperation->conv.stride_x == 2 && kernel_size > 8)))
         return false;
   } else if (weights->dims[3] != input->dims[3]) {
      /* No grouped convolutions. */
      return false;
   }

   /* Largest kernel measured to be correct on the A733. */
   if (is_v8 && kernel_size > 11)
      return false;

   /* strided_to_normal() only has the SAME padding of 3x3 and 5x5 kernels. */
   if (poperation->conv.stride_x == 2 && !poperation->conv.depthwise &&
       !poperation->conv.pointwise &&
       (poperation->conv.padding_top || poperation->conv.padding_bottom ||
        poperation->conv.padding_left || poperation->conv.padding_right) &&
       kernel_size != 3 && kernel_size != 5 &&
       !etna_ml_conv_native_stride2(screen, poperation))
      return false;

   return true;
}

/*
 * Whether the NN lowering honours the padding of this convolution. No padding
 * and TFLite's SAME padding always pass. Other amounts (a PAD folded into the
 * convolution) need the start offset that create_nn_config() programs from
 * the real padding on HW_V83, which a reshuffled stride does not use.
 */
bool
etna_ml_conv_padding_supported(struct etna_screen *screen,
                               const struct pipe_ml_operation *poperation)
{
   struct etna_core_info *info = etna_gpu_get_core_info(screen->npu);
   const struct pipe_tensor *input = poperation->input_tensors[0];
   const struct pipe_tensor *weights = poperation->conv.weight_tensor;
   unsigned top = poperation->conv.padding_top;
   unsigned bottom = poperation->conv.padding_bottom;
   unsigned left = poperation->conv.padding_left;
   unsigned right = poperation->conv.padding_right;

   if (!top && !bottom && !left && !right)
      return true;

   if (is_same_padding(input->dims[1], weights->dims[1], poperation->conv.stride_y, top, bottom) &&
       is_same_padding(input->dims[2], weights->dims[2], poperation->conv.stride_x, left, right))
      return true;

   if (screen->specs.nn_core_version != 8 ||
       !etna_core_has_feature(info, ETNA_FEATURE_FP_INIMAGE_POST_SCALE))
      return false;

   if (top > 8 || left > 8 || poperation->conv.pointwise)
      return false;

   return poperation->conv.stride_x == poperation->conv.stride_y &&
          (poperation->conv.stride_x == 1 ||
           (poperation->conv.stride_x == 2 && poperation->conv.depthwise) ||
           etna_ml_conv_native_stride2(screen, poperation));
}

static inline uint8_t
etna_tensor_zero_point(struct pipe_tensor *tensor)
{
   if (tensor->is_signed) {
      /*
       * Since the hardware only supports unsigned 8-bit integers, signed
       * tensors are shifted from the -128..127 range to 0..255 by adding 128
       * when uploading and subtracting 128 when downloading the tensor.
       * Tensor zero point and weight coefficients have to be adapted to
       * account for this.
       */
      assert(tensor->zero_point >= -128 && tensor->zero_point <= 127);
      return tensor->zero_point + 128;
   } else {
      assert(tensor->zero_point >= 0 && tensor->zero_point <= 255);
      return tensor->zero_point;
   }
}

void
etna_ml_lower_convolution(struct etna_ml_subgraph *subgraph,
                          const struct pipe_ml_operation *poperation,
                          struct etna_operation *operation)
{
   unsigned nn_core_version = subgraph->screen->specs.nn_core_version;

   /* TODO: Support stride_x != stride_y */
   assert(poperation->conv.stride_x == poperation->conv.stride_y);
   assert(poperation->type == PIPE_ML_OPERATION_TYPE_CONVOLUTION);

   operation->type = ETNA_JOB_TYPE_NN;
   operation->addition = false;
   operation->depthwise = poperation->conv.depthwise;
   operation->pointwise = poperation->conv.pointwise;
   operation->relu = poperation->conv.relu;
   operation->pooling_first_pixel = calc_pooling_first_pixel(subgraph, poperation);
   operation->native_stride2 = etna_ml_conv_native_stride2(subgraph->screen, poperation);
   operation->padding_same = poperation->conv.padding_top > 0 ||
                             poperation->conv.padding_bottom > 0 ||
                             poperation->conv.padding_left > 0 ||
                             poperation->conv.padding_right > 0;
   operation->stride = poperation->conv.stride_x;
   operation->padding_top = poperation->conv.padding_top;
   operation->padding_left = poperation->conv.padding_left;

   operation->input_count = 1;
   operation->input_width = poperation->input_tensors[0]->dims[1];
   operation->input_height = poperation->input_tensors[0]->dims[2];
   operation->input_channels = poperation->input_tensors[0]->dims[3];
   operation->input_zero_point = etna_tensor_zero_point(poperation->input_tensors[0]);
   operation->input_scale = poperation->input_tensors[0]->scale;

   operation->output_count = 1;
   operation->output_width = poperation->output_tensors[0]->dims[1];
   operation->output_height = poperation->output_tensors[0]->dims[2];
   operation->output_channels = poperation->output_tensors[0]->dims[3];
   operation->output_zero_point = etna_tensor_zero_point(poperation->output_tensors[0]);
   operation->output_scale = poperation->output_tensors[0]->scale;

   operation->has_clamp = poperation->conv.has_clamp;
   operation->clamp_min = poperation->conv.clamp_min;
   operation->clamp_max = poperation->conv.clamp_max;

   operation->has_sp_lut = poperation->conv.has_lut;
   if (operation->has_sp_lut) {
      operation->sp_pre_scale = poperation->conv.lut_pre_scale;
      operation->sp_pre_zero_point = poperation->conv.lut_pre_zero_point;
      memcpy(operation->lut, poperation->conv.lut_table, sizeof(operation->lut));
   }

   unsigned weight_size = poperation->conv.weight_tensor->dims[0] *
                          poperation->conv.weight_tensor->dims[1] *
                          poperation->conv.weight_tensor->dims[2] *
                          poperation->conv.weight_tensor->dims[3];
   operation->weight_tensor = malloc(weight_size);
   memcpy(operation->weight_tensor, poperation->conv.weight_tensor->data, weight_size);
   operation->weight_tensor_size = weight_size;
   operation->weight_width = poperation->conv.weight_tensor->dims[1];
   operation->weight_height = poperation->conv.weight_tensor->dims[2];
   operation->weight_zero_point = etna_tensor_zero_point(poperation->conv.weight_tensor);
   operation->weight_scale = poperation->conv.weight_tensor->scale;
   operation->weight_signed = poperation->conv.weight_tensor->is_signed;

   unsigned bias_size = poperation->conv.bias_tensor->dims[0] *
                        poperation->conv.bias_tensor->dims[1] *
                        poperation->conv.bias_tensor->dims[2] *
                        poperation->conv.bias_tensor->dims[3] *
                        sizeof(int32_t);
   operation->bias_tensor = malloc(bias_size);
   memcpy(operation->bias_tensor, poperation->conv.bias_tensor->data, bias_size);
   operation->bias_tensor_size = bias_size;

   if (operation->pointwise && operation->input_channels == 1)
      pointwise_to_2x2(subgraph, operation);

   if (operation->depthwise) {
      if (nn_core_version < 8) {
         if (operation->output_channels > 1 || operation->stride > 1) {
            if (operation->input_width < 8 && operation->input_width > 2)
               operation->pooling_first_pixel = false;
            expand_depthwise(subgraph, operation);
         }
      } else if (operation->output_channels > 1) {
         reorder_for_hw_depthwise(subgraph, operation);
      }
   }

   if (operation->stride > 1 && !operation->pooling_first_pixel && !operation->native_stride2)
      strided_to_normal(subgraph, operation);  /* This will already transpose if input_channels > 1 */
   else if (operation->input_channels > 1)
      transpose(subgraph, operation);

   operation->input_tensor_sizes[0] = operation->input_width *
                                      operation->input_height *
                                      operation->input_channels;

   operation->output_tensor_sizes[0] = operation->output_width *
                                       operation->output_height *
                                       operation->output_channels;

   if (poperation->conv.weight_tensor->scales) {
      struct etna_core_info *info = etna_gpu_get_core_info(subgraph->screen->npu);
      bool has_fp_post_scale = etna_core_has_feature(info, ETNA_FEATURE_FP_INIMAGE_POST_SCALE);

      assert(poperation->conv.weight_tensor->zero_points);

      if (nn_core_version >= 8 && has_fp_post_scale) {
         /* Native HW_V83 per-channel float32 post-scale (per_channel_post_mul = 1). */
         unsigned oc = operation->output_channels;
         operation->weight_scales = malloc(oc * sizeof(float));
         memcpy(operation->weight_scales, poperation->conv.weight_tensor->scales,
                oc * sizeof(float));
         operation->weight_scale = operation->weight_scales[0];
         operation->weight_zero_point = (operation->weight_signed ? 128 : 0) +
                                        poperation->conv.weight_tensor->zero_points[0];
      } else {
         float scale;
         uint8_t zero_point;

         ML_DBG("\nWARNING: The weights in this model are quantized using a per-channel scheme.\n"
                "The hardware doesn't support it natively, so it will be workarounded by requantizing\n"
                "on the fly, with a loss of accuracy. It is recommended to quantize the model with the\n"
                "per-tensor scheme. See https://ai.google.dev/edge/litert/models/quantization_spec.\n\n");

         calc_quantization(subgraph, poperation, operation, &scale, &zero_point);
         operation->weight_scale = scale;
         operation->weight_zero_point = zero_point;
         requantize_weights(subgraph, poperation, operation);
         requantize_bias(subgraph, poperation, operation);

         if (nn_core_version >= 8 && poperation->conv.depthwise)
            operation->input_channels = 1;
      }
   }
}

static float
compute_weight_scale_add(float input1_scale, float input2_scale)
{
   double scale_ratio = input1_scale / input2_scale;

   return (float) MAX2(scale_ratio, 1.0) / 255.0;
}

static uint8_t
compute_addition_offset(float input1_scale, float input2_scale, float weight_scale)
{
  double addition_offset = input1_scale / input2_scale;
  addition_offset /= weight_scale;
  return round(addition_offset + 0.0) * 1;
}

static uint8_t
compute_weight_add(float input1_scale, float input2_scale, float weight_scale)
{
   double weight = 1.0 / weight_scale;
   return round(weight + 0.0);
}

static uint32_t
compute_bias_add(float input1_scale, float input2_scale, uint8_t input1_zp, uint8_t input2_zp, float weight_scale)
{
   int zero_point_diff = input2_zp - input1_zp;
   double bias = zero_point_diff * input1_scale;
   bias /= weight_scale * input2_scale;

   double addition_offset = input1_scale / input2_scale;
   addition_offset /= weight_scale;
   addition_offset = round(addition_offset + 0.0) * 1;

   return (int) (round(bias) - round(addition_offset) * input2_zp);
}


static void
etna_ml_lower_add_v7(struct etna_ml_subgraph *subgraph,
                     const struct pipe_ml_operation *poperation,
                     struct etna_operation *operation)
{
   assert(poperation->type == PIPE_ML_OPERATION_TYPE_ADD);

   operation->type = ETNA_JOB_TYPE_NN;
   operation->addition = true;
   operation->relu = poperation->add.relu;
   operation->depthwise = false;
   operation->pointwise = false;
   operation->pooling_first_pixel = false;
   operation->padding_same = false;
   operation->stride = 1;

   operation->input_count = 2;
   operation->input_width = poperation->input_tensors[0]->dims[1];
   operation->input_height = poperation->input_tensors[0]->dims[2];
   operation->input_channels = poperation->input_tensors[0]->dims[3];
   operation->input_zero_point = etna_tensor_zero_point(poperation->input_tensors[0]);
   operation->input_scale = poperation->input_tensors[0]->scale;

   operation->input_tensor_sizes[0] = operation->input_width *
                                      operation->input_height *
                                      operation->input_channels;
   operation->input_tensor_sizes[1] = operation->input_width *
                                      operation->input_height *
                                      operation->input_channels;

   operation->output_count = 1;
   operation->output_width = poperation->output_tensors[0]->dims[1];
   operation->output_height = poperation->output_tensors[0]->dims[2];
   operation->output_channels = poperation->output_tensors[0]->dims[3];
   operation->output_zero_point = etna_tensor_zero_point(poperation->output_tensors[0]);
   operation->output_scale = poperation->output_tensors[0]->scale;

   operation->output_tensor_sizes[0] = operation->output_width *
                                       operation->output_height *
                                       operation->output_channels;

   operation->weight_tensor = calloc(1, 8);
   operation->weight_tensor_size = 8;
   operation->weight_width = 2;
   operation->weight_height = 2;
   operation->weight_zero_point = 0x0;
   operation->weight_scale = compute_weight_scale_add(poperation->input_tensors[1]->scale, poperation->input_tensors[0]->scale);
   operation->weight_signed = false;
   operation->addition_offset = compute_addition_offset(poperation->input_tensors[1]->scale, poperation->input_tensors[0]->scale, operation->weight_scale);

   uint8_t *weight_map = operation->weight_tensor;
   weight_map[0] = compute_weight_add(poperation->input_tensors[1]->scale, poperation->input_tensors[0]->scale, operation->weight_scale);

   operation->bias_tensor = calloc(1, 4);
   operation->bias_tensor_size = 4;
   int32_t *bias_map = (int32_t *)operation->bias_tensor;
   bias_map[0] = compute_bias_add(poperation->input_tensors[1]->scale, poperation->input_tensors[0]->scale,
                                  poperation->input_tensors[1]->zero_point, poperation->input_tensors[0]->zero_point,
                                  operation->weight_scale);
}

static void
etna_ml_lower_add_v8(struct etna_ml_subgraph *subgraph,
                     const struct pipe_ml_operation *poperation,
                     struct etna_operation *operation)
{
   bool subtract = poperation->type == PIPE_ML_OPERATION_TYPE_SUBTRACT;
   unsigned max_input_dim = (1 << 13) - 1;  /* in_image_x_size is 13 bits long */

   assert(poperation->type == PIPE_ML_OPERATION_TYPE_ADD ||
          poperation->type == PIPE_ML_OPERATION_TYPE_SUBTRACT);

   operation->type = ETNA_JOB_TYPE_NN;
   operation->addition = false;
   operation->relu = poperation->add.relu;
   operation->depthwise = false;
   operation->pointwise = false;
   operation->pooling_first_pixel = false;
   operation->padding_same = false;
   operation->stride = 1;

   unsigned input_width = poperation->input_tensors[0]->dims[1];
   unsigned input_height = poperation->input_tensors[0]->dims[2];
   unsigned input_channels = poperation->input_tensors[0]->dims[3];

   operation->input_count = 2;
   /* The reshaped forms below give the NN engine an output width of 1 (or an
    * input width of 3), which it runs slowly: on the A733 an ADD of
    * 56x56x24 took 1.77 ms that way against 0.34 ms on one Cortex-A55.
    * ADD is element-wise, so the plain 1x1 convolution over the two inputs
    * stacked as 2C channels is correct for any layout; use it whenever the
    * dimensions fit. */
   if (input_width <= max_input_dim && input_height <= max_input_dim) {
      operation->input_width = input_width;
      operation->input_height = input_height;
      operation->input_channels = (input_channels * 2) / 1;

      operation->output_width = input_width;
      operation->output_height = input_height;
      operation->output_channels = input_channels;

      operation->weight_width = 1;
      operation->weight_height = 1;
   } else if (input_width % 2 == 0 &&
       input_height * input_channels <= max_input_dim) {
      operation->input_width = 4;
      operation->input_height = input_height * input_channels;
      operation->input_channels = (input_width * 2) / 4;

      operation->output_width = 1;
      operation->output_height = poperation->output_tensors[0]->dims[2] * poperation->output_tensors[0]->dims[3];
      operation->output_channels = poperation->output_tensors[0]->dims[1];

      operation->weight_width = 1;
      operation->weight_height = operation->input_width;
   } else if (input_channels % 3 == 0 &&
              input_height * input_width <= max_input_dim) {
      operation->input_width = 3;
      operation->input_height = input_height * input_width;
      operation->input_channels = (input_channels * 2) / 3;

      operation->output_width = 1;
      operation->output_height = poperation->output_tensors[0]->dims[1] * poperation->output_tensors[0]->dims[2];
      operation->output_channels = poperation->output_tensors[0]->dims[3];

      operation->weight_width = 1;
      operation->weight_height = operation->input_width;
   } else {
      operation->input_width = input_width;
      operation->input_height = input_height;
      operation->input_channels = (input_channels * 2) / 1;

      operation->output_width = input_width;
      operation->output_height = input_height;
      operation->output_channels = input_channels;

      operation->weight_width = 1;
      operation->weight_height = 1;
   }

   operation->input_zero_point = etna_tensor_zero_point(poperation->input_tensors[0]);
   operation->input_scale = poperation->input_tensors[0]->scale;

   operation->input_tensor_sizes[0] = operation->input_width *
                                       operation->input_height *
                                       operation->input_channels /
                                       2;

   operation->input_tensor_sizes[1] = operation->input_width *
                                       operation->input_height *
                                       operation->input_channels /
                                       2;

   operation->output_count = 1;
   operation->output_zero_point = etna_tensor_zero_point(poperation->output_tensors[0]);
   operation->output_scale = poperation->output_tensors[0]->scale;

   operation->output_tensor_sizes[0] = operation->output_width *
                                       operation->output_height *
                                       operation->output_channels;

   float min = 1.0 * (poperation->input_tensors[1]->scale / poperation->input_tensors[0]->scale);
   float max = 1.0;

   if (subtract)
      min *= -1.0;

   calc_quant_params(min, max, &operation->weight_scale, &operation->weight_zero_point);

   unsigned kernel_size = operation->output_channels * operation->weight_width * operation->weight_height * operation->input_channels;
   operation->weight_tensor = calloc(1, kernel_size);
   operation->weight_tensor_size = kernel_size;
   uint8_t (*weight_map) = operation->weight_tensor;

   uint8_t first_weight = round(max / operation->weight_scale) + operation->weight_zero_point;
   uint8_t second_weight = round(min / operation->weight_scale);
   for(unsigned i = 0; i < kernel_size; i++) {
      if (i % (operation->weight_width * operation->weight_height * operation->input_channels + 1) == 0)
         weight_map[i] = first_weight;
      else if (i % (operation->weight_width * operation->weight_height * operation->input_channels + 1) == operation->output_channels)
         weight_map[i] = second_weight;
      else
         weight_map[i] = operation->weight_zero_point;
   }

   operation->bias_tensor = calloc(1, 4 * operation->output_channels);
   operation->bias_tensor_size = 4 * operation->output_channels;
   uint32_t *bias_map = (uint32_t *)operation->bias_tensor;
   uint8_t input_zero_point_1 = etna_tensor_zero_point(poperation->input_tensors[0]);
   uint8_t input_zero_point_2 = etna_tensor_zero_point(poperation->input_tensors[1]);
   int zero_point_diff = input_zero_point_1 - input_zero_point_2;
   double scale_factor = poperation->input_tensors[0]->scale * operation->weight_scale;
   double bias_scale = poperation->input_tensors[1]->scale / scale_factor;

   if (subtract)
      bias_scale *= -1.0;

   int bias = zero_point_diff * round(bias_scale);
   for(unsigned oc = 0; oc < operation->output_channels; oc++)
      bias_map[oc] = bias;
}

void
etna_ml_lower_add(struct etna_ml_subgraph *subgraph,
                  const struct pipe_ml_operation *poperation,
                  struct etna_operation *operation)
{
   unsigned nn_core_version = subgraph->screen->specs.nn_core_version;

   if (nn_core_version < 8)
      etna_ml_lower_add_v7(subgraph, poperation, operation);
   else
      etna_ml_lower_add_v8(subgraph, poperation, operation);
}

void
etna_ml_lower_fully_connected(struct etna_ml_subgraph *subgraph,
                              const struct pipe_ml_operation *poperation,
                              struct etna_operation *operation)
{
   assert(poperation->type == PIPE_ML_OPERATION_TYPE_FULLY_CONNECTED);

   operation->type = ETNA_JOB_TYPE_NN;
   operation->addition = false;
   operation->depthwise = false;
   operation->pointwise = false;
   operation->fully_connected = true;
   operation->relu = poperation->fcon.relu;
   operation->pooling_first_pixel = false;
   operation->padding_same = false;
   operation->stride = 1;

   operation->input_count = 1;
   operation->input_width = poperation->input_tensors[0]->dims[3];
   operation->input_height = 1;
   operation->input_channels = 1;
   operation->input_zero_point = etna_tensor_zero_point(poperation->input_tensors[0]);
   operation->input_scale = poperation->input_tensors[0]->scale;
   operation->input_tensor_sizes[0] = operation->input_width *
                                      operation->input_height *
                                      operation->input_channels;

   operation->output_count = 1;
   operation->output_width = 1;
   operation->output_height = 1;
   operation->output_channels = poperation->output_tensors[0]->dims[3];
   operation->output_zero_point = etna_tensor_zero_point(poperation->output_tensors[0]);
   operation->output_scale = poperation->output_tensors[0]->scale;
   operation->output_tensor_sizes[0] = operation->output_width *
                                       operation->output_height *
                                       operation->output_channels;

   unsigned fc_weight_size = poperation->conv.weight_tensor->dims[0] *
                              poperation->conv.weight_tensor->dims[1] *
                              poperation->conv.weight_tensor->dims[2] *
                              poperation->conv.weight_tensor->dims[3];
   operation->weight_tensor = malloc(fc_weight_size);
   memcpy(operation->weight_tensor, poperation->conv.weight_tensor->data, fc_weight_size);
   operation->weight_tensor_size = fc_weight_size;
   operation->weight_width = poperation->conv.weight_tensor->dims[3];
   operation->weight_height = 1;
   operation->weight_zero_point = etna_tensor_zero_point(poperation->conv.weight_tensor);
   operation->weight_scale = poperation->conv.weight_tensor->scale;
   operation->weight_signed = poperation->conv.weight_tensor->is_signed;

   unsigned fc_bias_size = poperation->conv.bias_tensor->dims[0] *
                           poperation->conv.bias_tensor->dims[1] *
                           poperation->conv.bias_tensor->dims[2] *
                           poperation->conv.bias_tensor->dims[3] *
                           sizeof(int32_t);
   operation->bias_tensor = malloc(fc_bias_size);
   memcpy(operation->bias_tensor, poperation->conv.bias_tensor->data, fc_bias_size);
   operation->bias_tensor_size = fc_bias_size;
}

void
etna_ml_calc_addition_sizes(unsigned *input_width, unsigned *input_height, unsigned *input_channels,
                            unsigned *output_width, unsigned *output_height, unsigned *output_channels)
{
   ML_DBG("addition input width %d channels %d\n", *input_width, *input_channels);

   unsigned channel_size = *input_width * *input_height;
   unsigned width = 0;
   if (channel_size % 128 == 0)
      width = 128;
   else if (channel_size % 64 == 0)
      width = 64;
   else if (channel_size % 32 == 0)
      width = 32;
   else {
      for (int i = 63; i > 0; i--) {
         if (channel_size % i == 0) {
            width = i;
            break;
         }
      }
   }

   *input_height = (*input_width * *input_height * *input_channels) / width;
   *input_width = width;
   *input_channels = 2;

   *output_height = *output_width * *output_height * *output_channels / width;
   *output_width = width;
   *output_channels = 1;
}

static unsigned
etna_ml_calculate_tiling(struct etna_screen *screen, const struct etna_operation *operation, unsigned *tile_width_out, unsigned *tile_height_out)
{
   unsigned nn_core_version = screen->specs.nn_core_version;
   if (nn_core_version == 7)
      return etna_ml_calculate_tiling_v7(screen, operation, tile_width_out, tile_height_out);
   else
      return etna_ml_calculate_tiling_v8(screen, operation, tile_width_out, tile_height_out);
}

/*
 * VIP SRAM caching on HW_V83.
 *
 * Layout and sizes follow the vendor network binaries (yolov5s, 69 NN jobs):
 * the first 96 KiB are never used for caches, the image cache comes first and
 * the kernel cache right after it. The kernel cache holds the header, the
 * coefficient streams and the biases, but not the SP lookup table behind
 * them; the vendor adds 0xc0 bytes and uses at least 0xa00.
 *
 * The image cache holds two full rows of tiles (a row is the whole image width
 * when the image is wider than one tile); one row is not enough, see below.
 *
 * ETNA_ML_V8_CACHE=both|kern|none limits what is cached, for debugging.
 */
#define V83_SRAM_CACHE_START  0x18000
#define V83_SRAM_CACHE_ALIGN  0x200
#define V83_KERNEL_CACHE_PAD  0xc0
#define V83_KERNEL_CACHE_MIN  0xa00

enum v8_cache_mode {
   V8_CACHE_NONE,
   V8_CACHE_KERNEL,
   V8_CACHE_BOTH,
};

static enum v8_cache_mode
get_v8_cache_mode(void)
{
   const char *env = getenv("ETNA_ML_V8_CACHE");

   if (env && !strcmp(env, "none"))
      return V8_CACHE_NONE;
   if (env && !strcmp(env, "kern"))
      return V8_CACHE_KERNEL;

   return V8_CACHE_BOTH;
}

static void
plan_sram_cache_v8(struct etna_nn_params *map, const struct etna_operation *operation,
                   bool is_v83, unsigned sram_size, unsigned coef_size)
{
   enum v8_cache_mode mode = is_v83 ? get_v8_cache_mode() : V8_CACHE_NONE;
   unsigned tile_x = map->out_image_tile_x_size;
   unsigned tile_y = map->out_image_tile_y_size;
   unsigned image_width = tile_x < map->out_image_x_size ? map->in_image_x_size : tile_x;
   unsigned image_size, kernel_size;

   map->image_caching_mode = SRAM_CACHE_MODE_NO_CACHE;
   map->kernel_caching_mode = SRAM_CACHE_MODE_NO_CACHE;
   map->kernel_pattern_msb = 0x0;
   map->kernel_pattern_low = 0x0;
   map->kernel_pattern_high = 0x0;
   map->image_cache_start_address = 0x0;
   map->image_cache_end_address = 0x0;
   map->kernel_cache_start_address = 0x0;
   map->kernel_cache_end_address = 0x0;

   if (mode == V8_CACHE_NONE)
      return;

   image_size = align((image_width + map->kernel_xy_size - 1) *
                      (tile_y + map->kernel_y_size - 1), 16);
   /* Room for two rows of tiles. With one, about one YOLOv8n invoke in 2000
    * gave a wrong result (errors in every output scale), also with every job
    * run alone; with two, none in 24000. Putting the kernel cache first did
    * not help, so the image cache does not just run over its end. */
   image_size = 2 * align(image_size * map->kernel_z_size, V83_SRAM_CACHE_ALIGN);

   if (operation->has_sp_lut)
      coef_size -= ETNA_ML_V8_SP_LUT_SIZE;
   kernel_size = align(coef_size + V83_KERNEL_CACHE_PAD, V83_SRAM_CACHE_ALIGN);
   kernel_size = MAX2(kernel_size, V83_KERNEL_CACHE_MIN);

   if (mode == V8_CACHE_KERNEL ||
       V83_SRAM_CACHE_START + image_size + kernel_size > sram_size)
      image_size = 0;

   if (V83_SRAM_CACHE_START + image_size + kernel_size > sram_size)
      return;

   if (image_size) {
      map->image_caching_mode = SRAM_CACHE_MODE_FULL_CACHE;
      map->image_cache_start_address = V83_SRAM_CACHE_START;
      map->image_cache_end_address = V83_SRAM_CACHE_START + image_size;
   }

   map->kernel_caching_mode = SRAM_CACHE_MODE_FULL_CACHE;
   map->kernel_cache_start_address = V83_SRAM_CACHE_START + image_size;
   map->kernel_cache_end_address = map->kernel_cache_start_address + kernel_size;

   /* The vendor sets both bits on every conv with a cache, including the ones
    * that overlap an independent job using the same SRAM range. Their meaning
    * is not confirmed: on the A733 the results were the same without them. */
   map->further6 |= NN_FURTHER6_SRAM;

   ML_DBG("v8 cache: image 0x%x-0x%x kernel 0x%x-0x%x\n",
          map->image_cache_start_address, map->image_cache_end_address,
          map->kernel_cache_start_address, map->kernel_cache_end_address);
}

static struct etna_bo *
create_nn_config(struct etna_ml_subgraph *subgraph, const struct etna_operation *operation, struct etna_bo *coefficients, unsigned coef_cache_size)
{
   struct etna_screen *screen = subgraph->screen;
   struct etna_core_info *info = etna_gpu_get_core_info(screen->npu);
   bool has_slice_stride = etna_core_has_feature(info, ETNA_FEATURE_NN_CMD_SUPPORT_SLICE);
   bool has_fp_post_scale = etna_core_has_feature(info, ETNA_FEATURE_FP_INIMAGE_POST_SCALE);
   unsigned nn_core_count = etna_ml_get_core_info(screen)->nn_core_count;
   unsigned nn_core_version = screen->specs.nn_core_version;
   unsigned oc_sram_size = etna_ml_get_core_info(screen)->on_chip_sram_size;
   struct etna_bo *bo = etna_ml_create_bo(screen, sizeof(struct etna_nn_params));
   unsigned input_width = operation->input_width;
   unsigned input_height = operation->input_height;
   unsigned input_channels = operation->input_channels;
   unsigned output_width = operation->output_width;
   unsigned output_height = operation->output_height;
   unsigned output_channels = operation->output_channels;
   unsigned weight_width = operation->weight_width;
   unsigned weight_height = operation->weight_height;

   if (operation->pointwise && input_channels == 1)
      weight_width = weight_height = 2;

   if (nn_core_version < 8 && operation->addition) {
      etna_ml_calc_addition_sizes(&input_width, &input_height, &input_channels,
                                  &output_width, &output_height, &output_channels);
   }

   if (operation->fully_connected) {
      unsigned original_input_width = input_width;
      input_width = 15;
      while (original_input_width % input_width)
         input_width--;
      unsigned original_input_height = original_input_width / input_width;
      input_height = 15;
      while (original_input_height % input_height)
         input_height--;
      input_channels = original_input_height / input_height;
      weight_width = input_width;
      weight_height = input_height;
   } else {
      SWAP(input_width, input_height);
      SWAP(output_width, output_height);
   }

   etna_bo_cpu_prep(bo, DRM_ETNA_PREP_WRITE);

   struct etna_nn_params *map = etna_bo_map(bo);
   map->layer_type = 0x0;
   map->no_z_offset = nn_core_version == 8;
   map->prelu = 0x0;
   map->nn_layer_flush = 0x1;
   map->brick_mode = 0x0;
   map->brick_distance = 0x0;
   map->relu = operation->relu;
   map->no_flush = nn_core_version == 8;
   map->rounding_mode = 0x1;
   map->partial_cache_data_unit = 0x0;

   if (nn_core_version == 8 && operation->depthwise)
      map->depthwise = 0x1;

   map->unused0 = 0x0;
   map->unused1 = 0x0;
   map->unused2 = 0x0;
   map->unused3 = 0x0;
   map->unused4 = 0x0;
   map->unused5 = 0x0;
   map->unused6 = 0x0;
   map->unused7_0 = 0x0;
   map->unused7_1 = 0x0;
   map->unused7_2 = 0x0;
   map->unused7_3 = 0x0;
   map->unused8 = 0x0;
   map->unused9 = 0x0;
   map->unused10 = 0x0;
   map->unused11 = 0x0;
   map->unused12 = 0x0;
   map->unused13 = 0x0;
   map->unused14 = 0x0;
   map->further1 = 0x0;
   map->further2 = 0x0;
   map->further3 = 0x3ffffff;
   map->further4 = 0x7f800000;
   map->further5 = 0xff800000;
   map->further6 = 0x0;
   map->further7 = 0x0;
   map->further8 = 0x0;
   if (has_fp_post_scale) {
      map->further2 = 0x00015000;
      map->further3 = 0x00000000;
      map->further6 = 0x00000004;
      memset(map->ext_pad, 0, sizeof(map->ext_pad));
      map->ext_pad[1] = 0x07ffffff;

      if (operation->has_sp_lut) {
         map->prelu = 0x1;
         map->unused12 = 0x2c000402u | ((uint32_t)operation->sp_pre_zero_point << 2);
         map->further2 = 0x80025000u;
         map->further4 = fui((float)(255 - (int)operation->sp_pre_zero_point));
         map->further5 = fui((float)(-(int)operation->sp_pre_zero_point));
         /* ALU function 7, run the Stream Processor program. Without it the
          * output is the plain convolution, clamped. */
         map->unused9 = 0xe;
      }
   }

   struct pipe_resource *input = etna_ml_get_resource(subgraph, operation->input_tensors[0]);
   unsigned offset = etna_ml_get_offset(subgraph, operation->input_tensors[0]);
   map->in_image_address = etna_bo_gpu_va(etna_buffer_resource(input)->bo) + offset;
   map->in_image_x_size = input_width;
   map->in_image_y_size = input_height;
   map->in_image_x_stride = input_width;
   map->in_image_y_stride = has_slice_stride ?
      input_width * input_height : input_height;
   map->in_image_data_type = ETNA_NN_INT8;
   map->in_image_data_type_bit_2 = ETNA_NN_INT8 >> 2;
   map->in_image_circular_buf_size = 0x0;
   map->in_image_circular_buf_end_addr_plus_1 = 0xFFFFFFFF >> 6;
   map->in_image_border_mode = 0x0;
   /* The padding must never be the maximum. */
   map->in_image_border_const = operation->max_pool ? 0 : operation->input_zero_point;

   if (has_fp_post_scale &&
       (operation->stride == 1 || operation->pooling_first_pixel || operation->native_stride2)) {
      /* Two's complement start offset, whose sign is in unused7_2 (x) and
       * unused7_3 (y): start padding_left/top pixels before the image. The
       * output size decides how far past the other edges the job reads. */
      unsigned x_offset = -operation->padding_left;
      unsigned y_offset = -operation->padding_top;

      map->in_image_x_offset = x_offset & 0x7;
      map->in_image_x_offset_bit_3 = (x_offset >> 3) & 0x1;
      map->unused7_2 = (x_offset >> 4) & 0x1;
      map->in_image_y_offset = y_offset & 0x7;
      map->in_image_y_offset_bit_3 = (y_offset >> 3) & 0x1;
      map->unused7_3 = (y_offset >> 4) & 0x1;

      /* Bit 4 (bit 30 of the word) selects stride 2. The vendor network
       * binaries also set 0xe, on the stride 1 convolutions as well; with
       * the rest of this descriptor that hangs the NPU. */
      if (operation->native_stride2)
         map->unused9 |= 0x10;
   } else if (operation->padding_same) {
      if (operation->stride == 1 && weight_width > 2) {

         if (weight_width < 5) {
            map->in_image_x_offset = 0x7;
            map->in_image_y_offset = 0x7;
         } else {
            map->in_image_x_offset = 0x6;
            map->in_image_y_offset = 0x6;
         }

         map->in_image_x_offset_bit_3 = 0x1;
         map->in_image_y_offset_bit_3 = 0x1;
         map->unused7_2 = nn_core_version == 8;
         map->unused7_3 = nn_core_version == 8;

      } else if (operation->stride == 2 &&
                 weight_width > 2 && weight_width <= input_width &&
                 (input_width < 5 || (operation->depthwise && (weight_width == 5 || input_width == 5)))) {

         if ((input_width <= 5 && weight_width < 5) ||
            (input_width > 5 && weight_width >= 5)) {
            map->in_image_x_offset = 0x7;
            map->in_image_y_offset = 0x7;
         } else {
            map->in_image_x_offset = 0x6;
            map->in_image_y_offset = 0x6;
         }

         map->in_image_x_offset_bit_3 = 0x1;
         map->in_image_y_offset_bit_3 = 0x1;
         map->unused7_2 = nn_core_version == 8;
         map->unused7_3 = nn_core_version == 8;
      } else if (nn_core_version == 8 && operation->stride == 2 &&
                 operation->pooling_first_pixel) {
         /* Stride 2 runs as a stride-1 job that keeps the first pixel of
          * every 2x2 block, so the image has to start padding_top/left pixels
          * before the input. With an even input size TFLite puts all of the
          * SAME padding at the bottom/right (padding_top 0, offset 0); with
          * an odd size (e.g. 75x75 and 19x19 in SSD MobileNet) a 3x3 kernel
          * starts one pixel early. Check X and Y independently for oddxenv. */
         if (operation->padding_left == 1) {
            map->in_image_x_offset = 0x7;
            map->in_image_x_offset_bit_3 = 0x1;
            map->unused7_2 = 1;
         }
         if (operation->padding_top == 1) {
            map->in_image_y_offset = 0x7;
            map->in_image_y_offset_bit_3 = 0x1;
            map->unused7_3 = 1;
         }
      }
   }

   struct pipe_resource *output = etna_ml_get_resource(subgraph, operation->output_tensors[0]);
   offset = etna_ml_get_offset(subgraph, operation->output_tensors[0]);
   map->out_image_address = etna_bo_gpu_va(etna_buffer_resource(output)->bo) + offset;
   map->out_image_x_size = output_width;
   map->out_image_y_size = output_height;
   map->out_image_z_size = output_channels;

   map->out_image_x_stride = map->out_image_x_size;
   map->out_image_y_stride = has_slice_stride ?
      map->out_image_x_size * map->out_image_y_size : map->out_image_y_size;

   /* in/out_image_y_stride are 16 bits. With slice strides (x * y) a plane
    * larger than 64 KiB (e.g. a 300x300 input) needs the high bits, which go
    * to further1: output in [31:16], input in [15:0], as in the vendor
    * HW_V83 network binaries. */
   if (has_slice_stride) {
      unsigned in_slice = input_width * input_height;
      unsigned out_slice = map->out_image_x_size * map->out_image_y_size;
      map->further1 = ((out_slice >> 16) << 16) | (in_slice >> 16);
   }

   map->out_image_data_type = ETNA_NN_INT8;
   map->out_image_data_type_bit_2 = ETNA_NN_INT8 >> 2;
   map->out_image_circular_buf_size = 0x0;
   map->out_image_circular_buf_end_addr_plus_1 = 0xFFFFFFFF >> 6;
   map->out_zero_point = operation->output_zero_point;

   if (operation->max_pool) {
      /* As in the vendor network binaries: a 3x3 window has an odd size
       * before the pooling, so that every window is whole. */
      map->pooling = ETNA_NN_POOLING_MAX;
      map->pooling_xy_size = operation->max_pool == 3;

      map->out_image_x_size = map->out_image_x_size * 2 + operation->max_pool - 2;
      map->out_image_y_size = map->out_image_y_size * 2 + operation->max_pool - 2;
   } else if (operation->pooling_first_pixel) {
      map->pooling = ETNA_NN_POOLING_FIRST_PIXEL;
      map->pooling_xy_size = 0x0;

      map->out_image_x_size *= 2;
      map->out_image_y_size *= 2;
   } else {
      map->pooling = ETNA_NN_POOLING_NON;
      map->pooling_xy_size = 0x1;

      /* The size is the one before the stride, the line and slice strides
       * stay those of the output tensor. */
      if (operation->native_stride2) {
         map->out_image_x_size *= 2;
         map->out_image_y_size *= 2;
      }
   }

   unsigned tile_x, tile_y;
   unsigned superblocks = etna_ml_calculate_tiling(screen, operation, &tile_x, &tile_y);
   map->out_image_tile_x_size = tile_x;
   map->out_image_tile_y_size = tile_y;

   map->kernel_address = etna_bo_gpu_va(coefficients) >> 6;
   map->kernel_xy_size = weight_width;
   map->kernel_y_size = weight_height;
   map->kernel_z_size = input_channels;
   map->kernel_z_size2 = 0x0;
   map->kernel_data_type = ETNA_NN_INT8;
   map->kernel_data_type_bit_2 = ETNA_NN_INT8 >> 2;
   map->kernel_direct_stream_from_VIP_sram = 0x0;

   map->coef_zero_point = operation->weight_zero_point;

   map->kernels_per_core = DIV_ROUND_UP(DIV_ROUND_UP(output_channels, nn_core_count), superblocks);

   unsigned image_cache_size;
   if (superblocks == 1) {
      /* No point in caching the input image if there is only one iteration */
      image_cache_size = 0;
   } else {
      unsigned in_image_tile_x_size = map->out_image_tile_x_size + weight_width - 1;
      unsigned in_image_tile_y_size = map->out_image_tile_y_size + weight_width - 1;
      image_cache_size = in_image_tile_x_size * in_image_tile_y_size;
      image_cache_size = align(image_cache_size, 16);
      image_cache_size *= input_channels;
      image_cache_size = align(image_cache_size, 128);
   }

   ML_DBG("coefficients_size 0x%x (%d) image_size 0x%x (%d)\n", coef_cache_size, coef_cache_size, image_cache_size, image_cache_size);

   map->kernel_cache_start_address = 0x800;

   /* Get all the image tiles in the cache, then use the rest for the kernels */
   if (map->kernel_cache_start_address + coef_cache_size + image_cache_size < oc_sram_size) {
      map->kernel_caching_mode = SRAM_CACHE_MODE_FULL_CACHE;
      map->kernel_pattern_msb = 0x0;
      map->kernel_pattern_low = 0x0;
      map->kernel_pattern_high = 0x0;
      map->kernel_cache_end_address = MAX2(MIN2(align(map->kernel_cache_start_address + coef_cache_size, 128), oc_sram_size), 0xa00);
   } else {
      /* Doesn't fit in the 512KB we have of on-chip SRAM */
      map->kernel_caching_mode = SRAM_CACHE_MODE_PARTIAL_CACHE;
      if (map->out_image_z_size >= 1024) {
         map->kernel_pattern_msb = 0x13;
         map->kernel_pattern_low = 0x80000;
         map->kernel_pattern_high = 0x0;
      } else if (map->out_image_z_size >= 512) {
         map->kernel_pattern_msb = 0x3d;
         map->kernel_pattern_low = 0x0;
         map->kernel_pattern_high = 0x2aaaaaa0;
      } else if (map->out_image_z_size >= 256) {
         map->kernel_pattern_msb = 0x3e;
         map->kernel_pattern_low = 0xffffaaaa;
         map->kernel_pattern_high = 0x7fffffff;
      } else if (map->out_image_z_size >= 160) {
         map->kernel_pattern_msb = 0x6;
         map->kernel_pattern_low = 0x7e;
         map->kernel_pattern_high = 0x0;
      } else {
         map->kernel_pattern_msb = 0x3f;
         map->kernel_pattern_low = 0xfffffffe;
         map->kernel_pattern_high = 0xffffffff;
      }
      if (map->kernel_cache_start_address + coef_cache_size >= oc_sram_size) {
         map->kernel_cache_end_address = oc_sram_size;
         image_cache_size = 0;
      } else if (image_cache_size > oc_sram_size) {
         image_cache_size = 0;
      } else
         map->kernel_cache_end_address = oc_sram_size - image_cache_size;
   }

   if (image_cache_size == 0) {
      map->image_caching_mode = SRAM_CACHE_MODE_NO_CACHE;
      map->image_cache_start_address = 0x0;
      map->image_cache_end_address = 0x800;
   } else {
      map->image_caching_mode = SRAM_CACHE_MODE_FULL_CACHE;
      if (image_cache_size >= map->kernel_cache_start_address) {
         map->image_cache_start_address = map->kernel_cache_end_address;
         map->image_cache_end_address = MIN2(map->image_cache_start_address + image_cache_size, oc_sram_size);
         ML_DBG("image_cache_end_address %d image_cache_start_address %d image_cache_size %d oc_sram_size %d\n", map->image_cache_end_address, map->image_cache_start_address, image_cache_size, oc_sram_size);
      } else {
         map->image_cache_start_address = 0x0;
         map->image_cache_end_address = 0x800;
      }
   }

   if (has_fp_post_scale && operation->has_clamp && !operation->has_sp_lut) {
      map->further4 = fui(operation->clamp_max);
      map->further5 = fui(operation->clamp_min);
   }

   if (nn_core_version == 8)
      plan_sram_cache_v8(map, operation, has_fp_post_scale, oc_sram_size, coef_cache_size);

   float out_scale = operation->has_sp_lut ? operation->sp_pre_scale : operation->output_scale;
   float conv_scale = (operation->input_scale * operation->weight_scale) / out_scale;
   uint32_t scale_bits = fui(conv_scale);
   unsigned shift;
   if (has_fp_post_scale) {
      /* HW_V83 cores with FP_INIMAGE_POST_SCALE take the raw IEEE-754 biased
       * exponent directly alongside the 23-bit mantissa in post_multiplier*.
       */
      shift = (scale_bits >> 23) & 0xff;
      map->post_shift_bit_7 = (shift >> 7) & 0x1;
   } else {
      /* Taken from https://github.com/pytorch/QNNPACK/blob/master/src/qnnpack/requantization.h#L130 */
      shift = 127 + 31 - 32 - (scale_bits >> 23);
      if (nn_core_version == 8)
         shift += 1;
      else
         shift += 16;
      map->post_shift_bit_7 = 0;
   }

   /* Divides by 2 * (post_shift - 18), rounding to nearest integer. If result doesn't fit in 8 bits, it is clamped to 255. galcore sets to 15 if INT8, to 0 if UINT8. */
   map->post_shift = shift & 0x1f;
   map->post_shift_bit_5_6 = (shift >> 5) & 0x3;

   /* Multiplies by (multiplier * 2^15) */
   if (nn_core_version == 8) {
      map->post_multiplier = scale_bits & 0x1;
      map->post_multiplier_1_to_6 = (scale_bits >> 1) & 0x3f;
      map->post_multiplier_7_to_14 = (scale_bits >> 7) & 0xff;
      map->post_multiplier_15_to_22 = (scale_bits >> 15) & 0xff;
   } else {
      map->post_multiplier = (scale_bits >> 8) & 0x1;
      map->post_multiplier_1_to_6 = (scale_bits >> 9) & 0x3f;
      map->post_multiplier_7_to_14 = (scale_bits >> 15) & 0xff;
   }

   map->per_channel_post_mul = operation->weight_scales ? 0x1 : 0x0;

   etna_bo_cpu_fini(bo);

   return bo;
}

static void
set_bo_range(struct etna_ml_subgraph *subgraph, unsigned tensor, unsigned min_size,
             struct etna_ml_bo_range *range)
{
   unsigned size = etna_ml_get_size(subgraph, tensor);

   range->bo = etna_buffer_resource(etna_ml_get_resource(subgraph, tensor))->bo;
   range->offset = etna_ml_get_offset(subgraph, tensor);
   /* Unknown size: the rest of the BO. */
   range->size = size ? MAX2(size, min_size) : 0;
}

void
etna_ml_compile_operation_nn(struct etna_ml_subgraph *subgraph, const struct etna_operation *operation,
                             struct etna_vip_instruction *instruction)
{
   unsigned nn_core_version = subgraph->screen->specs.nn_core_version;
   unsigned coef_cache_size;

   instruction->type = ETNA_JOB_TYPE_NN;
   instruction->has_sp_lut = operation->has_sp_lut;

   if (nn_core_version == 7)
      instruction->coefficients = etna_ml_create_coeffs_v7(subgraph, operation, &coef_cache_size);
   else
      instruction->coefficients = etna_ml_create_coeffs_v8(subgraph, operation, &coef_cache_size);

   struct pipe_resource *input = etna_ml_get_resource(subgraph, operation->input_tensors[0]);
   assert(input);
   pipe_resource_reference(&instruction->input, input);

   struct pipe_resource *output = etna_ml_get_resource(subgraph, operation->output_tensors[0]);
   assert(output);
   pipe_resource_reference(&instruction->output, output);

   instruction->configs[0] = create_nn_config(subgraph, operation, instruction->coefficients, coef_cache_size);
   instruction->input_offset = etna_ml_get_offset(subgraph, operation->input_tensors[0]);
   instruction->output_offset = etna_ml_get_offset(subgraph, operation->output_tensors[0]);

   /* The job reads input_width x input_height x input_channels bytes from
    * the first input; for an ADD/SUB lowered to a 1x1 convolution that
    * covers both inputs, which lie one after the other in the same BO. The
    * second input is recorded as well in case the tensor sizes say more. */
   set_bo_range(subgraph, operation->input_tensors[0],
                operation->input_width * operation->input_height * operation->input_channels,
                &instruction->reads[0]);
   instruction->num_reads = 1;
   if (operation->input_count > 1)
      set_bo_range(subgraph, operation->input_tensors[1],
                   operation->input_tensor_sizes[1],
                   &instruction->reads[instruction->num_reads++]);
   set_bo_range(subgraph, operation->output_tensors[0],
                operation->output_width * operation->output_height * operation->output_channels,
                &instruction->write);
}

static bool
bo_ranges_overlap(const struct etna_ml_bo_range *a, const struct etna_ml_bo_range *b)
{
   if (a->bo != b->bo)
      return false;

   uint64_t a_end = a->size ? (uint64_t)a->offset + a->size : UINT64_MAX;
   uint64_t b_end = b->size ? (uint64_t)b->offset + b->size : UINT64_MAX;

   return a->offset < b_end && b->offset < a_end;
}

/* Whether the job caches its input image or kernels in VIP SRAM. Every job
 * uses the same SRAM range, so two of them must not run at the same time. */
static bool
nn_job_uses_sram(const struct etna_vip_instruction *instruction)
{
   struct etna_bo *bo = instruction->configs[0];

   etna_bo_cpu_prep(bo, DRM_ETNA_PREP_READ);
   struct etna_nn_params *map = etna_bo_map(bo);
   bool sram = map->image_caching_mode != SRAM_CACHE_MODE_NO_CACHE ||
               map->kernel_caching_mode != SRAM_CACHE_MODE_NO_CACHE;
   etna_bo_cpu_fini(bo);
   return sram;
}

/* Whether NN job b must not run before NN job a has finished: b reads what a
 * writes (RAW), or b writes what a reads or writes (WAR, WAW). */
static bool
nn_job_depends(const struct etna_vip_instruction *a, const struct etna_vip_instruction *b)
{
   for (unsigned i = 0; i < b->num_reads; i++)
      if (bo_ranges_overlap(&b->reads[i], &a->write))
         return true;

   for (unsigned i = 0; i < a->num_reads; i++)
      if (bo_ranges_overlap(&b->write, &a->reads[i]))
         return true;

   return bo_ranges_overlap(&b->write, &a->write);
}

/* Whether everything that NN job b reads is exactly what job a writes. */
static bool
nn_job_reads_output_of(const struct etna_vip_instruction *a, const struct etna_vip_instruction *b)
{
   return b->num_reads == 1 && b->reads[0].bo == a->write.bo &&
          b->reads[0].offset == a->write.offset &&
          b->reads[0].size == a->write.size && a->write.size != 0;
}

static void
or_further6(struct etna_vip_instruction *instruction, uint32_t bits)
{
   struct etna_bo *bo = instruction->configs[0];

   etna_bo_cpu_prep(bo, DRM_ETNA_PREP_WRITE);
   struct etna_nn_params *map = etna_bo_map(bo);
   map->further6 |= bits;
   etna_bo_cpu_fini(bo);
}

/*
 * HW_V83 (v8 NN) job overlap.
 *
 * Instruction address + 1 lets the NN engine start the next job before this
 * one has finished; address + 0 followed by 0x10a4 = 0 makes it wait. Word 31
 * of the descriptor (further6) tells a job what to wait for. In the vendor
 * network binaries (1003 NN jobs) bit 12 is set exactly on the jobs that read
 * the previous NN job's output, and bit 11 on the first job after a non-NN
 * operation and on jobs that read the outputs of both N-1 and N-2 while N-1
 * overlapped. On the A733 bit 2 (Mesa's historic 0x4) must stay set: every
 * value without it hung the NPU on every job.
 *
 * Measured on the A733 with every job overlapped: further6 0x4 gives a
 * different, wrong MobileNetV2 result on every invoke; 0x1004 gives the
 * correct one on every invoke and is faster than running the jobs one after
 * another (6.32 ms against 6.51 ms).
 *
 * The rule here:
 *  - overlap consecutive NN jobs; the last NN job before a TP/CPU operation
 *    or the end of the batch uses address + 0, after which every earlier job
 *    has finished;
 *  - a job that depends on the previous one (RAW, WAR or WAW, by BO byte
 *    range) gets bit 12, so it starts after the previous job has finished;
 *    when it reads more than exactly that job's output (a concatenation, the
 *    two inputs of an addition) it also gets bit 11, as in the vendor
 *    binaries: with bit 12 alone it read the previous output too early;
 *  - a job that depends on an older job k that may still be running (job
 *    k + 1 neither had bit 12 nor followed an address + 0) ends the overlap
 *    before it: the previous job uses address + 0. With
 *    ETNA_MESA_DEBUG=npu_wait_older it keeps the overlap and gets bits 11
 *    and 12 instead (not yet tested on hardware);
 *  - independent jobs keep 0x4, unless one of the two uses the SRAM cache:
 *    all jobs cache at the same address, and two overlapped jobs with caches
 *    gave about one wrong YOLOv8n result in 6000 invokes. YOLOv8n is as fast
 *    without that overlap (25.9 ms).
 *
 * ETNA_MESA_DEBUG=npu_serial (and npu_no_batching) run every job with
 * address + 0; npu_parallel keeps address + 1 on every job with 0x4.
 */
void
etna_ml_nn_plan_overlap(struct etna_ml_subgraph *subgraph)
{
   struct etna_core_info *info = etna_gpu_get_core_info(subgraph->screen->npu);
   unsigned n = util_dynarray_num_elements(&subgraph->operations, struct etna_vip_instruction);
   struct etna_vip_instruction *ops = util_dynarray_begin(&subgraph->operations);

   if (subgraph->screen->specs.nn_core_version != 8 ||
       !etna_core_has_feature(info, ETNA_FEATURE_FP_INIMAGE_POST_SCALE))
      return;

   if (DBG_ENABLED(ETNA_DBG_NPU_SERIAL | ETNA_DBG_NPU_NO_BATCHING | ETNA_DBG_NPU_PARALLEL))
      return;

   /* started_after_prev[i]: job i - 1 has finished when job i starts. */
   bool *started_after_prev = calloc(n, sizeof(*started_after_prev));
   if (!started_after_prev)
      return;

   /* Every job up to and including this one has finished. */
   int finished = -1;

   for (unsigned i = 0; i < n; i++) {
      if (ops[i].type != ETNA_JOB_TYPE_NN) {
         finished = i;
         continue;
      }

      if (i == 0 || ops[i - 1].type != ETNA_JOB_TYPE_NN) {
         started_after_prev[i] = true;
         continue;
      }

      if (ops[i - 1].has_sp_lut || ops[i].has_sp_lut ||
          nn_job_uses_sram(&ops[i - 1]) || nn_job_uses_sram(&ops[i])) {
         ops[i - 1].nn_overlap = false;
         started_after_prev[i] = true;
         finished = i - 1;
         continue;
      }

      bool dep_prev = nn_job_depends(&ops[i - 1], &ops[i]);
      bool dep_older = false;
      for (int k = finished + 1; k < (int)i - 1 && !dep_older; k++)
         dep_older = !started_after_prev[k + 1] && nn_job_depends(&ops[k], &ops[i]);

      uint32_t further6 = NN_FURTHER6_V83;

      if (dep_older && !DBG_ENABLED(ETNA_DBG_NPU_WAIT_OLDER)) {
         ops[i - 1].nn_overlap = false;
         started_after_prev[i] = true;
         finished = i - 1;
      } else if (dep_older) {
         ops[i - 1].nn_overlap = true;
         further6 |= NN_FURTHER6_WAIT_OLDER | NN_FURTHER6_WAIT_PREV;
         started_after_prev[i] = true;
         finished = i - 1;
      } else {
         ops[i - 1].nn_overlap = true;
         if (dep_prev) {
            further6 |= NN_FURTHER6_WAIT_PREV;
            if (!nn_job_reads_output_of(&ops[i - 1], &ops[i]))
               further6 |= NN_FURTHER6_WAIT_OLDER;
            started_after_prev[i] = true;
         }
      }

      if (further6 != NN_FURTHER6_V83)
         or_further6(&ops[i], further6);

      ML_DBG("nn overlap: job %u depends on prev %d older %d, further6 0x%04x, job %u overlap %d\n",
             i, dep_prev, dep_older, further6, i - 1, ops[i - 1].nn_overlap);
   }

   free(started_after_prev);
}

void
etna_ml_emit_sp_lut_program(struct pipe_context *pctx)
{
   struct etna_cmd_stream *stream = etna_context(pctx)->stream;
   static const uint32_t sp_prog[7][2] = {
      { 0x00020002u, 0x00000000u },
      { 0x00000f07u, 0x00000000u },
      { 0x00000400u, 0x00000000u },
      { 0x08000000u, 0x0000493bu },
      { 0x00000000u, 0x00004a4bu },
      { 0x220325a2u, 0x00010005u },
      { 0x15951242u, 0x00001010u },
   };

   etna_set_state(stream, 0x0396c, 0x0);
   for (unsigned i = 0; i < ARRAY_SIZE(sp_prog); i++) {
      etna_set_state(stream, 0x03970, sp_prog[i][0]);
      etna_set_state(stream, 0x03974, sp_prog[i][1]);
   }
}

void
etna_ml_emit_operation_nn(struct pipe_context *pctx,
                          struct etna_ml_subgraph *subgraph,
                          struct etna_vip_instruction *operation,
                          unsigned idx)
{
   struct etna_context *ctx = etna_context(pctx);
   struct etna_cmd_stream *stream = ctx->stream;
   struct etna_core_info *info = etna_gpu_get_core_info(subgraph->screen->npu);

   if (etna_core_has_feature(info, ETNA_FEATURE_FP_INIMAGE_POST_SCALE)) {
      etna_set_state(stream, VIVS_GL_OCB_REMAP_START, 0x0);
      etna_set_state(stream, VIVS_GL_OCB_REMAP_END, 0x0);
      etna_set_state(stream, VIVS_GL_NN_CONFIG, 0x0493e040);
      etna_set_state(stream, 0x03968, 0x00451440);
      /* Bit 0 of the instruction address lets the NN engine start the
       * next job while this one is still running; etna_ml_nn_plan_overlap()
       * decides where that is safe. Otherwise "address + 0, then
       * 0x10a4 = 0", as the vendor does before a non-NN operation. */
      unsigned inst_offset = (DBG_ENABLED(ETNA_DBG_NPU_PARALLEL) || operation->nn_overlap) ? 1 : 0;
      etna_set_state_reloc(stream, VIVS_PS_NN_INST_ADDR, &(struct etna_reloc) {
         .bo = operation->configs[0],
         .flags = ETNA_RELOC_READ,
         .offset = inst_offset,
      });
      if (!inst_offset)
         etna_set_state(stream, VIVS_PS_UNK10A4, 0x0);
      return;
   }

   unsigned offset = idx + 1;
   unsigned nn_config = VIVS_GL_NN_CONFIG_NN_CORE_COUNT(0x0); /* This disables power control of NN cores and enables all of them */

   if (!DBG_ENABLED(ETNA_DBG_NPU_PARALLEL)) {
      nn_config |= VIVS_GL_NN_CONFIG_SMALL_BATCH;
      offset = 0;
   }

   etna_set_state(stream, VIVS_GL_OCB_REMAP_START, 0x0);
   etna_set_state(stream, VIVS_GL_OCB_REMAP_END, 0x0);

   etna_set_state(stream, VIVS_GL_NN_CONFIG, nn_config);
   etna_set_state_reloc(stream, VIVS_PS_NN_INST_ADDR, &(struct etna_reloc) {
      .bo = operation->configs[0],
      .flags = ETNA_RELOC_READ,
      .offset = offset,
   });
   etna_set_state(stream, VIVS_PS_UNK10A4, offset);
}
