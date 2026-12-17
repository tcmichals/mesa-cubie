/*
 * Copyright (c) 2023-2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "pipe-loader/pipe_loader.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/u_inlines.h"

#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/core/c/builtin_op_data.h"

/* TODO: Move to TfLiteAsyncKernel for zero-copy of buffers */

static bool fused_relu6_supported(TfLiteTensor *tensor);


enum teflon_debug_flags {
   TEFLON_DEBUG_VERBOSE = 1 << 1,
};

static const struct debug_named_value teflon_debug_flags[] = {
   {"verbose", TEFLON_DEBUG_VERBOSE, "Verbose logging."},
   DEBUG_NAMED_VALUE_END};

DEBUG_GET_ONCE_FLAGS_OPTION(debug_teflon, "TEFLON_DEBUG", teflon_debug_flags, 0)

static inline void
teflon_debug(const char *format, ...)
{
   if (unlikely(debug_get_option_debug_teflon() & TEFLON_DEBUG_VERBOSE)) {
      va_list ap;
      va_start(ap, format);
      _debug_vprintf(format, ap);
      va_end(ap);
   }
}

/*
 * Per-channel (per-axis) quantized convolution weights are not supported by
 * the etnaviv NN lowering. With TEFLON_PER_CHANNEL=requant, fold the
 * per-channel scales into one per-tensor scale (the largest one) when the
 * graph is loaded: w' = round((w - zp_c) * s_c / s_max), b' = round(b * s_c / s_max).
 * The channel with the largest scale stays exact; channels with a smaller
 * scale lose resolution, so check the accuracy (cosine against the CPU) before
 * using it for a model. Off by default.
 */
static bool
per_channel_requant_enabled(void)
{
   static int enabled = -1;

   if (enabled < 0) {
      const char *v = getenv("TEFLON_PER_CHANNEL");
      enabled = v && !strcmp(v, "requant");
   }
   return enabled;
}

static void
requantize_per_channel(struct pipe_tensor *weights, struct pipe_tensor *bias,
                       unsigned channels, bool depthwise)
{
   unsigned count = weights->dims[0] * weights->dims[1] * weights->dims[2] * weights->dims[3];
   unsigned inner = count / channels;
   float s_max = 0.0f, s_min = INFINITY;

   if (!weights->scales || !weights->data || weights->type_size != 1 ||
       channels == 0 || count % channels)
      return;

   for (unsigned c = 0; c < channels; c++) {
      s_max = MAX2(s_max, weights->scales[c]);
      s_min = MIN2(s_min, weights->scales[c]);
   }
   if (s_max <= 0.0f)
      return;

   for (unsigned i = 0; i < count; i++) {
      /* OHWI for convolutions (axis 0), 1HWC for depthwise (axis 3) */
      unsigned c = depthwise ? i % channels : i / inner;
      float ratio = weights->scales[c] / s_max;
      int zp = weights->zero_points ? weights->zero_points[c] : 0;
      int w = weights->is_signed ? (int)(int8_t)weights->data[i] : (int)weights->data[i];
      long v = lroundf((w - zp) * ratio);

      if (weights->is_signed)
         weights->data[i] = (uint8_t)(int8_t)CLAMP(v, -127, 127);
      else
         weights->data[i] = (uint8_t)CLAMP(v + 128, 0, 255);
   }

   if (bias && bias->data && bias->type_size == 4 && bias->scales) {
      int32_t *b = (int32_t *)bias->data;
      unsigned ref = 0;
      for (unsigned c = 0; c < channels; c++) {
         b[c] = (int32_t)lround((double)b[c] * weights->scales[c] / s_max);
         if (weights->scales[c] > 0.0f && weights->scales[ref] <= 0.0f)
            ref = c;
      }
      bias->scale = bias->scales[ref] / weights->scales[ref] * s_max;
      free(bias->scales);
      bias->scales = NULL;
      free(bias->zero_points);
      bias->zero_points = NULL;
      bias->zero_point = 0;
   }

   teflon_debug("teflon: per-channel weights requantized to scale %f (%u channels, smallest/largest scale %.3f)\n",
                s_max, channels, s_min / s_max);

   weights->scale = s_max;
   weights->zero_point = weights->is_signed ? 0 : 128;
   free(weights->scales);
   weights->scales = NULL;
   free(weights->zero_points);
   weights->zero_points = NULL;
}

struct teflon_delegate {
   TfLiteDelegate base;
   struct pipe_loader_device *dev;
   struct pipe_screen *screen;
   struct pipe_ml_device *ml_dev;
   struct pipe_tensor *tensors;
   unsigned tensor_count;

   /* Created at the first invoke and kept for the life of the delegate:
    * creating a context per invoke costs time on every inference. */
   struct pipe_context *context;
};

struct teflon_subgraph {
   struct pipe_ml_subgraph *base;

   unsigned *input_tensors;
   unsigned input_count;

   unsigned *output_tensors;
   unsigned output_count;
};

static void
calc_same_padding(unsigned input_size, unsigned filter_size, unsigned stride,
                  unsigned dilation, unsigned *pad_before, unsigned *pad_after)
{
   unsigned effective_filter = (filter_size - 1) * dilation + 1;
   unsigned output_size = (input_size + stride - 1) / stride;
   unsigned total = (output_size - 1) * stride + effective_filter;
   unsigned padding = total > input_size ? total - input_size : 0;
   *pad_before = padding / 2;
   *pad_after = padding - *pad_before;
}

static bool
tensor_is_per_tensor_q8(const TfLiteTensor *t)
{
   if (t->type != kTfLiteInt8 && t->type != kTfLiteUInt8)
      return false;
   if (!t->dims || t->dims->size < 1 || t->dims->size > 4)
      return false;
   for (int i = 0; i < t->dims->size; i++) {
      if (t->dims->data[i] <= 0)
         return false;
   }
   if (t->quantization.type != kTfLiteAffineQuantization || !t->quantization.params)
      return false;

   const TfLiteAffineQuantization *quant = (const TfLiteAffineQuantization *)t->quantization.params;
   return quant->scale && quant->scale->size == 1 && quant->scale->data[0] > 0.0f &&
          quant->zero_point && quant->zero_point->size == 1;
}

static bool
tensor_shapes_equal(const TfLiteTensor *a, const TfLiteTensor *b)
{
   if (!a->dims || !b->dims || a->dims->size != b->dims->size)
      return false;
   for (int i = 0; i < a->dims->size; i++) {
      if (a->dims->data[i] != b->dims->data[i])
         return false;
   }
   return true;
}

static inline uint8_t
quantize_to_npu_u8(double real_v, const struct pipe_tensor *dst)
{
   long q = lround(real_v / (double)dst->scale) + dst->zero_point;
   if (dst->is_signed) {
      q = CLAMP(q, -128, 127);
      return (uint8_t)(q + 128);
   }
   q = CLAMP(q, 0, 255);
   return (uint8_t)q;
}

static void
build_quantize_lut(uint8_t lut[256], const struct pipe_tensor *in, const struct pipe_tensor *out)
{
   int in_zp = in->zero_point + (in->is_signed ? 128 : 0);

   for (int u_in = 0; u_in < 256; u_in++) {
      double real_x = (double)(u_in - in_zp) * (double)in->scale;
      lut[u_in] = quantize_to_npu_u8(real_x, out);
   }
}

static void
build_logistic_lut(uint8_t lut[256], const struct pipe_tensor *in, const struct pipe_tensor *out)
{
   int in_zp = in->zero_point + (in->is_signed ? 128 : 0);

   for (int u_in = 0; u_in < 256; u_in++) {
      double real_x = (double)(u_in - in_zp) * (double)in->scale;
      double real_y = 1.0 / (1.0 + exp(-real_x));
      lut[u_in] = quantize_to_npu_u8(real_y, out);
   }
}

static void
build_silu_lut(uint8_t lut[256], const struct pipe_tensor *x,
               const struct pipe_tensor *y, const struct pipe_tensor *z)
{
   int x_zp = x->zero_point + (x->is_signed ? 128 : 0);
   int y_min = y->is_signed ? -128 : 0;
   int y_max = y->is_signed ? 127 : 255;

   for (int u_in = 0; u_in < 256; u_in++) {
      double real_x = (double)(u_in - x_zp) * (double)x->scale;
      double sig = 1.0 / (1.0 + exp(-real_x));
      long q_y = lround(sig / (double)y->scale) + y->zero_point;
      q_y = CLAMP(q_y, y_min, y_max);
      double real_y = (double)(q_y - y->zero_point) * (double)y->scale;
      lut[u_in] = quantize_to_npu_u8(real_x * real_y, z);
   }
}

static bool
tensor_in_int_array(const TfLiteIntArray *arr, int tensor_idx)
{
   if (!arr)
      return false;
   for (int i = 0; i < arr->size; i++) {
      if (arr->data[i] == tensor_idx)
         return true;
   }
   return false;
}

/*
 * The drivers compile weights and biases into the command stream, so both have
 * to be there and constant. TFLite allows a missing bias and weights that are
 * computed at run time.
 */
static bool
has_constant_weights(TfLiteContext *tf_context, TfLiteNode *node)
{
   if (node->inputs->size < 3)
      return false;

   for (unsigned i = 1; i < 3; i++) {
      int index = node->inputs->data[i];

      if (index < 0 ||
          tf_context->tensors[index].allocation_type != kTfLiteMmapRo ||
          tf_context->tensors[index].data.data == NULL)
         return false;
   }

   return true;
}

static bool
fill_operation(struct teflon_delegate *delegate, TfLiteContext *tf_context, TfLiteNode *node, TfLiteRegistration *node_registration, struct pipe_ml_operation *operation)
{
   struct pipe_tensor *tensors = delegate->tensors;

   operation->input_count = node->inputs->size;
   operation->input_tensors = calloc(operation->input_count, sizeof(void *));
   for (unsigned i = 0; i < node->inputs->size; i++)
      operation->input_tensors[i] = &tensors[node->inputs->data[i]];

   operation->output_count = node->outputs->size;
   operation->output_tensors = calloc(operation->output_count, sizeof(void *));
   for (unsigned i = 0; i < node->outputs->size; i++)
      operation->output_tensors[i] = &tensors[node->outputs->data[i]];

   switch (node_registration->builtin_code) {
   case kTfLiteBuiltinConv2d:
   case kTfLiteBuiltinDepthwiseConv2d: {
      if (!has_constant_weights(tf_context, node))
         return false;

      operation->type = PIPE_ML_OPERATION_TYPE_CONVOLUTION;
      operation->conv.weight_tensor = &tensors[node->inputs->data[1]];
      operation->conv.bias_tensor = &tensors[node->inputs->data[2]];
      if (operation->conv.weight_tensor->scales && per_channel_requant_enabled()) {
         bool dw = node_registration->builtin_code == kTfLiteBuiltinDepthwiseConv2d;
         struct pipe_tensor *w = operation->conv.weight_tensor;
         requantize_per_channel(w, operation->conv.bias_tensor,
                                dw ? w->dims[3] : w->dims[0], dw);
      }
      if (node_registration->builtin_code == kTfLiteBuiltinConv2d) {
         TfLiteConvParams *params = (TfLiteConvParams *)node->builtin_data;

         assert(params->activation == kTfLiteActNone ||
                params->activation == kTfLiteActRelu ||
                params->activation == kTfLiteActRelu6);
         operation->conv.dilation_width_factor = params->dilation_width_factor;
         operation->conv.dilation_height_factor = params->dilation_height_factor;
         operation->conv.stride_x = params->stride_width;
         operation->conv.stride_y = params->stride_height;
         if (params->padding == kTfLitePaddingSame) {
            struct pipe_tensor *in = operation->input_tensors[0];
            struct pipe_tensor *wt = &tensors[node->inputs->data[1]];
            calc_same_padding(in->dims[1], wt->dims[1], params->stride_height,
                              operation->conv.dilation_height_factor,
                              &operation->conv.padding_top, &operation->conv.padding_bottom);
            calc_same_padding(in->dims[2], wt->dims[2], params->stride_width,
                              operation->conv.dilation_width_factor,
                              &operation->conv.padding_left, &operation->conv.padding_right);
         }
         operation->conv.depthwise = false;
         operation->conv.relu = params->activation == kTfLiteActRelu ||
                                params->activation == kTfLiteActRelu6;

         if (params->activation == kTfLiteActRelu6)
            return fused_relu6_supported(&tf_context->tensors[node->outputs->data[0]]);

      } else {
         TfLiteDepthwiseConvParams *params = (TfLiteDepthwiseConvParams *)node->builtin_data;

         assert(params->activation == kTfLiteActNone ||
                params->activation == kTfLiteActRelu ||
                params->activation == kTfLiteActRelu6);
         operation->conv.dilation_width_factor = params->dilation_width_factor;
         operation->conv.dilation_height_factor = params->dilation_height_factor;
         operation->conv.stride_x = params->stride_width;
         operation->conv.stride_y = params->stride_height;
         if (params->padding == kTfLitePaddingSame) {
            struct pipe_tensor *in = operation->input_tensors[0];
            struct pipe_tensor *wt = &tensors[node->inputs->data[1]];
            calc_same_padding(in->dims[1], wt->dims[1], params->stride_height,
                              operation->conv.dilation_height_factor,
                              &operation->conv.padding_top, &operation->conv.padding_bottom);
            calc_same_padding(in->dims[2], wt->dims[2], params->stride_width,
                              operation->conv.dilation_width_factor,
                              &operation->conv.padding_left, &operation->conv.padding_right);
         }
         operation->conv.depthwise = true;
         operation->conv.relu = params->activation == kTfLiteActRelu ||
                                params->activation == kTfLiteActRelu6;

         if (params->activation == kTfLiteActRelu6)
            return fused_relu6_supported(&tf_context->tensors[node->outputs->data[0]]);
      }
      operation->conv.pointwise = operation->conv.weight_tensor->dims[1] == 1 &&
                                  operation->conv.weight_tensor->dims[2] == 1;

      /* check_concat_rescale_support() gave the output another quantization:
       * still saturate where the model does. */
      const TfLiteTensor *out_tf = &tf_context->tensors[node->outputs->data[0]];
      const struct pipe_tensor *out = operation->output_tensors[0];
      if (out_tf->params.scale > 0.0f && out->scale > 0.0f &&
          (out_tf->params.scale != out->scale || out_tf->params.zero_point != out->zero_point)) {
         float ratio = out_tf->params.scale / out->scale;
         int q_min = out_tf->type == kTfLiteInt8 ? INT8_MIN : 0;

         operation->conv.has_clamp = true;
         operation->conv.clamp_min = (q_min - out_tf->params.zero_point) * ratio;
         operation->conv.clamp_max = (q_min + 255 - out_tf->params.zero_point) * ratio;
      }
      break;
   }
   case kTfLiteBuiltinMaxPool2d:
      operation->pooling.type = PIPE_ML_POOLING_TYPE_MAX;
      __attribute__((fallthrough));
   case kTfLiteBuiltinAveragePool2d: {
      TfLitePoolParams *params = node->builtin_data;

      operation->type = PIPE_ML_OPERATION_TYPE_POOLING;

      /* No driver applies a fused activation to pooling. */
      if (params->activation != kTfLiteActNone)
         return false;

      /* Skip setting operation->pooling.type for PIPE_ML_POOLING_TYPE_AVG==0 */
      operation->pooling.filter_height = params->filter_height;
      operation->pooling.filter_width = params->filter_width;
      operation->pooling.stride_x = params->stride_width;
      operation->pooling.stride_y = params->stride_height;
      if (params->padding == kTfLitePaddingSame) {
         struct pipe_tensor *in = operation->input_tensors[0];
         calc_same_padding(in->dims[1], params->filter_height, params->stride_height,
                           1, &operation->pooling.padding_top, &operation->pooling.padding_bottom);
         calc_same_padding(in->dims[2], params->filter_width, params->stride_width,
                           1, &operation->pooling.padding_left, &operation->pooling.padding_right);
      }
      break;
   }
   case kTfLiteBuiltinAdd:
   case kTfLiteBuiltinSub: {
      TfLiteFusedActivation activation;

      if (node_registration->builtin_code == kTfLiteBuiltinAdd) {
         operation->type = PIPE_ML_OPERATION_TYPE_ADD;
         activation = ((TfLiteAddParams *)node->builtin_data)->activation;
      } else {
         operation->type = PIPE_ML_OPERATION_TYPE_SUBTRACT;
         activation = ((TfLiteSubParams *)node->builtin_data)->activation;
      }

      /* The NN engine can only clamp at zero; ReLU6 also needs the output
       * range to end at 6, other activations are not supported. */
      if (activation != kTfLiteActNone &&
          activation != kTfLiteActRelu &&
          activation != kTfLiteActRelu6)
         return false;

      operation->add.relu = activation == kTfLiteActRelu ||
                            activation == kTfLiteActRelu6;

      if (activation == kTfLiteActRelu6)
         return fused_relu6_supported(&tf_context->tensors[node->outputs->data[0]]);
      break;
   }
   case kTfLiteBuiltinConcatenation: {
      TfLiteConcatenationParams *params = node->builtin_data;

      if (params->activation != kTfLiteActNone)
         return false;

      operation->type = PIPE_ML_OPERATION_TYPE_CONCATENATION;
      operation->conc.axis = params->axis;
      break;
   }
   case kTfLiteBuiltinSplit:
      operation->type = PIPE_ML_OPERATION_TYPE_SPLIT;
      operation->split.axis = tf_context->tensors[node->inputs->data[0]].data.i32[0];
      break;
   case kTfLiteBuiltinPad: {
      int32_t *paddings;

      // Values tensor for non-zero padding not yet implemented
      if (node->inputs->size != 2)
         return false;

      paddings = tf_context->tensors[node->inputs->data[1]].data.data;

      if (tf_context->tensors[node->inputs->data[1]].type != kTfLiteInt32)
         return false;

      if (paddings[0] != 0 ||
          paddings[1] != 0)
         return false;

      operation->type = PIPE_ML_OPERATION_TYPE_PAD;
      operation->pad.before_x = paddings[2];
      operation->pad.after_x = paddings[3];
      operation->pad.before_y = paddings[4];
      operation->pad.after_y = paddings[5];
      operation->pad.before_z = paddings[6];
      operation->pad.after_z = paddings[7];
      break;
   }
   case kTfLiteBuiltinFullyConnected: {
      if (tf_context->tensors[node->inputs->data[0]].type != kTfLiteInt8 &&
          tf_context->tensors[node->inputs->data[0]].type != kTfLiteUInt8)
         return false;

      if (!has_constant_weights(tf_context, node))
         return false;

      operation->type = PIPE_ML_OPERATION_TYPE_FULLY_CONNECTED;
      operation->fcon.weight_tensor = &tensors[node->inputs->data[1]];
      operation->fcon.bias_tensor = &tensors[node->inputs->data[2]];

      TfLiteFullyConnectedParams *params = (TfLiteFullyConnectedParams *)node->builtin_data;

      if (params->activation != kTfLiteActNone &&
          params->activation != kTfLiteActRelu &&
          params->activation != kTfLiteActRelu6)
         return false;

      operation->fcon.relu = params->activation == kTfLiteActRelu ||
                             params->activation == kTfLiteActRelu6;

      if (params->activation == kTfLiteActRelu6)
         return fused_relu6_supported(&tf_context->tensors[node->outputs->data[0]]);
      break;
   }
   case kTfLiteBuiltinReshape: {
      int32_t *shape = tf_context->tensors[node->inputs->data[1]].data.data;

      operation->type = PIPE_ML_OPERATION_TYPE_RESHAPE;
      memcpy(operation->reshape.shape, shape, 4 * sizeof(*operation->reshape.shape));
      break;
   }
   case kTfLiteBuiltinRelu:
      operation->type = PIPE_ML_OPERATION_TYPE_RELU;
      break;
   case kTfLiteBuiltinAbs:
      operation->type = PIPE_ML_OPERATION_TYPE_ABSOLUTE;
      break;
   case kTfLiteBuiltinLogistic:
      operation->type = PIPE_ML_OPERATION_TYPE_LOGISTIC;
      break;
   case kTfLiteBuiltinQuantize: {
      if (node->inputs->size != 1 || node->outputs->size != 1)
         return false;
      const TfLiteTensor *in_tf = &tf_context->tensors[node->inputs->data[0]];
      const TfLiteTensor *out_tf = &tf_context->tensors[node->outputs->data[0]];
      if (!tensor_is_per_tensor_q8(in_tf) || !tensor_is_per_tensor_q8(out_tf) ||
          !tensor_shapes_equal(in_tf, out_tf))
         return false;
      operation->type = PIPE_ML_OPERATION_TYPE_LUT;
      build_quantize_lut(operation->lut.table, operation->input_tensors[0], operation->output_tensors[0]);
      break;
   }
   case kTfLiteBuiltinTranspose: {
      int32_t *perm = tf_context->tensors[node->inputs->data[1]].data.data;

      operation->type = PIPE_ML_OPERATION_TYPE_TRANSPOSE;
      memcpy(operation->transpose.perm, perm, 4 * sizeof(*operation->transpose.perm));
      break;
   }
   case kTfLiteBuiltinStridedSlice: {
      TfLiteStridedSliceParams *params = (TfLiteStridedSliceParams *)node->builtin_data;
      const TfLiteTensor *in_tf = &tf_context->tensors[node->inputs->data[0]];
      const TfLiteTensor *begin_tf = &tf_context->tensors[node->inputs->data[1]];
      const TfLiteTensor *end_tf = &tf_context->tensors[node->inputs->data[2]];
      const TfLiteTensor *strides_tf = &tf_context->tensors[node->inputs->data[3]];

      if (!params || !in_tf->dims || in_tf->dims->size != 4 ||
          params->ellipsis_mask || params->new_axis_mask || params->shrink_axis_mask ||
          !begin_tf->dims || begin_tf->dims->size != 1 || begin_tf->dims->data[0] != 4 ||
          !end_tf->dims || end_tf->dims->size != 1 || end_tf->dims->data[0] != 4 ||
          !strides_tf->dims || strides_tf->dims->size != 1 || strides_tf->dims->data[0] != 4 ||
          !begin_tf->data.i32 || !end_tf->data.i32 || !strides_tf->data.i32)
         return false;

      operation->type = PIPE_ML_OPERATION_TYPE_STRIDED_SLICE;
      for (int d = 0; d < 4; d++) {
         int dim = in_tf->dims->data[d];
         int s = strides_tf->data.i32[d];
         int b = (params->begin_mask & (1 << d)) ? 0 : begin_tf->data.i32[d];
         int e = (params->end_mask & (1 << d)) ? dim : end_tf->data.i32[d];

         if (b < 0)
            b += dim;
         if (e < 0)
            e += dim;
         if (s <= 0 || b < 0 || e > dim || b >= e)
            return false;

         operation->slice.begin[d] = b;
         operation->slice.end[d] = e;
         operation->slice.strides[d] = s;
      }
      break;
   }
   case kTfLiteBuiltinResizeNearestNeighbor: {
      TfLiteResizeNearestNeighborParams *params =
         (TfLiteResizeNearestNeighborParams *)node->builtin_data;

      if (params->align_corners)
         return false;

      operation->type = PIPE_ML_OPERATION_TYPE_RESIZE;
      break;
   }
   default:
      return false;
   }

   return true;
}

static bool
all_scales_equal(const TfLiteAffineQuantization *quant)
{
   float scale = quant->scale->data[0];
   int i;

   for (i = 1; i < quant->scale->size; i++) {
      if (quant->scale->data[i] != scale)
         return false;
   }

   return true;
}

static bool
all_zero_points_equal(const TfLiteAffineQuantization *quant)
{
   int zero_point = quant->zero_point->data[0];
   int i;

   for (i = 1; i < quant->zero_point->size; i++) {
      if (quant->zero_point->data[i] != zero_point)
         return false;
   }

   return true;
}

static size_t
tf_format_to_size(TfLiteType type)
{
   switch (type) {
   case kTfLiteFloat32:
      return sizeof(float);
   case kTfLiteFloat64:
      return sizeof(double);
   case kTfLiteInt8:
      return sizeof(int8_t);
   case kTfLiteUInt8:
      return sizeof(uint8_t);
   case kTfLiteInt16:
      return sizeof(int16_t);
   case kTfLiteUInt16:
      return sizeof(uint16_t);
   case kTfLiteInt32:
      return sizeof(int32_t);
   case kTfLiteUInt32:
      return sizeof(uint32_t);
   case kTfLiteInt64:
      return sizeof(int64_t);
   case kTfLiteUInt64:
      return sizeof(uint64_t);
   default:
      return 0;
   }
}

static unsigned
tensor_data_size(TfLiteTensor tensor)
{
   unsigned size = 1;

   for (int i = 0; i < tensor.dims->size; i++)
      size *= tensor.dims->data[i];

   return size * tf_format_to_size(tensor.type);
}

static void
fill_tensor(struct teflon_delegate *delegate, TfLiteContext *tf_context, struct pipe_tensor *tensor, unsigned index)
{
   TfLiteTensor tf_tensor = tf_context->tensors[index];

   if (tf_tensor.type == kTfLiteNoType)
      return; /* Placeholder tensor */

   if (tf_tensor.data.data) {
      unsigned size = tensor_data_size(tf_tensor);
      tensor->data = malloc(size);
      memcpy(tensor->data, tf_tensor.data.data, size);
   }

   tensor->type_size = tf_format_to_size(tf_tensor.type);
   tensor->index = index;
   for (int out_dim = 0; out_dim < 4; out_dim++) {
      int in_dim = tf_tensor.dims->size - 4 + out_dim;
      if (in_dim >= 0)
         tensor->dims[out_dim] = tf_tensor.dims->data[in_dim];
      else
         tensor->dims[out_dim] = 1;
   }

   if (tf_tensor.quantization.type == kTfLiteAffineQuantization) {
      const TfLiteAffineQuantization *quant = (const TfLiteAffineQuantization *)tf_tensor.quantization.params;
      tensor->scale = quant->scale->data[0];
      tensor->zero_point = quant->zero_point->data[0];

      /* Handle per-channel quantization */
      if (quant->scale->size > 1 && !all_scales_equal(quant)) {
         tensor->scales = calloc(quant->scale->size, sizeof(*tensor->scales));
         memcpy(tensor->scales, quant->scale->data, quant->scale->size * sizeof(*tensor->scales));

         tensor->zero_points = calloc(quant->scale->size, sizeof(*tensor->zero_points));
         if (quant->zero_point->size == quant->scale->size) {
            /* Same number of zero_points as scales - copy directly */
            memcpy(tensor->zero_points, quant->zero_point->data, quant->scale->size * sizeof(*tensor->zero_points));
         } else if (quant->zero_point->size == 1) {
            /* Single zero_point for all channels (common for symmetric quantization) - replicate it */
            for (int i = 0; i < quant->scale->size; i++) {
               tensor->zero_points[i] = quant->zero_point->data[0];
            }
         } else {
            /* Unexpected case - use first zero_point for all */
            fprintf(stderr, "teflon: WARNING: tensor %d has %d scales but %d zero_points, using first zero_point for all\n",
                    index, quant->scale->size, quant->zero_point->size);
            for (int i = 0; i < quant->scale->size; i++) {
               tensor->zero_points[i] = quant->zero_point->data[0];
            }
         }
      }
   }

   switch (tf_tensor.type) {
   case kTfLiteInt8:
   case kTfLiteInt16:
   case kTfLiteInt32:
   case kTfLiteInt64:
      tensor->is_signed = true;
      break;
   default:
      tensor->is_signed = false;
   }
}

static void
dump_graph(struct pipe_tensor *tensors, unsigned tensor_count, struct pipe_ml_operation *operations, unsigned operation_count)
{
   teflon_debug("\n");
   teflon_debug("teflon: compiling graph: %d tensors %d operations\n",
                tensor_count, operation_count);

   teflon_debug("%3s %-8s %3s %s %-12s\n", "idx", "scale", "zp", "has_data", "size");
   teflon_debug("=======================================\n");
   for (int i = 0; i < tensor_count; i++) {
      teflon_debug("%3d %6f %3x %-8s %dx%dx%dx%d\n",
                   tensors[i].index,
                   tensors[i].scale,
                   tensors[i].zero_point,
                   tensors[i].data == NULL ? "no" : "yes",
                   tensors[i].dims[0], tensors[i].dims[1], tensors[i].dims[2], tensors[i].dims[3]);
   }

   teflon_debug("\n");
   teflon_debug("%3s %-15s %-20s %-20s\n", "idx", "type", "inputs", "outputs");
   teflon_debug("==========================================================================\n");
   for (int i = 0; i < operation_count; i++) {
      teflon_debug("%3d ", i);

      switch (operations[i].type) {
      case PIPE_ML_OPERATION_TYPE_ADD:
         teflon_debug("%-15s ", "ADD");
         break;
      case PIPE_ML_OPERATION_TYPE_CONVOLUTION:
         if (operations[i].conv.has_lut)
            teflon_debug("%-15s ", operations[i].conv.depthwise ? "DWCONV+LUT" : "CONV+LUT");
         else
            teflon_debug("%-15s ", operations[i].conv.depthwise ? "DWCONV" : "CONV");
         break;
      case PIPE_ML_OPERATION_TYPE_CONCATENATION:
         teflon_debug("%-15s ", "CONCAT");
         break;
      case PIPE_ML_OPERATION_TYPE_POOLING:
         teflon_debug("%-15s ", "POOL");
         break;
      case PIPE_ML_OPERATION_TYPE_SPLIT:
         teflon_debug("%-15s ", "SPLIT");
         break;
      case PIPE_ML_OPERATION_TYPE_PAD:
         teflon_debug("%-15s ", "PAD");
         break;
      case PIPE_ML_OPERATION_TYPE_FULLY_CONNECTED:
         teflon_debug("%-15s ", "FCON");
         break;
      case PIPE_ML_OPERATION_TYPE_RESHAPE:
         teflon_debug("%-15s ", "RESHAPE");
         break;
      case PIPE_ML_OPERATION_TYPE_RELU:
         teflon_debug("%-15s ", "RELU");
         break;
      case PIPE_ML_OPERATION_TYPE_ABSOLUTE:
         teflon_debug("%-15s ", "ABS");
         break;
      case PIPE_ML_OPERATION_TYPE_LOGISTIC:
         teflon_debug("%-15s ", "LOG");
         break;
      case PIPE_ML_OPERATION_TYPE_SUBTRACT:
         teflon_debug("%-15s ", "SUB");
         break;
      case PIPE_ML_OPERATION_TYPE_TRANSPOSE:
         teflon_debug("%-15s ", "TRANSPOSE");
         break;
      case PIPE_ML_OPERATION_TYPE_STRIDED_SLICE:
         teflon_debug("%-15s ", "STRIDED_SLICE");
         break;
      case PIPE_ML_OPERATION_TYPE_RESIZE:
         teflon_debug("%-15s ", "RESIZE");
         break;
      case PIPE_ML_OPERATION_TYPE_LUT:
         teflon_debug("%-15s ", "LUT");
         break;
      }

      char *input_buf = ralloc_strdup(NULL, "");

      for (unsigned j = 0; j < operations[i].input_count; j++) {
         ralloc_asprintf_append(&input_buf, "%d", operations[i].input_tensors[j]->index);
         if (j < operations[i].input_count - 1)
            ralloc_asprintf_append(&input_buf, ",");
      }

      char *output_buf = ralloc_strdup(NULL, "");

      for (unsigned j = 0; j < operations[i].output_count; j++) {
         ralloc_asprintf_append(&output_buf, "%d", operations[i].output_tensors[j]->index);
         if (j < operations[i].output_count - 1)
            ralloc_asprintf_append(&output_buf, ",");
      }

      teflon_debug("%-20s %-20s\n", input_buf, output_buf);
      ralloc_free(input_buf);
      ralloc_free(output_buf);

   }
   teflon_debug("\n");
}

static void
free_operation(struct pipe_ml_operation *operation)
{
   free(operation->input_tensors);
   free(operation->output_tensors);
}

static bool
fill_supported_operation(struct teflon_delegate *delegate, TfLiteContext *tf_context,
                         TfLiteNode *node, TfLiteRegistration *registration,
                         struct pipe_ml_operation *operation)
{
   if (!fill_operation(delegate, tf_context, node, registration, operation)) {
      free_operation(operation);
      memset(operation, 0, sizeof(*operation));
      return false;
   }

   if (delegate->ml_dev->ml_operation_supported(delegate->ml_dev, operation))
      return true;

   if (registration->builtin_code == kTfLiteBuiltinLogistic &&
       node->inputs->size == 1 && node->outputs->size == 1) {
      const TfLiteTensor *in_tf = &tf_context->tensors[node->inputs->data[0]];
      const TfLiteTensor *out_tf = &tf_context->tensors[node->outputs->data[0]];
      if (tensor_is_per_tensor_q8(in_tf) && tensor_is_per_tensor_q8(out_tf) &&
          tensor_shapes_equal(in_tf, out_tf)) {
         operation->type = PIPE_ML_OPERATION_TYPE_LUT;
         build_logistic_lut(operation->lut.table, operation->input_tensors[0],
                            operation->output_tensors[0]);
         if (delegate->ml_dev->ml_operation_supported(delegate->ml_dev, operation))
            return true;
      }
   }

   free_operation(operation);
   memset(operation, 0, sizeof(*operation));
   return false;
}

static bool
match_silu_mul_pair(TfLiteContext *tf_context, TfLiteNode *mul_node,
                    TfLiteRegistration *mul_reg,
                    TfLiteNode *log_node, TfLiteRegistration *log_reg,
                    int *x_idx_out, int *y_idx_out)
{
   if (mul_reg->builtin_code != kTfLiteBuiltinMul ||
       log_reg->builtin_code != kTfLiteBuiltinLogistic)
      return false;
   if (mul_node->inputs->size != 2 || mul_node->outputs->size != 1 ||
       log_node->inputs->size != 1 || log_node->outputs->size != 1)
      return false;

   TfLiteMulParams *mp = (TfLiteMulParams *)mul_node->builtin_data;
   if (!mp || mp->activation != kTfLiteActNone)
      return false;

   int y_idx = log_node->outputs->data[0];
   int x_idx = log_node->inputs->data[0];
   int z_idx = mul_node->outputs->data[0];
   if (x_idx < 0 || y_idx < 0 || z_idx < 0 || x_idx == y_idx)
      return false;

   int a = mul_node->inputs->data[0];
   int b = mul_node->inputs->data[1];
   if (!((a == x_idx && b == y_idx) || (a == y_idx && b == x_idx)))
      return false;

   const TfLiteTensor *x_tf = &tf_context->tensors[x_idx];
   const TfLiteTensor *y_tf = &tf_context->tensors[y_idx];
   const TfLiteTensor *z_tf = &tf_context->tensors[z_idx];
   if (x_tf->data.data != NULL ||
       !tensor_is_per_tensor_q8(x_tf) ||
       !tensor_is_per_tensor_q8(y_tf) ||
       !tensor_is_per_tensor_q8(z_tf) ||
       !tensor_shapes_equal(x_tf, y_tf) ||
       !tensor_shapes_equal(x_tf, z_tf))
      return false;

   *x_idx_out = x_idx;
   *y_idx_out = y_idx;
   return true;
}

static bool
pad_fold_enabled(void)
{
   const char *disabled = getenv("TEFLON_NO_PAD_FOLD");

   return !(disabled && disabled[0] && strcmp(disabled, "0") != 0);
}

/*
 * Match PAD (height and width only, at most 3 pixels per side) followed by a
 * CONV_2D or DEPTHWISE_CONV_2D without padding of its own, as PyTorch exports
 * have for strided convolutions. The PAD fills with the zero point, like the
 * padding of the convolution does, so it can become that padding.
 */
static bool
match_pad_conv_pair(TfLiteContext *tf_context,
                    TfLiteNode *pad_node, TfLiteRegistration *pad_reg,
                    TfLiteNode *conv_node, TfLiteRegistration *conv_reg)
{
   TfLitePadding padding;

   if (!pad_fold_enabled() || pad_reg->builtin_code != kTfLiteBuiltinPad ||
       pad_node->inputs->size != 2 || pad_node->outputs->size != 1)
      return false;

   if (conv_reg->builtin_code == kTfLiteBuiltinConv2d && conv_node->builtin_data)
      padding = ((TfLiteConvParams *)conv_node->builtin_data)->padding;
   else if (conv_reg->builtin_code == kTfLiteBuiltinDepthwiseConv2d && conv_node->builtin_data)
      padding = ((TfLiteDepthwiseConvParams *)conv_node->builtin_data)->padding;
   else
      return false;

   if (padding != kTfLitePaddingValid || conv_node->inputs->size != 3 ||
       conv_node->inputs->data[0] != pad_node->outputs->data[0])
      return false;

   const TfLiteTensor *in = &tf_context->tensors[pad_node->inputs->data[0]];
   const TfLiteTensor *paddings = &tf_context->tensors[pad_node->inputs->data[1]];
   const TfLiteTensor *out = &tf_context->tensors[pad_node->outputs->data[0]];
   const TfLiteTensor *weights = &tf_context->tensors[conv_node->inputs->data[1]];

   if (!tensor_is_per_tensor_q8(in) || !tensor_is_per_tensor_q8(out) ||
       in->type != out->type || in->dims->size != 4 || in->data.data != NULL ||
       in->params.scale != out->params.scale ||
       in->params.zero_point != out->params.zero_point)
      return false;

   if (paddings->type != kTfLiteInt32 || paddings->allocation_type != kTfLiteMmapRo ||
       !paddings->data.i32 || paddings->bytes != 8 * sizeof(int32_t) ||
       !weights->dims || weights->dims->size != 4)
      return false;

   const int32_t *p = paddings->data.i32;
   if (p[0] != 0 || p[1] != 0 || p[6] != 0 || p[7] != 0)
      return false;

   for (int i = 2; i < 6; i++) {
      int filter_size = weights->dims->data[i / 2];
      if (p[i] < 0 || p[i] > 3 || p[i] >= filter_size)
         return false;
   }

   return true;
}

/* Make the convolution read the input of the PAD if the driver can do that. */
static bool
fold_pad_into_conv(struct teflon_delegate *delegate, TfLiteContext *tf_context,
                   TfLiteNode *pad_node, struct pipe_ml_operation *conv)
{
   const int32_t *p = tf_context->tensors[pad_node->inputs->data[1]].data.i32;
   struct pipe_tensor *inputs[3] = {
      &delegate->tensors[pad_node->inputs->data[0]],
      conv->input_tensors[1],
      conv->input_tensors[2],
   };
   struct pipe_ml_operation cand = *conv;

   assert(conv->input_count == 3);
   cand.input_tensors = inputs;
   cand.conv.padding_top = p[2];
   cand.conv.padding_bottom = p[3];
   cand.conv.padding_left = p[4];
   cand.conv.padding_right = p[5];

   if (!delegate->ml_dev->ml_operation_supported(delegate->ml_dev, &cand))
      return false;

   cand.input_tensors = conv->input_tensors;
   cand.input_tensors[0] = inputs[0];
   *conv = cand;

   return true;
}

static void *
partition_init(TfLiteContext *tf_context, const char *buffer, size_t length)
{
   const TfLiteDelegateParams *params = (const TfLiteDelegateParams *)buffer;
   struct teflon_delegate *delegate = (struct teflon_delegate *)params->delegate;
   int n_nodes = params->nodes_to_replace->size;
   struct pipe_ml_operation *operations = calloc(n_nodes, sizeof(*operations));
   int *part_prod = malloc(tf_context->tensors_size * sizeof(*part_prod));
   unsigned *part_cons = calloc(tf_context->tensors_size, sizeof(*part_cons));
   bool *skip_node = calloc(n_nodes, sizeof(*skip_node));
   bool *removed = calloc(n_nodes, sizeof(*removed));
   int *mul_x = malloc(n_nodes * sizeof(*mul_x));
   int *mul_y = malloc(n_nodes * sizeof(*mul_y));
   TfLiteNode **conv_pad = calloc(n_nodes, sizeof(*conv_pad));
   long start = 0, end = 0;

   assert(operations && part_prod && part_cons && skip_node && removed && mul_x && mul_y && conv_pad);
   for (int t = 0; t < tf_context->tensors_size; t++)
      part_prod[t] = -1;
   for (int i = 0; i < n_nodes; i++)
      mul_x[i] = mul_y[i] = -1;

   if (unlikely(debug_get_option_debug_teflon() & TEFLON_DEBUG_VERBOSE)) {
      struct timespec time;
      clock_gettime(CLOCK_MONOTONIC, &time);
      start = (long)time.tv_sec * 1000 + (long)time.tv_nsec / 1000000;
   }

   for (int i = 0; i < n_nodes; i++) {
      const int node_index = params->nodes_to_replace->data[i];
      TfLiteNode *node = NULL;
      TfLiteRegistration *reg = NULL;
      tf_context->GetNodeAndRegistration(tf_context, node_index, &node, &reg);
      for (int j = 0; j < node->inputs->size; j++) {
         int t = node->inputs->data[j];
         if (t >= 0)
            part_cons[t]++;
      }
      for (int j = 0; j < node->outputs->size; j++) {
         int t = node->outputs->data[j];
         if (t >= 0)
            part_prod[t] = i;
      }
   }

   for (int i = 0; i < n_nodes; i++) {
      const int node_index = params->nodes_to_replace->data[i];
      TfLiteNode *mul_node = NULL;
      TfLiteRegistration *mul_reg = NULL;
      tf_context->GetNodeAndRegistration(tf_context, node_index, &mul_node, &mul_reg);
      if (mul_reg->builtin_code != kTfLiteBuiltinMul || mul_node->inputs->size != 2)
         continue;

      for (int k = 0; k < 2; k++) {
         int y_cand = mul_node->inputs->data[k];
         if (y_cand < 0)
            continue;
         int prod_i = part_prod[y_cand];
         if (prod_i < 0)
            continue;
         TfLiteNode *log_node = NULL;
         TfLiteRegistration *log_reg = NULL;
         tf_context->GetNodeAndRegistration(tf_context, params->nodes_to_replace->data[prod_i],
                                            &log_node, &log_reg);
         int x_idx = -1, y_idx = -1;
         if (match_silu_mul_pair(tf_context, mul_node, mul_reg, log_node, log_reg, &x_idx, &y_idx)) {
            mul_x[i] = x_idx;
            mul_y[i] = y_idx;
            if (part_cons[y_idx] == 1 && !tensor_in_int_array(params->output_tensors, y_idx))
               skip_node[prod_i] = true;
            break;
         }
      }
   }

   /* Find the PADs that only feed a convolution of this partition. */
   for (int i = 0; i < n_nodes; i++) {
      TfLiteNode *conv_node = NULL, *pad_node = NULL;
      TfLiteRegistration *conv_reg = NULL, *pad_reg = NULL;
      tf_context->GetNodeAndRegistration(tf_context, params->nodes_to_replace->data[i],
                                         &conv_node, &conv_reg);
      if (conv_node->inputs->size < 1 || conv_node->inputs->data[0] < 0)
         continue;

      int t = conv_node->inputs->data[0];
      int prod_i = part_prod[t];
      if (prod_i < 0 || part_cons[t] != 1 || tensor_in_int_array(params->output_tensors, t))
         continue;

      tf_context->GetNodeAndRegistration(tf_context, params->nodes_to_replace->data[prod_i],
                                         &pad_node, &pad_reg);
      if (!match_pad_conv_pair(tf_context, pad_node, pad_reg, conv_node, conv_reg))
         continue;

      struct pipe_ml_operation conv = {0};
      if (fill_supported_operation(delegate, tf_context, conv_node, conv_reg, &conv) &&
          fold_pad_into_conv(delegate, tf_context, pad_node, &conv)) {
         conv_pad[i] = pad_node;
         skip_node[prod_i] = true;
      }
      free_operation(&conv);
   }

   unsigned op_count = 0;
   for (int i = 0; i < n_nodes; i++) {
      if (skip_node[i])
         continue;

      const int node_index = params->nodes_to_replace->data[i];
      TfLiteNode *delegated_node = NULL;
      TfLiteRegistration *delegated_node_registration = NULL;
      tf_context->GetNodeAndRegistration(tf_context, node_index, &delegated_node,
                                         &delegated_node_registration);

      if (mul_y[i] >= 0) {
         struct pipe_ml_operation *op = &operations[op_count++];
         op->type = PIPE_ML_OPERATION_TYPE_LUT;
         op->input_count = 1;
         op->input_tensors = calloc(1, sizeof(void *));
         op->input_tensors[0] = &delegate->tensors[mul_x[i]];
         op->output_count = 1;
         op->output_tensors = calloc(1, sizeof(void *));
         op->output_tensors[0] = &delegate->tensors[delegated_node->outputs->data[0]];
         build_silu_lut(op->lut.table, &delegate->tensors[mul_x[i]],
                        &delegate->tensors[mul_y[i]], op->output_tensors[0]);
      } else {
         struct pipe_ml_operation *op = &operations[op_count++];
         bool ret = fill_supported_operation(delegate, tf_context, delegated_node,
                                             delegated_node_registration, op);
         if (ret && conv_pad[i])
            ret = fold_pad_into_conv(delegate, tf_context, conv_pad[i], op);
         assert(ret);
      }
   }

   /* Pass 2: fuse CONV_2D(..., X) + LUT(X -> Z) into CONV+LUT when supported. */
   memset(part_cons, 0, tf_context->tensors_size * sizeof(*part_cons));
   for (unsigned i = 0; i < op_count; i++) {
      for (unsigned j = 0; j < operations[i].input_count; j++)
         part_cons[operations[i].input_tensors[j]->index]++;
   }

   for (unsigned i = 0; i < op_count; i++) {
      if (removed[i] || operations[i].type != PIPE_ML_OPERATION_TYPE_CONVOLUTION ||
          operations[i].conv.relu || operations[i].conv.has_lut ||
          operations[i].output_count != 1)
         continue;

      unsigned x_idx = operations[i].output_tensors[0]->index;
      if (part_cons[x_idx] != 1 || tensor_in_int_array(params->output_tensors, x_idx))
         continue;

      int lut_i = -1;
      for (unsigned j = i + 1; j < op_count; j++) {
         if (!removed[j] && operations[j].type == PIPE_ML_OPERATION_TYPE_LUT &&
             operations[j].input_count == 1 &&
             operations[j].input_tensors[0]->index == x_idx &&
             operations[j].output_count == 1) {
            lut_i = j;
            break;
         }
      }
      if (lut_i < 0)
         continue;

      struct pipe_tensor *x = operations[i].output_tensors[0];
      struct pipe_tensor *cand_out[1] = { operations[lut_i].output_tensors[0] };
      struct pipe_ml_operation cand = operations[i];
      cand.output_tensors = cand_out;
      cand.conv.has_lut = true;
      cand.conv.lut_pre_scale = x->scale;
      cand.conv.lut_pre_zero_point = (uint8_t)(x->zero_point + (x->is_signed ? 128 : 0));
      memcpy(cand.conv.lut_table, operations[lut_i].lut.table, sizeof(cand.conv.lut_table));

      if (delegate->ml_dev->ml_operation_supported(delegate->ml_dev, &cand)) {
         operations[i].conv.has_lut = true;
         operations[i].conv.lut_pre_scale = cand.conv.lut_pre_scale;
         operations[i].conv.lut_pre_zero_point = cand.conv.lut_pre_zero_point;
         memcpy(operations[i].conv.lut_table, cand.conv.lut_table,
                sizeof(operations[i].conv.lut_table));
         operations[i].output_tensors[0] = operations[lut_i].output_tensors[0];
         removed[lut_i] = true;
      }
   }

   unsigned compacted = 0;
   for (unsigned i = 0; i < op_count; i++) {
      if (removed[i]) {
         free_operation(&operations[i]);
      } else {
         if (compacted != i)
            operations[compacted] = operations[i];
         compacted++;
      }
   }
   op_count = compacted;

   free(part_prod);
   free(part_cons);
   free(skip_node);
   free(removed);
   free(mul_x);
   free(mul_y);
   free(conv_pad);

   if (debug_get_option_debug_teflon() & TEFLON_DEBUG_VERBOSE)
      dump_graph(delegate->tensors, tf_context->tensors_size, operations, op_count);

   struct pipe_ml_subgraph *subgraph;
   subgraph = delegate->ml_dev->ml_subgraph_create(delegate->ml_dev,
                                                   operations,
                                                   op_count);

   struct teflon_subgraph *tsubgraph = calloc(1, sizeof(*tsubgraph));
   tsubgraph->base = subgraph;

   tsubgraph->input_tensors = malloc(params->input_tensors->size * sizeof(*tsubgraph->input_tensors));
   for (int i = 0; i < params->input_tensors->size; i++) {
      unsigned tensor_idx = params->input_tensors->data[i];
      TfLiteTensor *tensor = &tf_context->tensors[tensor_idx];
      if (tensor->allocation_type == kTfLiteMmapRo)
         continue;
      tsubgraph->input_tensors[tsubgraph->input_count] = tensor_idx;
      tsubgraph->input_count++;
   }

   tsubgraph->output_count = params->output_tensors->size;
   tsubgraph->output_tensors = malloc(params->output_tensors->size * sizeof(*tsubgraph->output_tensors));
   memcpy(tsubgraph->output_tensors, params->output_tensors->data,
          params->output_tensors->size * sizeof(*tsubgraph->output_tensors));

   if (unlikely(debug_get_option_debug_teflon() & TEFLON_DEBUG_VERBOSE)) {
      struct timespec time;
      clock_gettime(CLOCK_MONOTONIC, &time);
      end = (long)time.tv_sec * 1000 + (long)time.tv_nsec / 1000000;
      teflon_debug("teflon: compiled graph, took %ld ms\n", (end - start));
   }

   for (unsigned i = 0; i < op_count; i++) {
      free_operation(&operations[i]);
   }
   free(operations);

   return tsubgraph;
}

static TfLiteStatus
partition_prepare(TfLiteContext *context, TfLiteNode *node)
{
   // TODO: If input size has changed, resize input, intermediate and output buffers

   return kTfLiteOk;
}

// De-allocates the per-node-and-Interpreter custom data.
static void
partition_free(TfLiteContext *tf_context, void *buffer)
{
   struct teflon_subgraph *tsubgraph = (struct teflon_subgraph *)buffer;
   struct pipe_ml_subgraph *subgraph = tsubgraph->base;

   subgraph->device->ml_subgraph_destroy(subgraph->device, subgraph);
   free(tsubgraph->input_tensors);
   free(tsubgraph->output_tensors);
   free(tsubgraph);
}

static TfLiteStatus
partition_invoke(TfLiteContext *tf_context, TfLiteNode *node)
{
   struct teflon_delegate *delegate = (struct teflon_delegate *)node->delegate;
   struct teflon_subgraph *tsubgraph = (struct teflon_subgraph *)node->user_data;
   struct pipe_ml_subgraph *subgraph = tsubgraph->base;
   struct pipe_context *context;
   long start = 0, end = 0;

   if (!delegate->context) {
      delegate->context = delegate->screen->context_create(delegate->screen, NULL, PIPE_CONTEXT_COMPUTE_ONLY);
      if (!delegate->context)
         return kTfLiteError;
   }
   context = delegate->context;

   if (unlikely(debug_get_option_debug_teflon() & TEFLON_DEBUG_VERBOSE)) {
      struct timespec time;
      clock_gettime(CLOCK_MONOTONIC, &time);
      start = (long)time.tv_sec * 1000 + (long)time.tv_nsec / 1000000;
   }

   void **buffers = malloc(tsubgraph->input_count * sizeof(*buffers));
   bool *is_signed = malloc(tsubgraph->input_count * sizeof(*is_signed));
   for (unsigned i = 0; i < tsubgraph->input_count; i++) {
      TfLiteTensor tf_tensor = tf_context->tensors[tsubgraph->input_tensors[i]];

      buffers[i] = tf_tensor.data.data;
      is_signed[i] = tf_tensor.type == kTfLiteInt8 ||
                     tf_tensor.type == kTfLiteInt16 ||
                     tf_tensor.type == kTfLiteInt32 ||
                     tf_tensor.type == kTfLiteInt64;
   }
   context->ml_subgraph_invoke(context, subgraph, tsubgraph->input_count, tsubgraph->input_tensors, buffers, is_signed);
   free(buffers);
   free(is_signed);

   buffers = malloc(tsubgraph->output_count * sizeof(*buffers));
   is_signed = malloc(tsubgraph->output_count * sizeof(*is_signed));
   for (unsigned i = 0; i < tsubgraph->output_count; i++) {
      TfLiteTensor tf_tensor = tf_context->tensors[tsubgraph->output_tensors[i]];

      buffers[i] = tf_tensor.data.data;
      is_signed[i] = tf_tensor.type == kTfLiteInt8 ||
                     tf_tensor.type == kTfLiteInt16 ||
                     tf_tensor.type == kTfLiteInt32 ||
                     tf_tensor.type == kTfLiteInt64;
   }
   context->ml_subgraph_read_output(context, subgraph, tsubgraph->output_count, tsubgraph->output_tensors, buffers, is_signed);
   free(buffers);
   free(is_signed);

   if (unlikely(debug_get_option_debug_teflon() & TEFLON_DEBUG_VERBOSE)) {
      struct timespec time;
      clock_gettime(CLOCK_MONOTONIC, &time);
      end = (long)time.tv_sec * 1000 + (long)time.tv_nsec / 1000000;
      teflon_debug("teflon: invoked graph, took %ld ms\n", (end - start));
   }

   return kTfLiteOk;
}

static const char *
tflite_builtin_op_name(TfLiteBuiltinOperator op)
{
   switch (op) {
   case kTfLiteBuiltinAdd:
      return "ADD";
   case kTfLiteBuiltinConcatenation:
      return "CONCAT";
   case kTfLiteBuiltinAveragePool2d:
      return "AVGPOOL";
   case kTfLiteBuiltinMaxPool2d:
      return "MAXPOOL";
   case kTfLiteBuiltinConv2d:
      return "CONV";
   case kTfLiteBuiltinDepthwiseConv2d:
      return "DWCONV";
   case kTfLiteBuiltinDequantize:
      return "DEQUANT";
   case kTfLiteBuiltinHardSwish:
      return "HSWISH";
   case kTfLiteBuiltinMul:
      return "MUL";
   case kTfLiteBuiltinPad:
      return "PAD";
   case kTfLiteBuiltinQuantize:
      return "QUANT";
   case kTfLiteBuiltinReshape:
      return "RESHAPE";
   case kTfLiteBuiltinSoftmax:
      return "SOFTMAX";
   case kTfLiteBuiltinSqueeze:
      return "SQUEEZE";
   case kTfLiteBuiltinFullyConnected:
      return "FC";
   case kTfLiteBuiltinMean:
      return "MEAN";
   case kTfLiteBuiltinStridedSlice:
      return "STRIDED_SLICE";
   case kTfLiteBuiltinResizeNearestNeighbor:
      return "RESIZE";
   case kTfLiteBuiltinSplit:
      return "SPLIT";
   case kTfLiteBuiltinRelu:
      return "RELU";
   case kTfLiteBuiltinAbs:
      return "ABS";
   case kTfLiteBuiltinLogistic:
      return "LOG";
   case kTfLiteBuiltinSub:
      return "SUB";
   case kTfLiteBuiltinTranspose:
      return "TRANSPOSE";
   default:
      return "unknown";
   }
}

static const char *
tflite_type_name(TfLiteType type)
{
   switch (type) {
   case kTfLiteNoType:
      return "no";
   case kTfLiteFloat32:
      return "f32";
   case kTfLiteUInt16:
      return "u16";
   case kTfLiteInt16:
      return "i16";
   case kTfLiteUInt32:
      return "u32";
   case kTfLiteInt32:
      return "i32";
   case kTfLiteUInt8:
      return "u8";
   case kTfLiteInt8:
      return "i8";
   default:
      return "??";
   }
}

static const char *
tflite_fused_activation_name(TfLiteFusedActivation activation)
{
   switch (activation) {
   case kTfLiteActRelu:
      return "ReLU";
   case kTfLiteActRelu6:
      return "ReLU6";
   default:
      return "unknown";
   }
}

static bool
fused_relu6_supported(TfLiteTensor *tensor)
{
   TfLiteAffineQuantization *affine;
   int quantized_max;

   switch (tensor->type) {
   case kTfLiteInt8:
      quantized_max = INT8_MAX;
      break;
   case kTfLiteUInt8:
      quantized_max = UINT8_MAX;
      break;
   default:
      return false;
   }

   assert(tensor->quantization.type == kTfLiteAffineQuantization);
   affine = (TfLiteAffineQuantization *)tensor->quantization.params;

   /* The NN engine applies ReLU6 as a clamp at zero plus saturation at the top
    * of the output range, so it matches TFLite when TFLite's upper clamp
    * (zero_point + round(6 / scale), see CalculateActivationRangeQuantized) is
    * at or above the largest code. Compare in integers: in float,
    * (255 - 0) * (6 / 255) can come out a few ulps above 6.0 and a valid
    * ReLU6 would be declined. Handle per-channel zero_point->size == 1. */
   for (int i = 0; i < affine->scale->size; i++) {
      int zp_idx = (affine->zero_point->size == 1) ? 0 : i;
      float scale = affine->scale->data[i];
      if (scale <= 0.0f)
         return false;
      if (affine->zero_point->data[zp_idx] + lroundf(6.0f / scale) < quantized_max)
         return false;
   }
   return true;
}

static bool
check_op_support(TfLiteDelegate *tf_delegate, TfLiteContext *tf_context, TfLiteNode *node, TfLiteRegistration *registration)
{
   struct teflon_delegate *delegate = (struct teflon_delegate *)tf_delegate;
   struct pipe_ml_operation operation = {0};
   bool supported = fill_supported_operation(delegate, tf_context, node, registration, &operation);

   free_operation(&operation);
   return supported;
}

static bool
check_silu_mul_support(struct teflon_delegate *delegate, TfLiteContext *tf_context,
                       TfLiteIntArray *plan, int i, TfLiteNode *mul_node,
                       TfLiteRegistration *mul_reg, const int *producer_node,
                       const unsigned *consumer_count, const bool *node_supported)
{
   if (mul_reg->builtin_code != kTfLiteBuiltinMul || mul_node->inputs->size != 2 ||
       mul_node->outputs->size != 1)
      return false;

   for (int k = 0; k < 2; k++) {
      int y_cand = mul_node->inputs->data[k];
      if (y_cand < 0 || consumer_count[y_cand] != 1)
         continue;
      int prod = producer_node[y_cand];
      if (prod < 0 || prod >= i || !node_supported[prod])
         continue;

      TfLiteNode *log_node = NULL;
      TfLiteRegistration *log_reg = NULL;
      tf_context->GetNodeAndRegistration(tf_context, plan->data[prod], &log_node, &log_reg);

      int x_idx = -1, y_idx = -1;
      if (!match_silu_mul_pair(tf_context, mul_node, mul_reg, log_node, log_reg, &x_idx, &y_idx))
         continue;

      struct pipe_tensor *in_ptr[1] = { &delegate->tensors[x_idx] };
      struct pipe_tensor *out_ptr[1] = { &delegate->tensors[mul_node->outputs->data[0]] };
      struct pipe_ml_operation probe = {
         .type = PIPE_ML_OPERATION_TYPE_LUT,
         .input_count = 1,
         .input_tensors = in_ptr,
         .output_count = 1,
         .output_tensors = out_ptr,
      };
      if (delegate->ml_dev->ml_operation_supported(delegate->ml_dev, &probe))
         return true;
   }

   return false;
}

static bool
check_pad_conv_support(struct teflon_delegate *delegate, TfLiteContext *tf_context,
                       TfLiteIntArray *plan, TfLiteNode *pad_node,
                       TfLiteRegistration *pad_reg, const int *consumer_node,
                       const unsigned *consumer_count)
{
   struct pipe_ml_operation conv = {0};
   TfLiteNode *conv_node = NULL;
   TfLiteRegistration *conv_reg = NULL;
   bool supported;

   if (pad_reg->builtin_code != kTfLiteBuiltinPad || pad_node->outputs->size != 1)
      return false;

   int t = pad_node->outputs->data[0];
   if (t < 0 || consumer_count[t] != 1)
      return false;

   tf_context->GetNodeAndRegistration(tf_context, plan->data[consumer_node[t]],
                                      &conv_node, &conv_reg);
   if (!match_pad_conv_pair(tf_context, pad_node, pad_reg, conv_node, conv_reg))
      return false;

   supported = fill_supported_operation(delegate, tf_context, conv_node, conv_reg, &conv) &&
               fold_pad_into_conv(delegate, tf_context, pad_node, &conv);
   free_operation(&conv);

   return supported;
}

/*
 * A PAD that is only supported as part of a convolution cannot produce its own
 * output. Leave it to the CPU when its tensor is needed outside the partition,
 * e.g. because it is also an output of the graph.
 */
static TfLiteStatus
drop_visible_pads(TfLiteContext *tf_context, TfLiteIntArray *supported_nodes,
                  const bool *pad_folded)
{
   TfLiteDelegateParams *partitions = NULL;
   int partition_count = 0;
   int kept = 0;

   TF_LITE_ENSURE_STATUS(tf_context->PreviewDelegatePartitioning(
      tf_context, supported_nodes, &partitions, &partition_count));

   for (int i = 0; i < supported_nodes->size; i++) {
      bool visible = false;

      if (pad_folded[i]) {
         TfLiteNode *node = NULL;
         TfLiteRegistration *reg = NULL;
         TF_LITE_ENSURE_STATUS(tf_context->GetNodeAndRegistration(
            tf_context, supported_nodes->data[i], &node, &reg));

         for (int j = 0; j < partition_count && !visible; j++)
            visible = tensor_in_int_array(partitions[j].output_tensors, node->outputs->data[0]);
      }

      if (!visible)
         supported_nodes->data[kept++] = supported_nodes->data[i];
   }
   supported_nodes->size = kept;

   return kTfLiteOk;
}

static bool
small_partitions_enabled(void)
{
   const char *enabled = getenv("TEFLON_KEEP_SMALL_PARTITIONS");

   return enabled && enabled[0] && strcmp(enabled, "0") != 0;
}

/*
 * heavy: the partition has an operation that is expensive on the CPU.
 * keep: it has to stay on the device. A convolution in another partition may
 * write the input of a CONCATENATION with the quantization of its output (see
 * check_concat_rescale_support()), which TFLite's kernel would misread.
 */
static void
inspect_partition(TfLiteContext *tf_context, const TfLiteDelegateParams *partition,
                  bool *heavy, bool *keep)
{
   *heavy = *keep = false;

   for (int i = 0; i < partition->nodes_to_replace->size; i++) {
      TfLiteNode *node = NULL;
      TfLiteRegistration *reg = NULL;

      if (tf_context->GetNodeAndRegistration(tf_context, partition->nodes_to_replace->data[i],
                                             &node, &reg) != kTfLiteOk) {
         *keep = true;
         return;
      }

      switch (reg->builtin_code) {
      case kTfLiteBuiltinConv2d:
      case kTfLiteBuiltinDepthwiseConv2d:
      case kTfLiteBuiltinFullyConnected:
      case kTfLiteBuiltinAveragePool2d:
      case kTfLiteBuiltinMaxPool2d:
      case kTfLiteBuiltinResizeNearestNeighbor:
         *heavy = *keep = true;
         break;
      case kTfLiteBuiltinConcatenation:
         *keep = true;
         break;
      default:
         break;
      }
   }
}

/*
 * Every partition copies its inputs to the device and its outputs back. For a
 * partition with only reshapes, slices, table lookups and the like, as in the
 * box decoding at the end of YOLOv8, the copies take longer than the operations
 * do on the CPU. Leave those to TFLite if the model has other partitions that
 * are worth it. A model with nothing else is delegated as it is.
 */
static TfLiteStatus
drop_small_partitions(TfLiteContext *tf_context, TfLiteIntArray *supported_nodes)
{
   TfLiteDelegateParams *partitions = NULL;
   int partition_count = 0;
   int heavy_count = 0;
   int kept = 0;

   TF_LITE_ENSURE_STATUS(tf_context->PreviewDelegatePartitioning(
      tf_context, supported_nodes, &partitions, &partition_count));

   bool *keep = calloc(MAX2(partition_count, 1), sizeof(*keep));
   assert(keep);
   for (int i = 0; i < partition_count; i++) {
      bool heavy;

      inspect_partition(tf_context, &partitions[i], &heavy, &keep[i]);
      heavy_count += heavy;
   }

   if (heavy_count > 0) {
      for (int i = 0; i < supported_nodes->size; i++) {
         bool drop = false;

         for (int j = 0; j < partition_count && !drop; j++)
            drop = !keep[j] && tensor_in_int_array(partitions[j].nodes_to_replace,
                                                    supported_nodes->data[i]);
         if (drop)
            teflon_debug("teflon: node %d left to the CPU (small partition)\n",
                         supported_nodes->data[i]);
         else
            supported_nodes->data[kept++] = supported_nodes->data[i];
      }
      supported_nodes->size = kept;
   }

   free(keep);
   return kTfLiteOk;
}

static bool
concat_rescale_enabled(void)
{
   const char *disabled = getenv("TEFLON_NO_CONCAT_RESCALE");

   return !(disabled && disabled[0] && strcmp(disabled, "0") != 0);
}

/* Whether tensor t is an output of the model, not just of a partition. */
static bool
is_model_output(TfLiteContext *tf_context, const TfLiteIntArray *plan, int t)
{
   TfLiteDelegateParams *partitions = NULL;
   int count = 0;

   /* With all nodes in one partition only the model outputs leave it. */
   if (tf_context->PreviewDelegatePartitioning(tf_context, plan, &partitions, &count) != kTfLiteOk)
      return true;

   for (int i = 0; i < count; i++)
      if (tensor_in_int_array(partitions[i].output_tensors, t))
         return true;

   return false;
}

/*
 * Drivers place the inputs of a CONCATENATION in its output as they are, so all
 * have to use the quantization of the output. When an input has another one and
 * comes from a delegated convolution that nothing else reads, let the
 * convolution write it with the quantization of the output.
 *
 * This also holds when the two end up in different partitions: both sides take
 * the quantization from delegate->tensors.
 */
static bool
check_concat_rescale_support(struct teflon_delegate *delegate, TfLiteContext *tf_context,
                             TfLiteIntArray *plan, TfLiteNode *node,
                             TfLiteRegistration *registration, const int *producer_node,
                             const unsigned *consumer_count, const bool *node_supported)
{
   if (registration->builtin_code != kTfLiteBuiltinConcatenation ||
       !concat_rescale_enabled() || node->outputs->size != 1)
      return false;

   const TfLiteTensor *out_tf = &tf_context->tensors[node->outputs->data[0]];
   const struct pipe_tensor *out = &delegate->tensors[node->outputs->data[0]];

   if (!tensor_is_per_tensor_q8(out_tf))
      return false;

   for (int i = 0; i < node->inputs->size; i++) {
      int t = node->inputs->data[i];
      TfLiteNode *conv_node = NULL;
      TfLiteRegistration *conv_reg = NULL;
      TfLiteFusedActivation activation;

      if (t < 0 || !tensor_is_per_tensor_q8(&tf_context->tensors[t]) ||
          tf_context->tensors[t].type != out_tf->type)
         return false;

      if (delegate->tensors[t].scale == out->scale &&
          delegate->tensors[t].zero_point == out->zero_point)
         continue;

      int p = producer_node[t];
      if (p < 0 || !node_supported[p] || consumer_count[t] != 1)
         return false;

      if (tf_context->GetNodeAndRegistration(tf_context, plan->data[p], &conv_node,
                                             &conv_reg) != kTfLiteOk)
         return false;

      if (conv_reg->builtin_code == kTfLiteBuiltinConv2d)
         activation = ((TfLiteConvParams *)conv_node->builtin_data)->activation;
      else if (conv_reg->builtin_code == kTfLiteBuiltinDepthwiseConv2d)
         activation = ((TfLiteDepthwiseConvParams *)conv_node->builtin_data)->activation;
      else
         return false;

      /* ReLU6 relies on the output range to end at 6. */
      if (activation != kTfLiteActNone && activation != kTfLiteActRelu)
         return false;

      if (is_model_output(tf_context, plan, t))
         return false;
   }

   struct pipe_tensor *saved = malloc(node->inputs->size * sizeof(*saved));
   assert(saved);
   for (int i = 0; i < node->inputs->size; i++) {
      struct pipe_tensor *in = &delegate->tensors[node->inputs->data[i]];

      saved[i] = *in;
      in->scale = out->scale;
      in->zero_point = out->zero_point;
   }

   bool supported = check_op_support((TfLiteDelegate *)delegate, tf_context, node, registration);

   if (!supported)
      for (int i = node->inputs->size - 1; i >= 0; i--)
         delegate->tensors[node->inputs->data[i]] = saved[i];
   free(saved);

   return supported;
}

static TfLiteStatus
PrepareDelegate(TfLiteContext *tf_context, TfLiteDelegate *tf_delegate)
{
   struct teflon_delegate *delegate = (struct teflon_delegate *)tf_delegate;
   TfLiteIntArray *plan;
   TfLiteNode *node;
   TF_LITE_ENSURE_STATUS(tf_context->GetExecutionPlan(tf_context, &plan));

   delegate->tensors = calloc(tf_context->tensors_size, sizeof(*delegate->tensors));

   for (int i = 0; i < tf_context->tensors_size; i++)
      fill_tensor(delegate, tf_context, &delegate->tensors[i], i);
   delegate->tensor_count = tf_context->tensors_size;

   int *producer_node = malloc(tf_context->tensors_size * sizeof(*producer_node));
   unsigned *consumer_count = calloc(tf_context->tensors_size, sizeof(*consumer_count));
   bool *node_supported = calloc(plan->size, sizeof(*node_supported));
   int *consumer_node = calloc(tf_context->tensors_size, sizeof(*consumer_node));
   bool *pad_folded = calloc(plan->size, sizeof(*pad_folded)); /* indexed like supported_nodes */
   unsigned pad_folded_count = 0;
   assert(producer_node && consumer_count && node_supported && consumer_node && pad_folded);
   for (int t = 0; t < tf_context->tensors_size; t++)
      producer_node[t] = -1;
   for (int p = 0; p < plan->size; p++) {
      TfLiteNode *pnode = NULL;
      TfLiteRegistration *preg = NULL;
      TF_LITE_ENSURE_STATUS(tf_context->GetNodeAndRegistration(
         tf_context, plan->data[p], &pnode, &preg));
      for (int j = 0; j < pnode->inputs->size; j++) {
         int t = pnode->inputs->data[j];
         if (t >= 0) {
            consumer_count[t]++;
            consumer_node[t] = p;
         }
      }
      for (int j = 0; j < pnode->outputs->size; j++) {
         int t = pnode->outputs->data[j];
         if (t >= 0)
            producer_node[t] = p;
      }
   }

   teflon_debug("%3s %-15s %3s %-11s %s\n", "idx", "type", "ver", "support", "inputs");
   teflon_debug("================================================================================================\n");

   // Get a list of supported nodes.
   TfLiteIntArray *supported_nodes = malloc(plan->size * sizeof(int) + sizeof(*supported_nodes));
   supported_nodes->size = plan->size;
   unsigned node_count = 0;
   for (int i = 0; i < plan->size; i++) {
      int node_index = plan->data[i];
      bool supported = false;
      TfLiteRegistration *registration;
      TF_LITE_ENSURE_STATUS(tf_context->GetNodeAndRegistration(
         tf_context, node_index, &node, &registration));

      supported = check_op_support(tf_delegate, tf_context, node, registration);
      if (!supported)
         supported = check_silu_mul_support(delegate, tf_context, plan, i, node,
                                            registration, producer_node,
                                            consumer_count, node_supported);
      if (!supported && check_pad_conv_support(delegate, tf_context, plan, node, registration,
                                               consumer_node, consumer_count)) {
         supported = true;
         pad_folded[node_count] = true;
         pad_folded_count++;
      }
      if (!supported)
         supported = check_concat_rescale_support(delegate, tf_context, plan, node, registration,
                                                  producer_node, consumer_count, node_supported);
      node_supported[i] = supported;

      teflon_debug("%3d %-15s v%-2d %-11s in:", node_index,
                   tflite_builtin_op_name(registration->builtin_code),
                   registration->version,
                   supported ? "supported" : "unsupported");
      for (int j = 0; j < node->inputs->size; j++) {
         teflon_debug(" %d(%s)", node->inputs->data[j],
                      tflite_type_name(tf_context->tensors[node->inputs->data[j]].type));
      }
      teflon_debug(" out:");
      for (int j = 0; j < node->outputs->size; j++) {
         teflon_debug(" %d(%s)", node->outputs->data[j],
                      tflite_type_name(tf_context->tensors[node->outputs->data[j]].type));
      }
      if (registration->builtin_code == kTfLiteBuiltinConv2d) {
         TfLiteConvParams *params = (TfLiteConvParams *)node->builtin_data;
         if (params->activation != kTfLiteActNone) {
            teflon_debug(" %s", tflite_fused_activation_name(params->activation));
         }
         if (registration->version >= 2 &&
             (params->dilation_width_factor > 1 || params->dilation_height_factor > 1)) {
            teflon_debug(" dil: %dx%d", params->dilation_width_factor, params->dilation_height_factor);
         }
      }
      if (registration->builtin_code == kTfLiteBuiltinDepthwiseConv2d) {
         TfLiteDepthwiseConvParams *params = (TfLiteDepthwiseConvParams *)node->builtin_data;
         if (params->activation != kTfLiteActNone) {
            teflon_debug(" %s", tflite_fused_activation_name(params->activation));
         }
         if (registration->version >= 2 &&
             (params->dilation_width_factor > 1 || params->dilation_height_factor > 1)) {
            teflon_debug(" dil: %dx%d", params->dilation_width_factor, params->dilation_height_factor);
         }
      }
      teflon_debug("\n");

      if (supported)
         supported_nodes->data[node_count++] = node_index;
   }
   supported_nodes->size = node_count;

   if (pad_folded_count)
      TF_LITE_ENSURE_STATUS(drop_visible_pads(tf_context, supported_nodes, pad_folded));

   if (!small_partitions_enabled())
      TF_LITE_ENSURE_STATUS(drop_small_partitions(tf_context, supported_nodes));

   TfLiteRegistration registration;

   registration.init = partition_init;
   registration.free = partition_free;
   registration.prepare = partition_prepare;
   registration.invoke = partition_invoke;

   registration.profiling_string = NULL;
   registration.builtin_code = kTfLiteBuiltinDelegate;
   registration.version = 1;
   registration.registration_external = NULL;
   registration.custom_name = "Teflon Delegate";

   // Replace supported subgraphs.
   TfLiteStatus status = tf_context->ReplaceNodeSubsetsWithDelegateKernels(
      tf_context,
      registration,
      supported_nodes,
      tf_delegate);

   free(supported_nodes);
   free(producer_node);
   free(consumer_count);
   free(node_supported);
   free(consumer_node);
   free(pad_folded);

   return status;
}

static TfLiteStatus
CopyFromBufferHandle(TfLiteContext *context,
                     TfLiteDelegate *delegate,
                     TfLiteBufferHandle buffer_handle,
                     TfLiteTensor *tensor)
{
   return kTfLiteOk;
}

static void
FreeBufferHandle(TfLiteContext *context,
                 TfLiteDelegate *delegate,
                 TfLiteBufferHandle *handle)
{
}

TfLiteDelegate *tflite_plugin_create_delegate(char **options_keys,
                                              char **options_values,
                                              size_t num_options,
                                              void (*report_error)(const char *));

void tflite_plugin_destroy_delegate(TfLiteDelegate *delegate);

static struct pipe_loader_device *
find_accel_device()
{
   struct pipe_loader_device *device = NULL;
   struct pipe_loader_device **devs;

   int n = pipe_loader_accel_probe(NULL, 0);
   devs = (struct pipe_loader_device **)malloc(sizeof(*devs) * n);
   pipe_loader_accel_probe(devs, n);

   for (int i = 0; i < n; i++) {
      if (strstr("rocket", devs[i]->driver_name) ||
          strstr("ethosu", devs[i]->driver_name))
         device = devs[i];
      else
         pipe_loader_release(&devs[i], 1);
   }
   free(devs);

   return device;
}

static struct pipe_loader_device *
find_drm_device()
{
   struct pipe_loader_device *device = NULL;
   struct pipe_loader_device **devs;

   int n = pipe_loader_probe(NULL, 0, false);
   devs = (struct pipe_loader_device **)malloc(sizeof(*devs) * n);
   pipe_loader_probe(devs, n, false);

   for (int i = 0; i < n; i++) {
      if (strstr("etnaviv", devs[i]->driver_name))
         device = devs[i];
      else
         pipe_loader_release(&devs[i], 1);
   }
   free(devs);

   return device;
}

__attribute__((visibility("default"))) TfLiteDelegate *
tflite_plugin_create_delegate(char **options_keys,
                              char **options_values,
                              size_t num_options,
                              void (*report_error)(const char *))
{
   struct teflon_delegate *delegate = (struct teflon_delegate *)calloc(1, sizeof(*delegate));
   struct pipe_loader_device **devs;

   delegate->base.flags = kTfLiteDelegateFlagsAllowDynamicTensors | kTfLiteDelegateFlagsRequirePropagatedShapes;
   delegate->base.Prepare = &PrepareDelegate;
   delegate->base.CopyFromBufferHandle = &CopyFromBufferHandle;
   delegate->base.FreeBufferHandle = &FreeBufferHandle;

   int n = pipe_loader_probe(NULL, 0, false);
   devs = (struct pipe_loader_device **)malloc(sizeof(*devs) * n);
   pipe_loader_probe(devs, n, false);

   delegate->dev = find_accel_device();
   if (delegate->dev == NULL)
      delegate->dev = find_drm_device();

   if (delegate->dev == NULL) {
      fprintf(stderr, "Couldn't open kernel device\n");
      return NULL;
   }

   teflon_debug("Teflon delegate: loaded %s driver\n", delegate->dev->driver_name);

   delegate->screen = pipe_loader_create_screen(delegate->dev, false);
   delegate->ml_dev = delegate->screen->get_ml_device(delegate->screen);

   return &delegate->base;
}

__attribute__((visibility("default"))) void
tflite_plugin_destroy_delegate(TfLiteDelegate *tf_delegate)
{
   struct teflon_delegate *delegate = (struct teflon_delegate *)tf_delegate;

   if (tf_delegate == NULL) {
      fprintf(stderr, "tflite_plugin_destroy_delegate: NULL delegate!\n");
      return;
   }

   for (int i = 0; i < delegate->tensor_count; i++) {
      if (delegate->tensors[i].scales)
         free(delegate->tensors[i].scales);

      if (delegate->tensors[i].zero_points)
         free(delegate->tensors[i].zero_points);

      if (delegate->tensors[i].data)
         free(delegate->tensors[i].data);
   }
   free(delegate->tensors);

   if (delegate->context)
      delegate->context->destroy(delegate->context);

   delegate->screen->destroy(delegate->screen);
   pipe_loader_release(&delegate->dev, 1);
   free(delegate);
}
