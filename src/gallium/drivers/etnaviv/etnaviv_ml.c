/*
 * Copyright (c) 2023-2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "pipe/p_state.h"
#include <sys/time.h>

#include "util/os_time.h"
#include "util/u_inlines.h"

#include "etnaviv_context.h"
#include "etnaviv_debug.h"
#include "etnaviv_emit.h"
#include "etnaviv_ml_nn.h"
#include "etnaviv_ml_sh.h"
#include "etnaviv_ml_tp.h"
#include "etnaviv_ml.h"
#include "etnaviv_screen.h"

struct etna_ml_tensor *
etna_ml_get_tensor(struct etna_ml_subgraph *subgraph, unsigned idx)
{
   struct etna_ml_tensor **tensor = util_dynarray_element(&subgraph->tensors, struct etna_ml_tensor*, idx);
   if (*tensor == NULL)
      *tensor = calloc(1, sizeof(**tensor));
   return *tensor;
}

struct pipe_resource *
etna_ml_get_resource(struct etna_ml_subgraph *subgraph, unsigned idx)
{
   return etna_ml_get_tensor(subgraph, idx)->resource;
}

unsigned
etna_ml_get_offset(struct etna_ml_subgraph *subgraph, unsigned idx)
{
   return etna_ml_get_tensor(subgraph, idx)->offset;
}

unsigned
etna_ml_get_size(struct etna_ml_subgraph *subgraph, unsigned idx)
{
   return etna_ml_get_tensor(subgraph, idx)->size;
}

static void
etna_ml_copy_layout(struct etna_ml_subgraph *subgraph, unsigned idx, unsigned src_idx)
{
   struct etna_ml_tensor *dst = etna_ml_get_tensor(subgraph, idx);
   struct etna_ml_tensor *src = etna_ml_get_tensor(subgraph, src_idx);
   dst->exp_layout = src->exp_layout;
   dst->act_layout = src->act_layout;
}

unsigned
etna_ml_allocate_tensor(struct etna_ml_subgraph *subgraph)
{
   struct etna_ml_tensor **tensors = util_dynarray_grow(&subgraph->tensors, struct etna_ml_tensor *, 1);
   tensors[0] = calloc(1, sizeof(*tensors[0]));
   tensors[0]->resource = NULL;
   tensors[0]->offset = 0;
   tensors[0]->size = 0;

   return util_dynarray_num_elements(&subgraph->tensors, struct etna_ml_tensor *) - 1;
}

void
etna_ml_create_tensor(struct etna_ml_subgraph *subgraph, unsigned idx, unsigned size)
{
   struct etna_ml_tensor *tensor = etna_ml_get_tensor(subgraph, idx);

   assert(idx < util_dynarray_num_elements(&subgraph->tensors, struct etna_ml_tensor *));
   assert(size > 0);

   struct pipe_resource *res = tensor->resource;

   if (res != NULL) {
      assert(size <= tensor->size);
      return;
   }

   res = etna_ml_create_resource(&subgraph->screen->base, size);
   tensor->resource = res;
   tensor->size = size;

   ML_DBG("created resource %p for tensor %d with size %d\n", res, idx, size);
}

static void
etna_ml_destroy_tensor(struct etna_ml_subgraph *subgraph, unsigned idx)
{
   struct etna_ml_tensor *tensor = etna_ml_get_tensor(subgraph, idx);

   pipe_resource_reference(&tensor->resource, NULL);
   tensor->offset = 0;
   tensor->size = 0;
}

struct etna_bo *
etna_ml_create_bo(struct etna_screen *screen, size_t size)
{
   struct etna_bo *bo = etna_bo_new(screen->dev,
                                    size,
                                    DRM_ETNA_GEM_CACHE_WC);

   etna_bo_cpu_prep(bo, DRM_ETNA_PREP_WRITE);
   struct etna_nn_params *map = etna_bo_map(bo);
   memset(map, 0, size);
   etna_bo_cpu_fini(bo);

   return bo;
}

struct pipe_resource *
etna_ml_create_resource(struct pipe_screen *pscreen, size_t size)
{
   struct pipe_resource *res = pipe_buffer_create(pscreen, 0, PIPE_USAGE_DEFAULT, size);
   void *ptr = etna_bo_map(etna_buffer_resource(res)->bo);
   memset(ptr, 0, pipe_buffer_size(res));

   return res;
}

struct etna_core_npu_info *
etna_ml_get_core_info(struct etna_screen *screen)
{
   struct etna_core_info *info = etna_gpu_get_core_info(screen->npu);
   return &info->npu;
}

static bool
needs_reshuffle(struct etna_ml_subgraph *subgraph, const struct pipe_ml_operation *poperation)
{
   unsigned nn_core_version = subgraph->screen->specs.nn_core_version;
   bool has_stride = poperation->conv.stride_x > 1 || poperation->conv.stride_y > 1;
   bool pointwise = poperation->conv.pointwise;
   bool has_padding = poperation->conv.padding_top > 0 ||
                      poperation->conv.padding_bottom > 0 ||
                      poperation->conv.padding_left > 0 ||
                      poperation->conv.padding_right > 0;
   unsigned input_width = poperation->input_tensors[0]->dims[1];

   if (!has_stride)
      return false;

   if (etna_ml_conv_native_stride2(subgraph->screen, poperation))
      return false;

   if (nn_core_version < 8)
      return !(poperation->conv.depthwise && (input_width > 5 || input_width < 3)) && !pointwise;
   else {
      unsigned input_channels = poperation->input_tensors[0]->dims[3];

      if (poperation->conv.depthwise)
         return false;

      if (poperation->conv.pointwise && input_width >= 3 && input_channels > 1)
         return false;

      if (poperation->conv.pointwise && has_padding)
         return false;

      return true;
   }
}

static const struct pipe_ml_operation *
etna_ml_find_producer(const struct pipe_ml_operation *poperations,
                      unsigned count,
                      unsigned tensor_idx)
{
   for (unsigned i = 0; i < count; i++) {
      const struct pipe_ml_operation *poperation = &poperations[i];

      for (unsigned j = 0; j < poperation->output_count; j++)
         if (poperation->output_tensors[j]->index == tensor_idx)
            return poperation;
   }

   return NULL;
}

static const struct pipe_ml_operation *
etna_ml_find_consumer(const struct pipe_ml_operation *poperations,
                      unsigned count,
                      unsigned tensor_idx)
{
   for (unsigned i = 0; i < count; i++) {
      const struct pipe_ml_operation *poperation = &poperations[i];

      for (unsigned j = 0; j < poperation->input_count; j++)
         if (poperation->input_tensors[j]->index == tensor_idx)
            return poperation;
   }

   return NULL;
}

static void
reference_tensor_with_offset(struct etna_ml_subgraph *subgraph,
                             unsigned src_tensor,
                             unsigned dst_tensor,
                             unsigned offset,
                             unsigned size)
{
   struct etna_ml_tensor *src = etna_ml_get_tensor(subgraph, src_tensor);
   struct etna_ml_tensor *dst = etna_ml_get_tensor(subgraph, dst_tensor);
   struct pipe_resource *old_res = dst->resource;
   struct pipe_resource *src_res = src->resource;
   unsigned abs_offset = src->offset + offset;
   struct etna_ml_tensor **tensors = util_dynarray_begin(&subgraph->tensors);
   unsigned num_tensors = util_dynarray_num_elements(&subgraph->tensors, struct etna_ml_tensor *);
   ML_DBG("src_tensor %d (%x) dst_tensor %d offset %d size %d\n", src_tensor, etna_bo_gpu_va(etna_buffer_resource(src_res)->bo), dst_tensor, abs_offset, size);
   pipe_resource_reference(&dst->resource, src_res);
   dst->offset = abs_offset;
   dst->size = size;

   if (old_res) {
      for (int i = 0; i < num_tensors; i++) {
         if (etna_ml_get_resource(subgraph, i) == old_res) {
            pipe_resource_reference(&tensors[i]->resource, src_res);
            tensors[i]->size = size;
            tensors[i]->offset = abs_offset;
         }
      }
   }
}

static void
recreate_tensor(struct etna_ml_subgraph *subgraph, unsigned idx, unsigned size)
{
   struct pipe_resource *old_res = etna_ml_get_resource(subgraph, idx);
   struct etna_ml_tensor **tensors = util_dynarray_begin(&subgraph->tensors);
   unsigned num_tensors = util_dynarray_num_elements(&subgraph->tensors, struct etna_ml_tensor *);
   struct pipe_resource *new_res;

   etna_ml_destroy_tensor(subgraph, idx);
   etna_ml_create_tensor(subgraph, idx, size);
   new_res = etna_ml_get_resource(subgraph, idx);

   if (old_res) {
      for (int i = 0; i < num_tensors; i++) {
         if (etna_ml_get_resource(subgraph, i) == old_res) {
            pipe_resource_reference(&tensors[i]->resource, new_res);
            tensors[i]->size = size;
         }
      }
   }
}

static void
dump_graph(struct list_head *etna_operations)
{
   ML_DBG("\n");
   ML_DBG("dumping intermediate graph: %d operations\n", list_length(etna_operations));

   ML_DBG("\n");
   ML_DBG("%3s %-4s %3s %3s  %s\n", "idx", "type", "in", "out", "operation type-specific");
   ML_DBG("================================================================================================\n");
   unsigned i = 0;
   list_for_each_entry(struct etna_operation, operation, etna_operations, link) {
      switch(operation->type) {
      case ETNA_JOB_TYPE_TP:
         ML_DBG("%3d %-4s %3d %3d",
                i, "TP", operation->input_tensors[0], operation->output_tensors[0]);
         break;
      case ETNA_JOB_TYPE_NN:
         ML_DBG("%3d %-4s %3d %3d in2: %3d",
                i, "NN", operation->input_tensors[0], operation->output_tensors[0], operation->input_tensors[1]);
         break;
      case ETNA_JOB_TYPE_SH:
         ML_DBG("%3d %-4s %3d %3d",
                i, "SH", operation->input_tensors[0], operation->output_tensors[0]);
         break;
      case ETNA_JOB_TYPE_CONCAT:
         ML_DBG("%3d %-4s %3d %3d in2: %3d",
                i, "CONC", operation->input_tensors[0], operation->output_tensors[0], operation->input_tensors[1]);
         break;
      case ETNA_JOB_TYPE_SPLIT:
         ML_DBG("%3d %-4s %3d %3d out2: %3d",
                i, "SPLIT", operation->input_tensors[0], operation->output_tensors[0], operation->output_tensors[1]);
         break;
      case ETNA_JOB_TYPE_BYPASS:
         ML_DBG("%3d %-4s %3d %3d",
                i, "BYPASS", operation->input_tensors[0], operation->output_tensors[0]);
         break;
      }
      ML_DBG("\n");
      i++;
   }
   ML_DBG("\n");
}

static void
add_bypass(const struct pipe_ml_operation *poperation, unsigned input_tensor,
           struct etna_operation *operation, struct list_head *etna_operations)
{
   operation->type = ETNA_JOB_TYPE_BYPASS;
   operation->input_count = 1;
   operation->input_tensors[0] = input_tensor;
   operation->input_tensor_sizes[0] = poperation->input_tensors[0]->dims[1] *
                                      poperation->input_tensors[0]->dims[2] *
                                      poperation->input_tensors[0]->dims[3];
   operation->output_count = 1;
   operation->output_tensors[0] = poperation->output_tensors[0]->index;
   operation->output_tensor_sizes[0] = poperation->output_tensors[0]->dims[1] *
                                       poperation->output_tensors[0]->dims[2] *
                                       poperation->output_tensors[0]->dims[3];

   list_addtail(&operation->link, etna_operations);
}

static bool
is_3d(struct pipe_tensor *tensor)
{
   return tensor->dims[3] > 1 &&
          (tensor->dims[1] * tensor->dims[2]) > 1;
}

/** Tensor layout inference:
  * - Graph inputs are in NHWC order.
  * - Graph outputs are expected in NHWC order.
  * - Element-wise operations don't care about the layout.
  * - Other operations expect the tensors in NCHW order (if input_channels > 1) and their outputs are in NCHW order.
  * - Implicit transposes and detransposes are the only operations that change channel order.
  * - Explicit transposes and detransposes are ignored.
  */

/* Does the SH copy job exist, so that a tensor can be in two places? */
static bool
can_copy_tensors(struct etna_ml_subgraph *subgraph)
{
   struct etna_core_info *info = etna_gpu_get_core_info(subgraph->screen->npu);

   return subgraph->screen->specs.nn_core_version >= 8 &&
          etna_core_has_feature(info, ETNA_FEATURE_FP_INIMAGE_POST_SCALE);
}

/* Place of a tensor inside a larger one. */
struct tensor_place {
   bool placed;
   unsigned parent;
   unsigned offset;
   unsigned size;   /* bytes of the tensor itself */
   unsigned extent; /* bytes needed in its buffer, with everything placed in it */
};

static struct tensor_place *
get_place(struct util_dynarray *places, unsigned idx)
{
   unsigned count = util_dynarray_num_elements(places, struct tensor_place);

   if (idx >= count) {
      struct tensor_place *added = util_dynarray_grow(places, struct tensor_place, idx + 1 - count);
      memset(added, 0, (idx + 1 - count) * sizeof(*added));
   }

   return util_dynarray_element(places, struct tensor_place, idx);
}

static void
need_size(struct util_dynarray *places, unsigned idx, unsigned size, bool producer)
{
   struct tensor_place *place = get_place(places, idx);

   if (producer || place->size == 0)
      place->size = size;
   place->extent = MAX2(place->extent, size);
}

/* Split a buffer into channels x height x width for a job that treats every
 * byte alone, so the real shape does not matter. Four channels measured
 * fastest on the A733 (2: 41.6, 4: 33.5, 8: 34.6, 16: 36.4 ms for YOLOv8n); the
 * sizes stay within those of normal layers. */
static bool
pass_through_shape(unsigned size, unsigned dims[4])
{
   static const unsigned channels[] = { 4, 8, 16, 32, 64, 128, 256, 512 };

   for (unsigned i = 0; i < ARRAY_SIZE(channels); i++) {
      unsigned c = channels[i];

      if (size % c)
         continue;

      unsigned area = size / c;
      for (unsigned h = MIN2((unsigned)sqrt(area), 640); h > 0; h--) {
         if (area % h)
            continue;
         if (area / h > 640)
            break;
         dims[0] = 1;
         dims[1] = h;
         dims[2] = area / h;
         dims[3] = c;
         return true;
      }
   }

   return false;
}

/* A copy or a LUT is a 1x1 convolution that passes its input through, with the
 * LUT fused to it. It is several times faster than the shader. Not a depthwise
 * one: with a LUT that hangs the NPU. ETNA_ML_NO_NN_LUT=1 uses the shader. */
static bool
lower_pass_through(struct etna_ml_subgraph *subgraph, unsigned size,
                   const struct pipe_ml_operation *lut, struct etna_operation *operation)
{
   const char *no_nn = getenv("ETNA_ML_NO_NN_LUT");
   struct pipe_tensor in = { .scale = 1.0f, .type_size = 1 };

   if (!can_copy_tensors(subgraph) || (no_nn && no_nn[0] && strcmp(no_nn, "0") != 0))
      return false;

   if (lut)
      in = *lut->input_tensors[0];
   if (!pass_through_shape(size, in.dims))
      return false;

   struct pipe_tensor out = lut ? *lut->output_tensors[0] : in;
   struct pipe_tensor *ins[] = { &in }, *outs[] = { &out };
   unsigned channels = in.dims[3];
   struct pipe_tensor weights = {
      .dims = { channels, 1, 1, channels },
      .scale = 1.0f,
      .type_size = 1,
   };
   struct pipe_tensor bias = {
      .dims = { channels, 1, 1, 1 },
      .scale = in.scale,
      .type_size = 4,
   };
   struct pipe_ml_operation conv = {
      .type = PIPE_ML_OPERATION_TYPE_CONVOLUTION,
      .input_count = 1,
      .input_tensors = ins,
      .output_count = 1,
      .output_tensors = outs,
   };

   memcpy(out.dims, in.dims, sizeof(out.dims));
   weights.data = calloc(channels, channels);
   bias.data = calloc(channels, sizeof(int32_t));
   assert(weights.data && bias.data);
   for (unsigned c = 0; c < channels; c++)
      weights.data[c * channels + c] = 1;

   conv.conv.weight_tensor = &weights;
   conv.conv.bias_tensor = &bias;
   conv.conv.pointwise = true;
   conv.conv.stride_x = 1;
   conv.conv.stride_y = 1;
   conv.conv.dilation_width_factor = 1;
   conv.conv.dilation_height_factor = 1;
   if (lut) {
      conv.conv.has_lut = true;
      conv.conv.lut_pre_scale = in.scale;
      conv.conv.lut_pre_zero_point = in.zero_point + (in.is_signed ? 128 : 0);
      memcpy(conv.conv.lut_table, lut->lut.table, sizeof(conv.conv.lut_table));
   }

   etna_ml_lower_convolution(subgraph, &conv, operation);
   operation->pass_through = true;
   free(weights.data);
   free(bias.data);
   return true;
}

/* The NN engine pools 2x2 and 3x3 windows with stride 2. The operation is
 * already known to be supported on the CPU. ETNA_ML_NO_NN_MAX_POOL=1 keeps it there. */
static bool
nn_max_pool_supported(const struct pipe_ml_operation *poperation)
{
   const char *off = getenv("ETNA_ML_NO_NN_MAX_POOL");
   unsigned size = poperation->pooling.filter_width;
   unsigned width = poperation->output_tensors[0]->dims[1] * 2 + size - 2;

   return !(off && off[0] && strcmp(off, "0") != 0) &&
          (size == 2 || size == 3) &&
          width <= 161 && /* the widest one tested */
          poperation->pooling.filter_height == size &&
          poperation->pooling.stride_x == 2 &&
          /* Every core gets a kernel. A 66x40x3 image with a 3x3 window, which
           * leaves five of the eight cores without one, hangs the NPU; the same
           * image with 24 channels does not. */
          poperation->input_tensors[0]->dims[3] % 8 == 0;
}

/* Place input i of the operation at the offset in the parent tensor. A tensor
 * that already has a place is copied right before the operation, and the copy
 * is placed instead. */
static void
place_input(struct etna_ml_subgraph *subgraph, struct util_dynarray *places,
            struct etna_operation *operation, unsigned i, unsigned parent, unsigned offset)
{
   unsigned idx = operation->input_tensors[i];
   unsigned size = operation->input_tensor_sizes[i];
   struct tensor_place *place;

   need_size(places, idx, size, false);

   if (get_place(places, idx)->placed) {
      struct etna_operation *copy = calloc(1, sizeof(*copy));
      unsigned copy_idx = etna_ml_allocate_tensor(subgraph);

      assert(copy);
      etna_ml_copy_layout(subgraph, copy_idx, idx);
      if (!lower_pass_through(subgraph, size, NULL, copy))
         etna_ml_lower_sh_copy(subgraph, size, copy);
      copy->input_tensors[0] = idx;
      copy->output_tensors[0] = copy_idx;
      list_addtail(&copy->link, &operation->link);

      operation->input_tensors[i] = copy_idx;
      need_size(places, copy_idx, size, true);
      idx = copy_idx;
   }

   place = get_place(places, idx);
   place->placed = true;
   place->parent = parent;
   place->offset = offset;
}

/* Give every tensor its memory. The inputs of a concatenation are written right
 * into its output, and the two inputs of an addition have to be adjacent, so
 * tensors are placed inside of others, to any depth. Each tensor has at most
 * one place, and only its own producer writes to it. */
static void
place_tensors(struct etna_ml_subgraph *subgraph, struct list_head *etna_operations)
{
   struct util_dynarray places = UTIL_DYNARRAY_INIT;

   list_for_each_entry(struct etna_operation, operation, etna_operations, link) {
      switch (operation->type) {
      case ETNA_JOB_TYPE_CONCAT: {
         unsigned offset = 0;

         need_size(&places, operation->output_tensors[0], operation->output_tensor_sizes[0], true);
         for (unsigned i = 0; i < operation->input_count; i++) {
            place_input(subgraph, &places, operation, i, operation->output_tensors[0], offset);
            offset += operation->input_tensor_sizes[i];
         }
         break;
      }
      case ETNA_JOB_TYPE_SPLIT: {
         unsigned offset = 0;

         need_size(&places, operation->input_tensors[0], operation->input_tensor_sizes[0], false);
         for (unsigned i = 0; i < operation->output_count; i++) {
            need_size(&places, operation->output_tensors[i], operation->output_tensor_sizes[i], true);
            struct tensor_place *place = get_place(&places, operation->output_tensors[i]);
            place->placed = true;
            place->parent = operation->input_tensors[0];
            place->offset = offset;
            offset += operation->output_tensor_sizes[i];
         }
         break;
      }
      case ETNA_JOB_TYPE_BYPASS: {
         need_size(&places, operation->input_tensors[0], operation->input_tensor_sizes[0], false);
         need_size(&places, operation->output_tensors[0], operation->output_tensor_sizes[0], true);
         struct tensor_place *place = get_place(&places, operation->output_tensors[0]);
         place->placed = true;
         place->parent = operation->input_tensors[0];
         place->offset = operation->bypass_offset;
         break;
      }
      default:
         if (operation->type == ETNA_JOB_TYPE_NN && operation->input_count > 1) { /* Add or Subtraction */
            unsigned pair = etna_ml_allocate_tensor(subgraph);

            need_size(&places, pair, operation->input_tensor_sizes[0] + operation->input_tensor_sizes[1], true);
            place_input(subgraph, &places, operation, 0, pair, 0);
            place_input(subgraph, &places, operation, 1, pair, operation->input_tensor_sizes[0]);
         } else {
            for (unsigned i = 0; i < operation->input_count; i++)
               need_size(&places, operation->input_tensors[i], operation->input_tensor_sizes[i], false);
         }
         need_size(&places, operation->output_tensors[0], operation->output_tensor_sizes[0], true);
         break;
      }
   }

   unsigned count = util_dynarray_num_elements(&places, struct tensor_place);
   struct tensor_place *place = util_dynarray_begin(&places);

   /* The outermost tensor of each group gets a buffer for all of them. */
   for (int pass = 0; pass < 2; pass++) {
      for (unsigned idx = 0; idx < count; idx++) {
         unsigned root = idx, offset = 0;

         if (place[idx].size == 0)
            continue;

         while (place[root].placed) {
            offset += place[root].offset;
            root = place[root].parent;
         }

         if (pass == 0) {
            place[root].extent = MAX2(place[root].extent, offset + place[idx].extent);
         } else {
            struct etna_ml_tensor *tensor = etna_ml_get_tensor(subgraph, idx);

            etna_ml_create_tensor(subgraph, root, place[root].extent);
            if (root != idx)
               pipe_resource_reference(&tensor->resource, etna_ml_get_resource(subgraph, root));
            tensor->offset = offset;
            ML_DBG("tensor %d in %d at offset %d size %d\n", idx, root, offset, place[idx].size);
         }
      }
   }
   for (unsigned idx = 0; idx < count; idx++)
      if (place[idx].size)
         etna_ml_get_tensor(subgraph, idx)->size = place[idx].size;

   util_dynarray_fini(&places);
}

static void
lower_operations(struct etna_ml_subgraph *subgraph,
                 const struct pipe_ml_operation *poperations,
                 unsigned count,
                 struct list_head *etna_operations)
{
   for (unsigned i = 0; i < count; i++) {
      const struct pipe_ml_operation *poperation = &poperations[i];
      struct etna_operation *operation = calloc(1, sizeof(*operation));
      assert(poperation->input_count <= MAX_TENSORS);
      unsigned input_tensors[MAX_TENSORS] = {};
      bool mixed_layouts = false;

      /* Element-wise operations work in any layout, but both inputs must use
       * the same one. A graph input is NHWC while the output of an NN job is
       * NCHW, so transpose both to NCHW when they differ. */
      if (poperation->type == PIPE_ML_OPERATION_TYPE_ADD ||
          poperation->type == PIPE_ML_OPERATION_TYPE_SUBTRACT) {
         enum etna_ml_tensor_layout first = ETNA_ML_LAYOUT_ANY;

         for (int i = 0; i < poperation->input_count; i++) {
            struct etna_ml_tensor *t = etna_ml_get_tensor(subgraph, poperation->input_tensors[i]->index);
            enum etna_ml_tensor_layout layout = t->act_layout;

            if (poperation->input_tensors[i]->data != NULL)
               continue;
            if (!etna_ml_find_producer(poperations, count, poperation->input_tensors[i]->index))
               layout = ETNA_ML_LAYOUT_NHWC;
            if (first == ETNA_ML_LAYOUT_ANY)
               first = layout;
            else if (layout != first)
               mixed_layouts = true;
         }
      }

      for (int i = 0; i < poperation->input_count; i++) {
         struct etna_ml_tensor *tensor = etna_ml_get_tensor(subgraph, poperation->input_tensors[i]->index);
         enum etna_ml_tensor_layout operation_layout = ETNA_ML_LAYOUT_ANY;

         if (poperation->type == PIPE_ML_OPERATION_TYPE_CONVOLUTION ||
             poperation->type == PIPE_ML_OPERATION_TYPE_POOLING ||
             poperation->type == PIPE_ML_OPERATION_TYPE_STRIDED_SLICE ||
             poperation->type == PIPE_ML_OPERATION_TYPE_RESIZE ||
             poperation->type == PIPE_ML_OPERATION_TYPE_FULLY_CONNECTED ||
             poperation->type == PIPE_ML_OPERATION_TYPE_CONCATENATION ||
             mixed_layouts)
            operation_layout = ETNA_ML_LAYOUT_NCHW;

         if (!etna_ml_find_producer(poperations, count, poperation->input_tensors[i]->index)) {
            /* In TensorFlow Lite, graph inputs are in channel-last */
            tensor->act_layout = ETNA_ML_LAYOUT_NHWC;
            tensor->exp_layout = ETNA_ML_LAYOUT_NHWC;
         }

         input_tensors[i] = poperation->input_tensors[i]->index;

         if (poperation->input_tensors[i]->data != NULL)
            continue;

         if (operation_layout != ETNA_ML_LAYOUT_ANY &&
             tensor->act_layout != operation_layout) {
            ML_DBG("Adding transpose.\n");
            struct etna_operation *transpose = calloc(1, sizeof(*transpose));
            etna_ml_lower_transpose(subgraph, poperation->input_tensors[i], transpose);
            transpose->input_tensors[0] = input_tensors[i];
            transpose->output_tensors[0] = etna_ml_allocate_tensor(subgraph);
            input_tensors[i] = transpose->output_tensors[0];
            list_addtail(&transpose->link, etna_operations);

            struct etna_ml_tensor *transposed_tensor = etna_ml_get_tensor(subgraph, input_tensors[i]);
            transposed_tensor->exp_layout = tensor->exp_layout;
            transposed_tensor->act_layout = operation_layout;
         }

         struct etna_ml_tensor *tensor2 = etna_ml_get_tensor(subgraph, input_tensors[i]);
         ML_DBG("operation %d input tensor %d layouts %d %d.\n", poperation->type, input_tensors[i], tensor2->exp_layout, tensor2->act_layout);
      }

      switch(poperation->type) {
         case PIPE_ML_OPERATION_TYPE_CONVOLUTION: {
            if (needs_reshuffle(subgraph, poperation)) {
               ML_DBG("Adding reshuffle for convolution operation.\n");
               struct etna_operation *reshuffle = calloc(1, sizeof(*reshuffle));
               etna_ml_lower_reshuffle(subgraph, poperation, reshuffle);
               reshuffle->input_tensors[0] = input_tensors[0];
               reshuffle->output_tensors[0] = etna_ml_allocate_tensor(subgraph);
               input_tensors[0] = reshuffle->output_tensors[0];
               list_addtail(&reshuffle->link, etna_operations);
               etna_ml_copy_layout(subgraph, reshuffle->output_tensors[0], reshuffle->input_tensors[0]);
            }

            ML_DBG("Adding convolution.\n");
            etna_ml_lower_convolution(subgraph, poperation, operation);
            operation->input_tensors[0] = input_tensors[0];
            operation->output_tensors[0] = poperation->output_tensors[0]->index;
            input_tensors[0] = operation->output_tensors[0];
            list_addtail(&operation->link, etna_operations);
            etna_ml_copy_layout(subgraph, operation->output_tensors[0], operation->input_tensors[0]);

            break;
         }
         case PIPE_ML_OPERATION_TYPE_ADD: {
            etna_ml_lower_add(subgraph, poperation, operation);
            operation->input_tensors[0] = input_tensors[0];
            operation->input_tensors[1] = input_tensors[1];
            operation->output_tensors[0] = poperation->output_tensors[0]->index;
            list_addtail(&operation->link, etna_operations);

            break;
         }
         case PIPE_ML_OPERATION_TYPE_CONCATENATION: {
            operation->type = ETNA_JOB_TYPE_CONCAT;
            assert(poperation->input_count <= MAX_TENSORS);
            for (int i = 0; i < poperation->input_count; i++) {
               unsigned elem_size = poperation->input_tensors[i]->dims[1] *
                                    poperation->input_tensors[i]->dims[2] *
                                    poperation->input_tensors[i]->dims[3];
               operation->input_tensors[i] = input_tensors[i];
               operation->input_tensor_sizes[i] = elem_size;
            }
            operation->input_count = poperation->input_count;

            operation->output_tensors[0] = poperation->output_tensors[0]->index;
            operation->output_width = poperation->output_tensors[0]->dims[1];
            operation->output_height = poperation->output_tensors[0]->dims[2];
            operation->output_channels = poperation->output_tensors[0]->dims[3];
            operation->output_tensor_sizes[0] = operation->output_width *
                                                operation->output_height *
                                                operation->output_channels;

            list_addtail(&operation->link, etna_operations);

            break;
         }
         case PIPE_ML_OPERATION_TYPE_SPLIT: {
            operation->type = ETNA_JOB_TYPE_SPLIT;

            operation->input_tensors[0] = poperation->input_tensors[1]->index;
            operation->input_tensor_sizes[0] = poperation->input_tensors[1]->dims[1] *
                                               poperation->input_tensors[1]->dims[2] *
                                               poperation->input_tensors[1]->dims[3];

            assert(poperation->output_count <= MAX_TENSORS);
            for (int i = 0; i < poperation->output_count; i++) {
               operation->output_tensors[i] = poperation->output_tensors[i]->index;
               operation->output_tensor_sizes[i] = poperation->output_tensors[i]->dims[1] *
                                                   poperation->output_tensors[i]->dims[2] *
                                                   poperation->output_tensors[i]->dims[3];
            }
            operation->output_count = poperation->output_count;

            list_addtail(&operation->link, etna_operations);

            break;
         }
         case PIPE_ML_OPERATION_TYPE_PAD: {
            ML_DBG("Adding pad operation.\n");
            etna_ml_lower_pad(subgraph, poperation, operation);
            operation->input_tensors[0] = input_tensors[0];
            operation->output_tensors[0] = poperation->output_tensors[0]->index;
            list_addtail(&operation->link, etna_operations);
            break;
         }
         case PIPE_ML_OPERATION_TYPE_STRIDED_SLICE: {
            /* Whole channels are contiguous in channels-first data: the output
             * is a part of the input, without a job. */
            add_bypass(poperation, input_tensors[0], operation, etna_operations);
            operation->bypass_offset = poperation->slice.begin[3] *
                                       poperation->input_tensors[0]->dims[1] *
                                       poperation->input_tensors[0]->dims[2];
            break;
         }
         case PIPE_ML_OPERATION_TYPE_RESIZE: {
            etna_ml_lower_resize_2x(subgraph, poperation, operation);
            operation->input_tensors[0] = input_tensors[0];
            operation->output_tensors[0] = poperation->output_tensors[0]->index;
            list_addtail(&operation->link, etna_operations);
            etna_ml_copy_layout(subgraph, operation->output_tensors[0], operation->input_tensors[0]);
            break;
         }
         case PIPE_ML_OPERATION_TYPE_POOLING: {
            bool max_pool = poperation->pooling.type == PIPE_ML_POOLING_TYPE_MAX;

            if (max_pool && !nn_max_pool_supported(poperation)) {
               etna_ml_lower_max_pool(subgraph, poperation, operation);
               operation->input_tensors[0] = input_tensors[0];
               operation->output_tensors[0] = poperation->output_tensors[0]->index;
               list_addtail(&operation->link, etna_operations);
               etna_ml_copy_layout(subgraph, operation->output_tensors[0], operation->input_tensors[0]);
               break;
            }

            /* Average pooling without padding is a depthwise convolution
             * whose weights are all 1/(filter area). Max pooling is done
             * behind one that passes its input through: 3x3 with a 1 in
             * the middle, because a 1x1 depthwise job hangs the NPU. */
            struct pipe_tensor *in = poperation->input_tensors[0];
            unsigned fh = max_pool ? 3 : poperation->pooling.filter_height;
            unsigned fw = max_pool ? 3 : poperation->pooling.filter_width;
            unsigned channels = in->dims[3];
            struct pipe_tensor weights = {
               .dims = { 1, fh, fw, channels },
               .scale = max_pool ? 1.0f : 1.0f / (fh * fw),
               .type_size = 1,
            };
            struct pipe_tensor bias = {
               .dims = { channels, 1, 1, 1 },
               .scale = in->scale * weights.scale,
               .type_size = 4,
            };
            struct pipe_ml_operation conv = {
               .type = PIPE_ML_OPERATION_TYPE_CONVOLUTION,
               .input_count = 1,
               .input_tensors = poperation->input_tensors,
               .output_count = 1,
               .output_tensors = poperation->output_tensors,
            };
            bool global = !max_pool &&
                          poperation->output_tensors[0]->dims[1] == 1 &&
                          poperation->output_tensors[0]->dims[2] == 1;

            weights.data = malloc(fh * fw * channels);
            bias.data = calloc(channels, sizeof(int32_t));
            assert(weights.data && bias.data);
            memset(weights.data, 1, fh * fw * channels);
            if (max_pool) {
               memset(weights.data, 0, fh * fw * channels);
               memset(weights.data + 4 * channels, 1, channels);
            }

            conv.conv.weight_tensor = &weights;
            conv.conv.bias_tensor = &bias;
            conv.conv.depthwise = true;
            conv.conv.pointwise = fh == 1 && fw == 1;
            conv.conv.stride_x = global ? 1 : poperation->pooling.stride_x;
            conv.conv.stride_y = global ? 1 : poperation->pooling.stride_y;
            conv.conv.dilation_width_factor = 1;
            conv.conv.dilation_height_factor = 1;

            if (max_pool) {
               conv.conv.padding_top = poperation->pooling.padding_top + 1;
               conv.conv.padding_bottom = poperation->pooling.padding_bottom + 1;
               conv.conv.padding_left = poperation->pooling.padding_left + 1;
               conv.conv.padding_right = poperation->pooling.padding_right + 1;
            }

            ML_DBG("Adding pooling as a depthwise convolution.\n");
            etna_ml_lower_convolution(subgraph, &conv, operation);
            if (max_pool)
               operation->max_pool = poperation->pooling.filter_width;
            free(weights.data);
            free(bias.data);
            operation->input_tensors[0] = input_tensors[0];
            operation->output_tensors[0] = poperation->output_tensors[0]->index;
            list_addtail(&operation->link, etna_operations);
            etna_ml_copy_layout(subgraph, operation->output_tensors[0], operation->input_tensors[0]);
            break;
         }
         case PIPE_ML_OPERATION_TYPE_FULLY_CONNECTED: {
            etna_ml_lower_fully_connected(subgraph, poperation, operation);
            operation->input_tensors[0] = input_tensors[0];
            operation->output_tensors[0] = poperation->output_tensors[0]->index;
            list_addtail(&operation->link, etna_operations);
            break;
         }
         case PIPE_ML_OPERATION_TYPE_RESHAPE: {
            struct etna_ml_tensor *in = etna_ml_get_tensor(subgraph, input_tensors[0]);

            if (in->act_layout == ETNA_ML_LAYOUT_NCHW &&
                in->exp_layout != in->act_layout &&
                is_3d(poperation->input_tensors[0]) &&
                !etna_ml_find_consumer(poperations, count, poperation->output_tensors[0]->index)) {
               /* Output of the subgraph only: keep the NCHW bytes and let
                * etna_ml_subgraph_read_outputs() detranspose them with the
                * input's dimensions while copying them out. That avoids a
                * CPU-staged job, and so a flush and wait, in the middle of
                * the graph. */
               add_bypass(poperation, input_tensors[0], operation, etna_operations);

               struct etna_ml_tensor *out = etna_ml_get_tensor(subgraph, poperation->output_tensors[0]->index);
               memcpy(out->dims, poperation->input_tensors[0]->dims, sizeof(out->dims));
               out->exp_layout = ETNA_ML_LAYOUT_NHWC;
               out->act_layout = ETNA_ML_LAYOUT_NCHW;
            } else if (in->act_layout == ETNA_ML_LAYOUT_NCHW &&
                       in->exp_layout != in->act_layout &&
                       is_3d(poperation->input_tensors[0])) {
               /* A reshape is defined on the channels-last element order, so
                * channels-first data (the output of an NN job) has to be
                * detransposed first. SSD MobileNet reshapes its 19x19x12 box
                * predictor outputs to 1083x4 this way; relabelling the NCHW
                * bytes scrambled every box. */
               ML_DBG("Detranspose before reshape of NCHW data.\n");
               struct etna_operation *detranspose = calloc(1, sizeof(*detranspose));
               etna_ml_lower_detranspose(subgraph, poperation->input_tensors[0], detranspose);
               detranspose->input_tensors[0] = input_tensors[0];
               detranspose->output_tensors[0] = etna_ml_allocate_tensor(subgraph);
               list_addtail(&detranspose->link, etna_operations);

               struct etna_ml_tensor *nhwc = etna_ml_get_tensor(subgraph, detranspose->output_tensors[0]);
               nhwc->exp_layout = ETNA_ML_LAYOUT_NHWC;
               nhwc->act_layout = ETNA_ML_LAYOUT_NHWC;

               add_bypass(poperation, detranspose->output_tensors[0], operation, etna_operations);

               struct etna_ml_tensor *out = etna_ml_get_tensor(subgraph, poperation->output_tensors[0]->index);
               out->exp_layout = ETNA_ML_LAYOUT_NHWC;
               out->act_layout = ETNA_ML_LAYOUT_NHWC;
            } else
               add_bypass(poperation, input_tensors[0], operation, etna_operations);
            break;
         }
         case PIPE_ML_OPERATION_TYPE_RELU: {
            etna_ml_lower_relu(subgraph, poperation, poperation->input_tensors[0], operation);
            operation->input_tensors[0] = input_tensors[0];
            operation->output_tensors[0] = poperation->output_tensors[0]->index;
            list_addtail(&operation->link, etna_operations);
            break;
         }
         case PIPE_ML_OPERATION_TYPE_ABSOLUTE: {
            etna_ml_lower_absolute(subgraph, poperation, operation);
            operation->input_tensors[0] = input_tensors[0];
            operation->output_tensors[0] = poperation->output_tensors[0]->index;
            list_addtail(&operation->link, etna_operations);
            break;
         }
         case PIPE_ML_OPERATION_TYPE_LOGISTIC: {
            etna_ml_lower_logistic(subgraph, poperation, operation);
            operation->input_tensors[0] = input_tensors[0];
            operation->output_tensors[0] = poperation->output_tensors[0]->index;
            list_addtail(&operation->link, etna_operations);
            break;
         }
         case PIPE_ML_OPERATION_TYPE_LUT: {
            const unsigned *dims = poperation->input_tensors[0]->dims;

            if (!lower_pass_through(subgraph, dims[0] * dims[1] * dims[2] * dims[3],
                                    poperation, operation))
               etna_ml_lower_lut(subgraph, poperation, operation);
            operation->input_tensors[0] = input_tensors[0];
            operation->output_tensors[0] = poperation->output_tensors[0]->index;
            list_addtail(&operation->link, etna_operations);
            break;
         }
         case PIPE_ML_OPERATION_TYPE_SUBTRACT: {
            etna_ml_lower_add(subgraph, poperation, operation);
            operation->input_tensors[0] = input_tensors[0];
            operation->input_tensors[1] = input_tensors[1];
            operation->output_tensors[0] = poperation->output_tensors[0]->index;
            list_addtail(&operation->link, etna_operations);
            break;
         }
         case PIPE_ML_OPERATION_TYPE_TRANSPOSE: {
            struct etna_ml_tensor *in = etna_ml_get_tensor(subgraph, input_tensors[0]);
            bool to_channels_first = poperation->transpose.perm[1] == 3;
            enum etna_ml_tensor_layout out_layout = ETNA_ML_LAYOUT_NCHW;

            if (in->act_layout == ETNA_ML_LAYOUT_NCHW && to_channels_first) {
               /* The data is already channels-first in memory: relabel only. */
               add_bypass(poperation, input_tensors[0], operation, etna_operations);
            } else if (in->act_layout == ETNA_ML_LAYOUT_NCHW) {
               /* perm (0, 2, 3, 1) of channels-first data: the input [1, H, W, C]
                * is stored (C, H, W) and the output [1, W, C, H] must be stored
                * (W, C, H). Detranspose to (H, W, C) first, then detranspose
                * that, read as the channels-first form of the output. */
               ML_DBG("Explicit channels-last transpose of NCHW data.\n");
               struct etna_operation *first = calloc(1, sizeof(*first));
               etna_ml_lower_detranspose(subgraph, poperation->input_tensors[0], first);
               first->input_tensors[0] = input_tensors[0];
               first->output_tensors[0] = etna_ml_allocate_tensor(subgraph);
               list_addtail(&first->link, etna_operations);

               etna_ml_lower_detranspose(subgraph, poperation->output_tensors[0], operation);
               operation->input_tensors[0] = first->output_tensors[0];
               operation->output_tensors[0] = poperation->output_tensors[0]->index;
               list_addtail(&operation->link, etna_operations);
               out_layout = ETNA_ML_LAYOUT_NHWC;
            } else if (to_channels_first) {
               /* NHWC data (e.g. a graph input): the bytes have to move.
                * NHWC -> NCHW is the same job as the implicit transpose. */
               ML_DBG("Explicit transpose of NHWC data.\n");
               etna_ml_lower_transpose(subgraph, poperation->input_tensors[0], operation);
               operation->input_tensors[0] = input_tensors[0];
               operation->output_tensors[0] = poperation->output_tensors[0]->index;
               list_addtail(&operation->link, etna_operations);
            } else {
               /* perm (0, 2, 3, 1) of NHWC data [1, A, B, C] gives [1, B, C, A]:
                * the input bytes are the channels-first form of the output, so
                * this is a detranspose into the output shape. */
               ML_DBG("Explicit channels-last transpose of NHWC data.\n");
               etna_ml_lower_detranspose(subgraph, poperation->output_tensors[0], operation);
               operation->input_tensors[0] = input_tensors[0];
               operation->output_tensors[0] = poperation->output_tensors[0]->index;
               list_addtail(&operation->link, etna_operations);
               out_layout = ETNA_ML_LAYOUT_NHWC;
            }

            struct etna_ml_tensor *tensor = etna_ml_get_tensor(subgraph, poperation->output_tensors[0]->index);
            tensor->act_layout = out_layout;
            tensor->exp_layout = out_layout;

            break;
         }
         default:
            UNREACHABLE("Unsupported ML operation type");
      }

      for (int i = 0; i < poperation->output_count; i++) {
         struct etna_ml_tensor *tensor = etna_ml_get_tensor(subgraph, poperation->output_tensors[i]->index);
         if (!tensor->dims[0])
            memcpy(tensor->dims, poperation->output_tensors[i]->dims, sizeof(tensor->dims));
         if (tensor->exp_layout == ETNA_ML_LAYOUT_ANY &&
             tensor->act_layout == ETNA_ML_LAYOUT_ANY) {
            ML_DBG("Copying layout to output tensor %d.\n", poperation->output_tensors[i]->index);
            etna_ml_copy_layout(subgraph, poperation->output_tensors[i]->index, operation->input_tensors[0]);
         }

         ML_DBG("type %d i %d tensor %d layout %d == %d\n", poperation->type, i, poperation->output_tensors[i]->index, tensor->exp_layout, tensor->act_layout);
         if (poperation->type != PIPE_ML_OPERATION_TYPE_RESHAPE &&
             !etna_ml_find_consumer(poperations, count, poperation->output_tensors[i]->index) &&
             is_3d(poperation->output_tensors[i]) &&
             tensor->exp_layout != tensor->act_layout) {
            ML_DBG("Adding detranspose.\n");
            struct etna_operation *detranspose = calloc(1, sizeof(*detranspose));
            etna_ml_lower_detranspose(subgraph, poperation->output_tensors[i], detranspose);
            operation->output_tensors[i] = etna_ml_allocate_tensor(subgraph);
            detranspose->input_tensors[0] = operation->output_tensors[i];
            detranspose->output_tensors[0] = poperation->output_tensors[i]->index;
            list_addtail(&detranspose->link, etna_operations);
            tensor->act_layout = tensor->exp_layout;
         }
      }
   }

   if (can_copy_tensors(subgraph)) {
      place_tensors(subgraph, etna_operations);
      if (DBG_ENABLED(ETNA_DBG_ML_MSGS))
         dump_graph(etna_operations);
      return;
   }

   list_for_each_entry(struct etna_operation, operation, etna_operations, link) {
      if (operation->type == ETNA_JOB_TYPE_CONCAT) {
         etna_ml_create_tensor(subgraph, operation->output_tensors[0], operation->output_tensor_sizes[0]);

         unsigned offset = 0;
         for (int i = 0; i < operation->input_count; i++) {
            reference_tensor_with_offset(subgraph,
                                       operation->output_tensors[0],
                                       operation->input_tensors[i],
                                       offset,
                                       operation->input_tensor_sizes[i]);
            offset += operation->input_tensor_sizes[i];
         }
      } else if (operation->type == ETNA_JOB_TYPE_SPLIT) {
         etna_ml_create_tensor(subgraph, operation->input_tensors[0], operation->input_tensor_sizes[0]);

         unsigned offset = 0;
         for (int i = 0; i < operation->output_count; i++) {
            reference_tensor_with_offset(subgraph,
                                         operation->input_tensors[0],
                                         operation->output_tensors[i],
                                         offset,
                                         operation->output_tensor_sizes[i]);
            offset += operation->output_tensor_sizes[i];
         }
      } else if (operation->type == ETNA_JOB_TYPE_NN && operation->input_count > 1) { /* Add or Subtraction */
         recreate_tensor(subgraph, operation->input_tensors[0], operation->input_tensor_sizes[0] +
                                                                        operation->input_tensor_sizes[1]);
         reference_tensor_with_offset(subgraph,
                                      operation->input_tensors[0],
                                      operation->input_tensors[1],
                                      operation->input_tensor_sizes[0],
                                      operation->input_tensor_sizes[1]);
      } else if (operation->type == ETNA_JOB_TYPE_BYPASS) {
         etna_ml_create_tensor(subgraph, operation->input_tensors[0], operation->input_tensor_sizes[0]);
         reference_tensor_with_offset(subgraph,
                                      operation->input_tensors[0],
                                      operation->output_tensors[0],
                                      0,
                                      operation->output_tensor_sizes[0]);
      } else {
         for (int i = 0; i < operation->input_count; i++)
            etna_ml_create_tensor(subgraph, operation->input_tensors[i], operation->input_tensor_sizes[i]);
      }
   }

   /* Create any output tensors that aren't inputs to other operations, these
    * are the outputs of the graph.
    */
   ML_DBG("Ensuring all output tensors have their memory backing.\n");
   list_for_each_entry(struct etna_operation, operation, etna_operations, link) {
      struct pipe_resource *res = etna_ml_get_resource(subgraph, operation->output_tensors[0]);
      if (res != NULL)
         continue;

      etna_ml_create_tensor(subgraph, operation->output_tensors[0], operation->output_tensor_sizes[0]);
   }

   if (DBG_ENABLED(ETNA_DBG_ML_MSGS))
      dump_graph(etna_operations);
}

static unsigned
count_tensors(const struct pipe_ml_operation *poperations,
              unsigned count)
{
   unsigned tensor_count = 0;

   for (unsigned i = 0; i < count; i++) {
      const struct pipe_ml_operation *poperation = &poperations[i];

      for (unsigned j = 0; j < poperation->input_count; j++)
         tensor_count = MAX2(tensor_count, poperation->input_tensors[j]->index);

      for (unsigned j = 0; j < poperation->output_count; j++)
         tensor_count = MAX2(tensor_count, poperation->output_tensors[j]->index);

      switch (poperation->type) {
      case PIPE_ML_OPERATION_TYPE_CONVOLUTION:
         tensor_count = MAX2(tensor_count, poperation->conv.weight_tensor->index);
         tensor_count = MAX2(tensor_count, poperation->conv.bias_tensor->index);
         break;
      case PIPE_ML_OPERATION_TYPE_FULLY_CONNECTED:
         tensor_count = MAX2(tensor_count, poperation->fcon.weight_tensor->index);
         tensor_count = MAX2(tensor_count, poperation->fcon.bias_tensor->index);
         break;
      case PIPE_ML_OPERATION_TYPE_PAD:
      case PIPE_ML_OPERATION_TYPE_SUBTRACT:
      case PIPE_ML_OPERATION_TYPE_ADD:
      case PIPE_ML_OPERATION_TYPE_CONCATENATION:
      case PIPE_ML_OPERATION_TYPE_SPLIT:
      case PIPE_ML_OPERATION_TYPE_RESHAPE:
      case PIPE_ML_OPERATION_TYPE_RELU:
      case PIPE_ML_OPERATION_TYPE_ABSOLUTE:
      case PIPE_ML_OPERATION_TYPE_LOGISTIC:
      case PIPE_ML_OPERATION_TYPE_TRANSPOSE:
      case PIPE_ML_OPERATION_TYPE_POOLING:
      case PIPE_ML_OPERATION_TYPE_LUT:
      case PIPE_ML_OPERATION_TYPE_STRIDED_SLICE:
      case PIPE_ML_OPERATION_TYPE_RESIZE:
         break;
      default:
         UNREACHABLE("Unsupported ML operation type");
      }
   }

   return tensor_count + 1;
}

static bool
tensor_quantization_supported(struct pipe_tensor *tensor)
{
   /*
    * Per-axis quantization not supported, for details see:
    * https://ai.google.dev/edge/litert/models/quantization_spec#per-axis_vs_per-tensor
    */
   return tensor->scales == NULL && tensor->zero_points == NULL;
}

static bool
nn_spatial_dims_supported(const struct pipe_tensor *t)
{
   return t->dims[1] <= 8191 && t->dims[2] <= 8191;
}

static bool
same_dims(const struct pipe_tensor *a, const struct pipe_tensor *b)
{
   return memcmp(a->dims, b->dims, sizeof(a->dims)) == 0;
}

static bool
concatenation_supported(const struct pipe_ml_operation *operation)
{
   struct pipe_tensor *out = operation->output_tensors[0];

   if (operation->conc.axis != 3 && operation->conc.axis != -1)
      return false;

   if (out->dims[0] != 1 || !tensor_quantization_supported(out))
      return false;

   /* The inputs are placed in the output as they are, nothing rescales them. */
   for (unsigned i = 0; i < operation->input_count; i++) {
      struct pipe_tensor *in = operation->input_tensors[i];

      if (!tensor_quantization_supported(in) ||
          in->scale != out->scale || in->zero_point != out->zero_point)
         return false;
   }

   return true;
}

static bool
conv_weight_quant_supported(struct etna_screen *screen,
                            struct etna_core_info *info,
                            const struct pipe_tensor *weight_tensor,
                            const struct pipe_tensor *bias_tensor,
                            unsigned output_channels,
                            bool depthwise)
{
   if (weight_tensor->scales == NULL && weight_tensor->zero_points == NULL &&
       bias_tensor->scales == NULL && bias_tensor->zero_points == NULL)
      return true;

   /* HW_V83 (A733 0x9202) supports native per-channel float32 post-scale
    * (per_channel_post_mul = 1) for symmetric per-channel quantized weights. */
   if (screen->specs.nn_core_version >= 8 &&
       etna_core_has_feature(info, ETNA_FEATURE_FP_INIMAGE_POST_SCALE) &&
       weight_tensor->scales != NULL && weight_tensor->zero_points != NULL &&
       output_channels > 0 &&
       weight_tensor->dims[depthwise ? 3 : 0] == output_channels) {
      int32_t zp0 = weight_tensor->zero_points[0];
      for (unsigned oc = 1; oc < output_channels; oc++) {
         if (weight_tensor->zero_points[oc] != zp0)
            return false;
      }
      return true;
   }

   return false;
}

/* Operations on channels-first data that keep the quantization: done on the
 * CPU between two NPU jobs, or by placing the output inside the input. That
 * is much faster than leaving the graph, which needs the data channels-last.
 * Needs place_tensors(), and no TP cores for the CPU jobs. */
static bool
cpu_operation_supported(struct etna_screen *screen, const struct pipe_ml_operation *operation,
                        const char *off_switch)
{
   struct etna_core_info *info = etna_gpu_get_core_info(screen->npu);
   const struct pipe_tensor *in = operation->input_tensors[0];
   const struct pipe_tensor *out = operation->output_tensors[0];
   const char *off = getenv(off_switch);

   return screen->specs.nn_core_version >= 8 &&
          etna_core_has_feature(info, ETNA_FEATURE_FP_INIMAGE_POST_SCALE) &&
          info->npu.tp_core_count == 0 &&
          in->dims[0] == 1 && out->dims[0] == 1 &&
          in->type_size == 1 && out->type_size == 1 &&
          in->is_signed == out->is_signed &&
          in->scale == out->scale && in->zero_point == out->zero_point &&
          tensor_quantization_supported(operation->input_tensors[0]) &&
          tensor_quantization_supported(operation->output_tensors[0]) &&
          !(off && off[0] && strcmp(off, "0") != 0);
}

bool
etna_ml_operation_supported(struct pipe_ml_device *pdevice,
                            const struct pipe_ml_operation *operation)
{
   struct etna_screen *screen = etna_ml_device_screen(pdevice);
   struct etna_core_info *info = etna_gpu_get_core_info(screen->npu);
   unsigned tp_core_count = info->npu.tp_core_count;
   bool supported = false;

   switch (operation->type) {
      case PIPE_ML_OPERATION_TYPE_CONVOLUTION: {
         struct pipe_tensor *input_tensor = operation->input_tensors[0];
         struct pipe_tensor *weight_tensor = operation->conv.weight_tensor;
         struct pipe_tensor *bias_tensor = operation->conv.bias_tensor;
         struct pipe_tensor *output_tensor = operation->output_tensors[0];

         if (!nn_spatial_dims_supported(input_tensor) ||
             !nn_spatial_dims_supported(output_tensor) ||
             output_tensor->dims[1] * operation->conv.stride_x > 8191 ||
             output_tensor->dims[2] * operation->conv.stride_y > 8191)
            break;

         if (!etna_ml_conv_shape_supported(screen, operation))
            break;

         if (!etna_ml_conv_padding_supported(screen, operation))
            break;

         if (operation->conv.has_lut) {
            const char *no_sp = getenv("ETNA_ML_NO_SP_LUT");
            if (screen->specs.nn_core_version < 8 ||
                !etna_core_has_feature(info, ETNA_FEATURE_FP_INIMAGE_POST_SCALE) ||
                operation->conv.depthwise || operation->conv.relu ||
                operation->conv.lut_pre_scale <= 0.0f ||
                /* The Stream Processor path scales every channel with the
                 * scale of the first one. */
                weight_tensor->scales != NULL ||
                (no_sp && no_sp[0] && strcmp(no_sp, "0") != 0))
               break;
         }

         // Dilation not yet implemented; per-channel supported natively on HW_V83
         if (tensor_quantization_supported(input_tensor) &&
             conv_weight_quant_supported(screen, info, weight_tensor, bias_tensor,
                                         output_tensor->dims[3],
                                         operation->conv.depthwise) &&
             tensor_quantization_supported(output_tensor) &&
             operation->conv.dilation_width_factor == 1 &&
             operation->conv.dilation_height_factor == 1) {
            supported = true;
         }
         break;
      }
      case PIPE_ML_OPERATION_TYPE_SUBTRACT:
      case PIPE_ML_OPERATION_TYPE_ADD: {
         struct pipe_tensor *in0 = operation->input_tensors[0];
         struct pipe_tensor *in1 = operation->input_tensors[1];

         if (!nn_spatial_dims_supported(in0) ||
             !nn_spatial_dims_supported(in1) ||
             !nn_spatial_dims_supported(operation->output_tensors[0]))
            break;

         /* The v7 lowering uses the NN tensor-add fields, which HW_V83 cores
          * moved to the extended command. The v8 lowering is a plain
          * convolution and does not use them. */
         if (screen->specs.nn_core_version < 8 &&
             etna_core_has_feature(info, ETNA_FEATURE_NN_TENSOR_ADD_EXT_CMD))
            break;

         /* v8 lowers ADD/SUB as a 1x1 conv with 2*C input channels (2*C*C
          * weights); decline huge channel counts (e.g. YOLOv8n 1x1x2x8400)
          * that overflow the 13-bit NN size fields and hang the NPU. */
         if (screen->specs.nn_core_version >= 8 && in0->dims[3] > 512)
            break;

         /* No broadcasting, one batch. */
         supported = in0->data == NULL &&
                     in1->data == NULL &&
                     in0->dims[0] == 1 &&
                     same_dims(in0, in1) &&
                     same_dims(in0, operation->output_tensors[0]) &&
                     in0->index != in1->index &&
                     tensor_quantization_supported(in0) &&
                     tensor_quantization_supported(in1) &&
                     tensor_quantization_supported(operation->output_tensors[0]);
         break;
      }
      case PIPE_ML_OPERATION_TYPE_CONCATENATION:
         supported = concatenation_supported(operation);
         break;
      case PIPE_ML_OPERATION_TYPE_SPLIT: {
         supported = true;

         if (operation->conc.axis != 3 &&
             operation->conc.axis != -1)
            supported = false;

         unsigned output_channels = operation->output_tensors[0]->dims[3];
         for (unsigned i = 1; i < operation->output_count; i++)
            if (output_channels != operation->output_tensors[i]->dims[3])
               supported = false;

         break;
      }
      case PIPE_ML_OPERATION_TYPE_PAD: {
         if (tp_core_count == 0)
            break;
         supported = operation->pad.before_x <= 2 &&
                     operation->pad.after_x <= 2 &&
                     operation->pad.before_y <= 2 &&
                     operation->pad.after_y <= 2 &&
                     operation->pad.before_z <= 2 &&
                     operation->pad.after_z <= 2;
         break;
      }
      case PIPE_ML_OPERATION_TYPE_POOLING: {
         struct pipe_tensor *in = operation->input_tensors[0];
         struct pipe_tensor *out = operation->output_tensors[0];

         if (operation->pooling.type == PIPE_ML_POOLING_TYPE_MAX) {
            supported = cpu_operation_supported(screen, operation, "ETNA_ML_NO_MAX_POOL") &&
                        in->dims[3] == out->dims[3] &&
                        operation->pooling.stride_x == operation->pooling.stride_y &&
                        operation->pooling.stride_x > 0 &&
                        operation->pooling.padding_top < operation->pooling.filter_height &&
                        operation->pooling.padding_left < operation->pooling.filter_width;
            break;
         }

         bool global = out->dims[1] == 1 && out->dims[2] == 1 &&
                       operation->pooling.filter_height == in->dims[1] &&
                       operation->pooling.filter_width == in->dims[2];

         /* Average pooling as a depthwise convolution (lower_operations()):
          * only where every window is whole (no padding, which TFLite
          * averages over the valid pixels only), as one window over the
          * whole input (global average pooling, MobileNet) or with stride 1.
          * Measured on the HW_V83 NN engine only. */
         supported = screen->specs.nn_core_version >= 8 &&
                     operation->pooling.type == PIPE_ML_POOLING_TYPE_AVG &&
                     in->dims[0] == 1 &&
                     operation->pooling.filter_height * operation->pooling.filter_width > 1 &&
                     (global ||
                      operation->pooling.filter_height == operation->pooling.filter_width) &&
                     operation->pooling.padding_top == 0 &&
                     operation->pooling.padding_bottom == 0 &&
                     operation->pooling.padding_left == 0 &&
                     operation->pooling.padding_right == 0 &&
                     operation->pooling.filter_height <= 15 &&
                     operation->pooling.filter_width <= 15 &&
                     (global || (operation->pooling.stride_x == 1 &&
                                 operation->pooling.stride_y == 1)) &&
                     in->dims[3] == out->dims[3] &&
                     tensor_quantization_supported(in) &&
                     tensor_quantization_supported(out);
         break;
      }
      case PIPE_ML_OPERATION_TYPE_FULLY_CONNECTED: {
         const struct pipe_tensor *in = operation->input_tensors[0];
         const struct pipe_tensor *weights = operation->fcon.weight_tensor;

         /* One input vector, as long as a row of the weights, and per-tensor
          * quantization. */
         supported = in->dims[0] == 1 && in->dims[1] == 1 && in->dims[2] == 1 &&
                     in->dims[3] == weights->dims[3] &&
                     in->dims[3] < 1280 &&
                     weights->scales == NULL && weights->zero_points == NULL;
         break;
      }
      case PIPE_ML_OPERATION_TYPE_TRANSPOSE: {
         if (operation->transpose.perm[0] == 0 &&
             operation->transpose.perm[1] == 3 &&
             operation->transpose.perm[2] == 1 &&
             operation->transpose.perm[3] == 2)
            supported = true;  /* Channels-last to channels-first */
         if (operation->transpose.perm[0] == 0 &&
             operation->transpose.perm[1] == 2 &&
             operation->transpose.perm[2] == 3 &&
             operation->transpose.perm[3] == 1)
            supported = true;  /* Channels-first to channels-last */
         break;
      }
      case PIPE_ML_OPERATION_TYPE_RESHAPE:
         supported = true;
         break;
      case PIPE_ML_OPERATION_TYPE_RELU:
      case PIPE_ML_OPERATION_TYPE_ABSOLUTE:
      case PIPE_ML_OPERATION_TYPE_LOGISTIC:
         supported = tp_core_count > 0;
         break;
      case PIPE_ML_OPERATION_TYPE_RESIZE: {
         struct pipe_tensor *in = operation->input_tensors[0];
         struct pipe_tensor *out = operation->output_tensors[0];

         supported = cpu_operation_supported(screen, operation, "ETNA_ML_NO_RESIZE") &&
                     out->dims[1] == 2 * in->dims[1] &&
                     out->dims[2] == 2 * in->dims[2] &&
                     out->dims[3] == in->dims[3];
         break;
      }
      case PIPE_ML_OPERATION_TYPE_STRIDED_SLICE: {
         struct pipe_tensor *in = operation->input_tensors[0];

         /* Only a range of whole channels. */
         supported = cpu_operation_supported(screen, operation, "ETNA_ML_NO_SLICE");
         for (unsigned d = 0; d < 4; d++) {
            supported &= operation->slice.strides[d] == 1;
            if (d < 3)
               supported &= operation->slice.begin[d] == 0 &&
                            operation->slice.end[d] == in->dims[d];
         }
         break;
      }
      case PIPE_ML_OPERATION_TYPE_LUT: {
         struct pipe_tensor *in = operation->input_tensors[0];
         struct pipe_tensor *out = operation->output_tensors[0];
         uint64_t in_size = (uint64_t)in->dims[0] * in->dims[1] * in->dims[2] * in->dims[3];
         uint64_t out_size = (uint64_t)out->dims[0] * out->dims[1] * out->dims[2] * out->dims[3];

         supported = screen->specs.nn_core_version >= 8 &&
                     etna_core_has_feature(info, ETNA_FEATURE_FP_INIMAGE_POST_SCALE) &&
                     in->type_size == 1 && out->type_size == 1 &&
                     in_size > 0 && in_size == out_size &&
                     in_size <= 4ULL * 128u * 65535u &&
                     ((in_size % 4 == 0) || in_size <= 64ULL * 65535u) &&
                     tensor_quantization_supported(in) &&
                     tensor_quantization_supported(out);
         break;
      }
      default:
         return false;
   }

   return supported;
}

/* ETNA_ML_PROFILE=1: run the jobs one at a time and print the time of each.
 * The sum is larger than a normal invoke: every job waits for the CPU. */
static bool
profile_enabled(void)
{
   const char *env = getenv("ETNA_ML_PROFILE");
   return env && env[0] && strcmp(env, "0") != 0;
}

static void
set_label(struct etna_vip_instruction *instruction, const struct etna_operation *operation)
{
   static const char *tp[] = {
      [ETNA_ML_TP_TRANSPOSE] = "cpu-transpose", [ETNA_ML_TP_DETRANSPOSE] = "cpu-detranspose",
      [ETNA_ML_TP_RESHUFFLE] = "cpu-reshuffle", [ETNA_ML_TP_PAD] = "cpu-pad",
      [ETNA_ML_TP_RELU] = "relu", [ETNA_ML_TP_ABSOLUTE] = "abs", [ETNA_ML_TP_LOGISTIC] = "logistic",
      [ETNA_ML_TP_MAX_POOL] = "cpu-maxpool", [ETNA_ML_TP_RESIZE_2X] = "cpu-resize",
   };
   const char *name;

   if (operation->type == ETNA_JOB_TYPE_TP)
      name = tp[operation->tp_type];
   else if (operation->type == ETNA_JOB_TYPE_SH)
      name = operation->sh_type == ETNA_ML_SH_LUT ? "sh-lut" : "sh-copy";
   else if (operation->addition)
      name = "nn-add";
   else if (operation->depthwise)
      name = "nn-dw";
   else
      name = operation->has_sp_lut ? "nn-conv-lut" : "nn-conv";

   snprintf(instruction->label, sizeof(instruction->label), "%s %ux%ux%u>%ux%ux%u k%ux%u s%u",
            name, operation->input_width, operation->input_height, operation->input_channels,
            operation->output_width, operation->output_height, operation->output_channels,
            operation->weight_width, operation->weight_height, operation->stride);
}

static void
profile_job(struct pipe_context *pctx, const char *label, struct pipe_resource *output,
            int64_t *last)
{
   if (output) {
      struct pipe_transfer *transfer = NULL;
      pipe_buffer_map(pctx, output, PIPE_MAP_READ, &transfer);
      pipe_buffer_unmap(pctx, transfer);
   }
   int64_t now = os_time_get_nano();
   fprintf(stderr, "etnaviv/ml: profile %8.3f ms  %s\n", (now - *last) / 1e6, label);
   *last = now;
}

struct pipe_ml_subgraph *
etna_ml_subgraph_create(struct pipe_ml_device *pdevice,
                        const struct pipe_ml_operation *poperations,
                        unsigned count)
{
   struct etna_screen *screen = etna_ml_device_screen(pdevice);
   unsigned nn_core_count = etna_ml_get_core_info(screen)->nn_core_count;
   struct etna_ml_subgraph *subgraph;
   struct list_head operations;
   unsigned tensor_count;

   if (nn_core_count < 1) {
      fprintf(stderr, "We need at least 1 NN core to do anything useful.\n");
      abort();
   }

   subgraph = calloc(1, sizeof(*subgraph));
   tensor_count = count_tensors(poperations, count);

   list_inithead(&operations);

   subgraph->base.device = pdevice;
   subgraph->screen = screen;
   subgraph->operations = UTIL_DYNARRAY_INIT;

   subgraph->tensors = UTIL_DYNARRAY_INIT;
   if (!util_dynarray_resize(&subgraph->tensors, struct etna_ml_tensor*, tensor_count))
      return NULL;
   memset(util_dynarray_begin(&subgraph->tensors), 0, subgraph->tensors.size);

   subgraph->first_internal_tensor = tensor_count;
   lower_operations(subgraph, poperations, count, &operations);

   list_for_each_entry(struct etna_operation, operation, &operations, link) {
      struct etna_vip_instruction instruction = {0};

      switch(operation->type) {
         case ETNA_JOB_TYPE_NN:
            etna_ml_compile_operation_nn(subgraph, operation, &instruction);
            break;
         case ETNA_JOB_TYPE_TP:
            etna_ml_compile_operation_tp(subgraph, operation, &instruction);
            break;
         case ETNA_JOB_TYPE_SH:
            etna_ml_compile_operation_sh(subgraph, operation, &instruction);
            break;
         case ETNA_JOB_TYPE_CONCAT:
         case ETNA_JOB_TYPE_SPLIT:
         case ETNA_JOB_TYPE_BYPASS:
            continue;
      }

      if (profile_enabled())
         set_label(&instruction, operation);

      util_dynarray_append(&subgraph->operations, instruction);
   }

   etna_ml_nn_plan_overlap(subgraph);

   list_for_each_entry_safe(struct etna_operation, operation, &operations, link) {
      free(operation->weight_tensor);
      free(operation->weight_scales);
      free(operation->bias_tensor);
      free(operation);
   }

   return &subgraph->base;
}

static void
dump_buffer(const uint8_t *ptr, char *name, int operation_nr, int suboperation_nr, int offset, unsigned size)
{
   char buffer[255];

   snprintf(buffer, sizeof(buffer), "mesa-%s-%03u-%03u.bin", name, operation_nr, suboperation_nr);

   ML_DBG("Dumping buffer from 0x%lx at offset %d with size %d to %s\n", ptr, offset, size, buffer);

   FILE *f = fopen(buffer, "wb");
   assert(f);
   fwrite(ptr + offset, 1, size, f);
   if(ferror(f)) {
      ML_DBG("Error in writing to file: %s\n", strerror(errno));
   }
   fflush(f);
   fclose(f);
}

static void
dump_bo(struct etna_bo *bo, char *name, int operation_nr, int suboperation_nr, int offset, int size)
{
   const uint8_t *map = etna_bo_map(bo);
   if (size == 0)
      size = etna_bo_size(bo) - offset;
   dump_buffer(map, name, operation_nr, suboperation_nr, offset, size);
}

static void
init_npu(struct pipe_context *pctx)
{
   struct etna_context *ctx = etna_context(pctx);
   struct etna_cmd_stream *stream = ctx->stream;

   /* These zeroes match the blob's cmdstream. They are here to make diff'ing easier.*/
   etna_cmd_stream_emit(stream, 0x0);
   etna_cmd_stream_emit(stream, 0x0);
   etna_cmd_stream_emit(stream, 0x0);
   etna_cmd_stream_emit(stream, 0x0);
   etna_cmd_stream_emit(stream, 0x0);
   etna_cmd_stream_emit(stream, 0x0);
   etna_cmd_stream_emit(stream, 0x0);
   etna_cmd_stream_emit(stream, 0x0);

   etna_set_state(stream, VIVS_PA_SYSTEM_MODE, VIVS_PA_SYSTEM_MODE_PROVOKING_VERTEX_LAST |
                                               VIVS_PA_SYSTEM_MODE_HALF_PIXEL_CENTER);
   etna_set_state(stream, VIVS_GL_API_MODE, VIVS_GL_API_MODE_OPENCL);

   etna_cmd_stream_emit(stream, 0x0);
   etna_cmd_stream_emit(stream, 0x0);

   pctx->flush(pctx, NULL, 0);
}

static void
close_batch(struct pipe_context *pctx)
{
   struct etna_context *ctx = etna_context(pctx);
   struct etna_cmd_stream *stream = ctx->stream;

   unsigned cache = VIVS_GL_FLUSH_CACHE_DEPTH | VIVS_GL_FLUSH_CACHE_COLOR | VIVS_GL_FLUSH_CACHE_UNK10;
   if (!DBG_ENABLED(ETNA_DBG_NPU_PARALLEL))
      cache |= VIVS_GL_FLUSH_CACHE_UNK11 | VIVS_GL_FLUSH_CACHE_SHADER_L1;

   etna_set_state(stream, VIVS_GL_FLUSH_CACHE, cache);
   etna_set_state(stream, VIVS_GL_FLUSH_CACHE, cache);

   etna_cmd_stream_emit(stream, 0x0);
   etna_cmd_stream_emit(stream, 0x0);

   ctx->dirty = 0;
}

static void
reset_input_staging(struct etna_ml_subgraph *subgraph)
{
   unsigned n_ops = util_dynarray_num_elements(&subgraph->operations, struct etna_vip_instruction);

   if (subgraph->staging.job_bufs)
      for (unsigned k = 0; k < n_ops; k++)
         free(subgraph->staging.job_bufs[k]);
   if (subgraph->staging.input_bufs)
      for (unsigned i = 0; i < subgraph->staging.inputs_count; i++)
         free(subgraph->staging.input_bufs[i]);
   free(subgraph->staging.job_bufs);
   free(subgraph->staging.input_bufs);
   free(subgraph->staging.input_idxs);
   free(subgraph->staging.write_input);
   memset(&subgraph->staging, 0, sizeof(subgraph->staging));

   util_dynarray_foreach(&subgraph->operations, struct etna_vip_instruction, operation) {
      operation->cpu_staged = false;
      operation->cpu_staged_write = false;
   }
}

/* Does a tensor of the TFLite graph, other than skip_idx, use this resource?
 * Then the data must be in the NPU buffer even if no NPU job reads it (a
 * reshape of a subgraph input that is also a subgraph output, a concat). */
static bool
resource_has_graph_tensor(struct etna_ml_subgraph *subgraph, struct pipe_resource *res,
                          unsigned skip_idx)
{
   unsigned n = MIN2(subgraph->first_internal_tensor,
                     util_dynarray_num_elements(&subgraph->tensors, struct etna_ml_tensor *));

   for (unsigned j = 0; j < n; j++) {
      struct etna_ml_tensor *t = *util_dynarray_element(&subgraph->tensors, struct etna_ml_tensor *, j);
      if (j != skip_idx && t && t->resource == res)
         return true;
   }
   return false;
}

static bool
instruction_reads_resource(const struct etna_vip_instruction *operation, struct pipe_resource *res)
{
   if (operation->input == res)
      return true;

   struct etna_bo *bo = etna_buffer_resource(res)->bo;
   for (unsigned r = 0; r < operation->num_reads; r++)
      if (operation->reads[r].bo == bo)
         return true;

   return false;
}

/* Without TP units the transposes and reshuffles run on the CPU, each one
 * reading and writing uncached NPU buffers, and the first ones sit between
 * the input copy and the first NN job. Those that only depend on subgraph
 * inputs are done while the inputs are copied in, on cached memory, and only
 * the data that an NPU job or the subgraph output reads is written to the NPU
 * buffers (for MobileNet: the reshuffled input, not the raw and transposed
 * copies). */
static void
plan_input_staging(struct etna_ml_subgraph *subgraph, unsigned tp_core_count,
                   unsigned inputs_count, unsigned input_idxs[])
{
   unsigned n_ops = util_dynarray_num_elements(&subgraph->operations, struct etna_vip_instruction);
   struct etna_vip_instruction *ops = util_dynarray_begin(&subgraph->operations);
   struct staged_buf {
      struct pipe_resource *res;
      unsigned offset;
      unsigned size;
      int producer; /* instruction index, or -1 - input */
      unsigned staged_readers;
      bool needed;
      bool valid;
   } *bufs = calloc(inputs_count + n_ops, sizeof(*bufs));
   unsigned n = 0;

   reset_input_staging(subgraph);
   subgraph->staging.inputs_count = inputs_count;
   subgraph->staging.input_idxs = calloc(inputs_count, sizeof(unsigned));
   subgraph->staging.write_input = calloc(inputs_count, sizeof(bool));
   subgraph->staging.input_bufs = calloc(inputs_count, sizeof(uint8_t *));
   subgraph->staging.job_bufs = calloc(n_ops, sizeof(uint8_t *));
   assert(bufs && subgraph->staging.input_idxs && subgraph->staging.write_input &&
          subgraph->staging.input_bufs && subgraph->staging.job_bufs);

   for (unsigned i = 0; i < inputs_count; i++) {
      struct etna_ml_tensor *tensor = etna_ml_get_tensor(subgraph, input_idxs[i]);

      subgraph->staging.input_idxs[i] = input_idxs[i];
      bufs[n++] = (struct staged_buf) {
         .res = tensor->resource, .offset = tensor->offset, .size = tensor->size,
         .producer = -1 - (int)i, .valid = true,
      };
   }

   for (unsigned k = 0; k < n_ops; k++) {
      struct etna_vip_instruction *operation = &ops[k];
      int src = -1;

      if (tp_core_count == 0 && operation->type == ETNA_JOB_TYPE_TP &&
          (operation->tp_type == ETNA_ML_TP_TRANSPOSE ||
           operation->tp_type == ETNA_ML_TP_DETRANSPOSE ||
           operation->tp_type == ETNA_ML_TP_RESHUFFLE)) {
         unsigned in_size = etna_ml_tp_cpu_input_size(operation);

         for (unsigned b = 0; b < n && src < 0; b++)
            if (bufs[b].valid && bufs[b].res == operation->input &&
                bufs[b].offset == operation->input_offset && bufs[b].size == in_size)
               src = b;
      }

      if (src >= 0) {
         operation->cpu_staged = true;
         operation->cpu_staged_src = bufs[src].producer;
         bufs[src].staged_readers++;
         subgraph->staging.job_bufs[k] = malloc(etna_ml_tp_cpu_output_size(operation));
         assert(subgraph->staging.job_bufs[k]);
         bufs[n++] = (struct staged_buf) {
            .res = operation->output, .offset = operation->output_offset,
            .size = etna_ml_tp_cpu_output_size(operation),
            .producer = k, .valid = true,
         };
         continue;
      }

      for (unsigned b = 0; b < n; b++) {
         if (instruction_reads_resource(operation, bufs[b].res))
            bufs[b].needed = true;
         if (operation->output == bufs[b].res) {
            /* Written on the NPU: later jobs must not take it from the CPU copy. */
            bufs[b].needed = true;
            bufs[b].valid = false;
         }
      }
   }

   for (unsigned b = 0; b < n; b++) {
      bool write = bufs[b].needed || bufs[b].staged_readers == 0;

      if (bufs[b].producer < 0) {
         unsigned i = -1 - bufs[b].producer;
         write |= resource_has_graph_tensor(subgraph, bufs[b].res, input_idxs[i]);
         subgraph->staging.write_input[i] = write;
      } else {
         struct etna_vip_instruction *operation = &ops[bufs[b].producer];
         write |= !operation->tp_cpu.output_internal ||
                  resource_has_graph_tensor(subgraph, bufs[b].res, ~0u);
         operation->cpu_staged_write = write;
      }
   }

   ML_DBG("Input staging:");
   for (unsigned k = 0; k < n_ops; k++)
      if (ops[k].cpu_staged)
         ML_DBG(" job %u (tp %d, from %d%s)", k, ops[k].tp_type, ops[k].cpu_staged_src,
                ops[k].cpu_staged_write ? ", written" : "");
   for (unsigned i = 0; i < inputs_count; i++)
      ML_DBG(" input %u%s", i, subgraph->staging.write_input[i] ? " written" : " not written");
   ML_DBG("\n");

   free(bufs);
   subgraph->staging.planned = true;
}

static void
write_input(struct pipe_context *pctx, struct etna_ml_subgraph *subgraph, unsigned i,
            const uint8_t *data)
{
   struct etna_ml_tensor *tensor = etna_ml_get_tensor(subgraph, subgraph->staging.input_idxs[i]);

   pipe_buffer_write(pctx, tensor->resource, tensor->offset, tensor->size, data);
}

static void
stage_inputs(struct pipe_context *pctx, struct etna_ml_subgraph *subgraph,
             void *inputs[], bool is_signed[])
{
   unsigned n_ops = util_dynarray_num_elements(&subgraph->operations, struct etna_vip_instruction);
   struct etna_vip_instruction *ops = util_dynarray_begin(&subgraph->operations);
   const uint8_t **input_data = alloca(subgraph->staging.inputs_count * sizeof(*input_data));

   for (unsigned i = 0; i < subgraph->staging.inputs_count; i++) {
      struct etna_ml_tensor *tensor = etna_ml_get_tensor(subgraph, subgraph->staging.input_idxs[i]);
      const uint8_t *src = inputs[i];

      if (is_signed[i]) {
         /* The NPU works on unsigned data: move the zero point by 128. */
         uint8_t *buf = subgraph->staging.input_bufs[i];

         if (!buf) {
            buf = subgraph->staging.input_bufs[i] = malloc(tensor->size);
            assert(buf);
         }
         unsigned k = 0;
#if defined(__aarch64__)
         /* The byte loop is not vectorized and took 1.3-1.9 ms for a
          * 640x640x3 image on a Cortex-A76. */
         for (; k + 64 <= tensor->size; k += 64) {
            uint8x16x4_t v = vld1q_u8_x4(src + k);
            v.val[0] = veorq_u8(v.val[0], vdupq_n_u8(0x80));
            v.val[1] = veorq_u8(v.val[1], vdupq_n_u8(0x80));
            v.val[2] = veorq_u8(v.val[2], vdupq_n_u8(0x80));
            v.val[3] = veorq_u8(v.val[3], vdupq_n_u8(0x80));
            vst1q_u8_x4(buf + k, v);
         }
#endif
         for (; k < tensor->size; k++)
            buf[k] = src[k] ^ 0x80;
         src = buf;
      }

      input_data[i] = src;
      if (subgraph->staging.write_input[i])
         write_input(pctx, subgraph, i, src);
   }

   for (unsigned k = 0; k < n_ops; k++) {
      struct etna_vip_instruction *operation = &ops[k];
      const uint8_t *src;

      if (!operation->cpu_staged)
         continue;

      if (operation->cpu_staged_src < 0)
         src = input_data[-1 - operation->cpu_staged_src];
      else
         src = subgraph->staging.job_bufs[operation->cpu_staged_src];

      etna_ml_tp_cpu_run(operation, src, subgraph->staging.job_bufs[k]);

      if (operation->cpu_staged_write)
         pipe_buffer_write(pctx, operation->output, operation->output_offset,
                           etna_ml_tp_cpu_output_size(operation),
                           subgraph->staging.job_bufs[k]);
   }
}

void
etna_ml_subgraph_invoke(struct pipe_context *pctx, struct pipe_ml_subgraph *psubgraph,
                        unsigned inputs_count, unsigned input_idxs[], void *inputs[],
                        bool is_signed[])
{
   struct etna_context *ctx = etna_context(pctx);
   unsigned tp_core_count = etna_ml_get_core_info(ctx->screen)->tp_core_count;
   struct etna_ml_subgraph *subgraph = (struct etna_ml_subgraph *)(psubgraph);
   struct etna_cmd_stream *stream = ctx->stream;
   if (!ctx->ml_initialized) {
      init_npu(pctx);
      ctx->ml_initialized = true;
   }

   bool has_gpu_cmds = false;
   bool sp_prog_loaded = false;

   bool replan = !subgraph->staging.planned ||
                 subgraph->staging.inputs_count != inputs_count;
   for (unsigned i = 0; !replan && i < inputs_count; i++)
      replan = subgraph->staging.input_idxs[i] != input_idxs[i];
   if (replan)
      plan_input_staging(subgraph, tp_core_count, inputs_count, input_idxs);

   bool profile = profile_enabled();
   bool batching = !DBG_ENABLED(ETNA_DBG_NPU_NO_BATCHING) && !profile;
   int64_t last = os_time_get_nano();

   stage_inputs(pctx, subgraph, inputs, is_signed);
   if (profile)
      profile_job(pctx, "copy inputs (with staged transposes)", NULL, &last);

   static unsigned i = 0;
   util_dynarray_foreach(&subgraph->operations, struct etna_vip_instruction, operation) {

      if (operation->cpu_staged) {
         i++;
         continue;
      }

      if (DBG_ENABLED(ETNA_DBG_DUMP_SHADERS)) {
         struct pipe_transfer *transfer = NULL;
         pipe_buffer_map(pctx, operation->input, PIPE_MAP_READ, &transfer);
         dump_bo(etna_buffer_resource(operation->input)->bo, "input", i, 0, operation->input_offset, 0);
         pipe_buffer_unmap(pctx, transfer);

         switch (operation->type) {
            case ETNA_JOB_TYPE_TP:
               for (unsigned j = 0; j < tp_core_count && operation->configs[j]; j++) {
                  dump_bo(operation->configs[j], "tp", i, j, 0, 0);
                  if (operation->pwl_lut)
                     dump_bo(operation->pwl_lut, "lut", i, j, 0, 0);
               }
               break;
            case ETNA_JOB_TYPE_NN:
               dump_bo(operation->configs[0], "nn", i, 0, 0, 0);
               dump_bo(operation->coefficients, "compressed", i, 0, 0, 0);
               break;
            case ETNA_JOB_TYPE_SH:
               if (operation->kernel)
                  dump_bo(operation->kernel, "sh", i, 0, 0, 0);
               if (operation->pwl_lut)
                  dump_bo(operation->pwl_lut, "lut", i, 0, 0, 0);
               break;
            default:
               UNREACHABLE("Unsupported ML operation type");
         }
      }

      if (operation->type == ETNA_JOB_TYPE_TP && tp_core_count == 0) {
         if (has_gpu_cmds) {
            if (batching)
               close_batch(pctx);
            pctx->flush(pctx, NULL, 0);
            stream = ctx->stream;
            has_gpu_cmds = false;
            sp_prog_loaded = false;
         }

         etna_ml_execute_operation_tp_cpu(pctx, operation);
         if (profile)
            profile_job(pctx, operation->label, NULL, &last);

         if (DBG_ENABLED(ETNA_DBG_DUMP_SHADERS)) {
            struct pipe_transfer *transfer = NULL;
            pipe_buffer_map(pctx, operation->output, PIPE_MAP_READ, &transfer);
            dump_bo(etna_buffer_resource(operation->output)->bo, "output", i, 0, operation->output_offset, 0);
            pipe_buffer_unmap(pctx, transfer);
         }

         i++;
         continue;
      }

      if (!has_gpu_cmds && batching) {
         /* These zeroes match the blob's cmdstream. They are here to make diff'ing easier.*/
         etna_cmd_stream_emit(stream, 0x0);
         etna_cmd_stream_emit(stream, 0x0);
         etna_cmd_stream_emit(stream, 0x0);
         etna_cmd_stream_emit(stream, 0x0);
         etna_cmd_stream_emit(stream, 0x0);
         etna_cmd_stream_emit(stream, 0x0);
         etna_cmd_stream_emit(stream, 0x0);
         etna_cmd_stream_emit(stream, 0x0);
         has_gpu_cmds = true;
      }

      if (!batching) {
         /* These zeroes match the blob's cmdstream. They are here to make diff'ing easier.*/
         etna_cmd_stream_emit(stream, 0x0);
         etna_cmd_stream_emit(stream, 0x0);
         etna_cmd_stream_emit(stream, 0x0);
         etna_cmd_stream_emit(stream, 0x0);
         etna_cmd_stream_emit(stream, 0x0);
         etna_cmd_stream_emit(stream, 0x0);
         etna_cmd_stream_emit(stream, 0x0);
         etna_cmd_stream_emit(stream, 0x0);
         has_gpu_cmds = true;
      }

      for (unsigned j = 0; j < MAX_CONFIG_BOS && operation->configs[j]; j++)
         etna_cmd_stream_ref_bo(stream, operation->configs[j], ETNA_RELOC_READ);
      if (operation->coefficients)
         etna_cmd_stream_ref_bo(stream, operation->coefficients, ETNA_RELOC_READ);
      if (operation->pwl_lut)
         etna_cmd_stream_ref_bo(stream, operation->pwl_lut, ETNA_RELOC_READ);
      if (operation->kernel)
         etna_cmd_stream_ref_bo(stream, operation->kernel, ETNA_RELOC_READ);
      etna_cmd_stream_ref_bo(stream, etna_buffer_resource(operation->input)->bo, ETNA_RELOC_READ);
      etna_cmd_stream_ref_bo(stream, etna_buffer_resource(operation->output)->bo, ETNA_RELOC_WRITE);

      switch (operation->type) {
         case ETNA_JOB_TYPE_TP:
            etna_ml_emit_operation_tp(pctx, subgraph, operation, i);
            break;
         case ETNA_JOB_TYPE_NN:
            if (operation->has_sp_lut && !sp_prog_loaded) {
               etna_ml_emit_sp_lut_program(pctx);
               sp_prog_loaded = true;
            }
            etna_ml_emit_operation_nn(pctx, subgraph, operation, i);
            break;
         case ETNA_JOB_TYPE_SH:
            etna_ml_emit_operation_sh(pctx, subgraph, operation, i);
            sp_prog_loaded = false;
            break;
         default:
            UNREACHABLE("Unsupported ML operation type");
      }

      if (!batching) {
         ML_DBG("Running operation %d - %d\n", i, operation->type);
         close_batch(pctx);

         if (DBG_ENABLED(ETNA_DBG_DUMP_SHADERS))
            dump_buffer((uint8_t *)ctx->stream->buffer, "cmd", i, 0, 0, ctx->stream->offset * 4);

         pctx->flush(pctx, NULL, 0);

         if (DBG_ENABLED(ETNA_DBG_DUMP_SHADERS)) {
            struct pipe_transfer *transfer = NULL;

            pipe_buffer_map(pctx, operation->output, PIPE_MAP_READ, &transfer);
            dump_bo(etna_buffer_resource(operation->output)->bo, "output", i, 0, operation->output_offset, 0);
            pipe_buffer_unmap(pctx, transfer);
         }

         if (profile)
            profile_job(pctx, operation->label, operation->output, &last);

         stream = ctx->stream;
         has_gpu_cmds = false;
         sp_prog_loaded = false;
      }

      i++;
   }

   if (has_gpu_cmds && batching)
      close_batch(pctx);

   if (has_gpu_cmds && DBG_ENABLED(ETNA_DBG_FLUSH_ALL))
      pctx->flush(pctx, NULL, 0);
}

static inline void
xor_sign_bit_u8(uint8_t *buf, unsigned size)
{
   unsigned k = 0;
#if defined(__aarch64__)
   uint8x16_t mask = vdupq_n_u8(0x80);
   for (; k + 16 <= size; k += 16)
      vst1q_u8(buf + k, veorq_u8(vld1q_u8(buf + k), mask));
#endif
   for (; k < size; k++)
      buf[k] ^= 0x80;
}

void
etna_ml_subgraph_read_outputs(struct pipe_context *context, struct pipe_ml_subgraph *psubgraph,
                              unsigned outputs_count, unsigned output_idxs[], void *outputs[],
                              bool is_signed[])
{
   struct etna_ml_subgraph *subgraph = (struct etna_ml_subgraph *)(psubgraph);
   unsigned operation_count = util_dynarray_num_elements(&subgraph->operations, struct etna_vip_instruction);
   struct etna_vip_instruction *last_operation;

   if (operation_count > 0) {
      last_operation = util_dynarray_element(&subgraph->operations,
                                             struct etna_vip_instruction,
                                             operation_count - 1);

      if (DBG_ENABLED(ETNA_DBG_ML_MSGS)) {
         long start, end;
         struct timespec time;

         clock_gettime(CLOCK_MONOTONIC, &time);
         start = (long)time.tv_sec * 1000 + (long)time.tv_nsec / 1000000;

         context->flush(context, NULL, 0);

         struct pipe_transfer *transfer = NULL;
         pipe_buffer_map(context, last_operation->output, PIPE_MAP_READ, &transfer);
         pipe_buffer_unmap(context, transfer);

         clock_gettime(CLOCK_MONOTONIC, &time);
         end = (long)time.tv_sec * 1000 + (long)time.tv_nsec / 1000000;
         ML_DBG("Running the NN job took %ld ms.\n", (end - start));
      } else
         context->flush(context, NULL, 0);
   }

   int64_t last = os_time_get_nano();

   for (int i = 0; i < outputs_count; i++) {
      struct etna_ml_tensor *tensor = etna_ml_get_tensor(subgraph, output_idxs[i]);
      struct pipe_resource *res = tensor->resource;

      if (tensor->exp_layout == ETNA_ML_LAYOUT_NHWC &&
          tensor->act_layout == ETNA_ML_LAYOUT_NCHW &&
          (tensor->dims[1] * tensor->dims[2]) > 1 && tensor->dims[3] > 1) {
         /* Still in the NN engine's channels-first order: a subgraph output
          * that is also consumed inside the subgraph (it gets no detranspose
          * job), or a reshape of NCHW data (dims are those of the reshape
          * input). The CPU consumer expects NHWC. */
         unsigned h = tensor->dims[1], w = tensor->dims[2], c = tensor->dims[3];
         uint8_t *dst = outputs[i];
         /* The buffer is write-combined: read it once, sequentially, into
          * cached memory before the strided transpose. */
         uint8_t *src = malloc(h * w * c);
         if (!src) {
            fprintf(stderr, "etnaviv/ml: out of memory reading output tensor (%u bytes)\n",
                    h * w * c);
            continue;
         }
         pipe_buffer_read(context, res, tensor->offset, h * w * c, src);
         etna_ml_transpose_2d_u8(src, dst, c, h * w);
         if (is_signed[i])
            xor_sign_bit_u8(dst, h * w * c);
         free(src);
         continue;
      }

      pipe_buffer_read(context, res, tensor->offset, tensor->size, outputs[i]);
      if (is_signed[i])
         xor_sign_bit_u8(outputs[i], tensor->size);
   }

   if (profile_enabled())
      profile_job(context, "read outputs", NULL, &last);
}

void
etna_ml_subgraph_destroy(struct pipe_ml_device *pdevice, struct pipe_ml_subgraph *psubgraph)
{
   struct etna_ml_subgraph *subgraph = (struct etna_ml_subgraph *)(psubgraph);

   reset_input_staging(subgraph);

   util_dynarray_foreach(&subgraph->operations, struct etna_vip_instruction, operation) {
      for (unsigned j = 0; j < MAX_CONFIG_BOS && operation->configs[j]; j++)
         etna_bo_del(operation->configs[j]);
      etna_bo_del(operation->coefficients);
      etna_bo_del(operation->pwl_lut);
      etna_bo_del(operation->kernel);
      pipe_resource_reference(&operation->input, NULL);
      pipe_resource_reference(&operation->output, NULL);
   }
   util_dynarray_fini(&subgraph->operations);

   util_dynarray_foreach(&subgraph->tensors, struct etna_ml_tensor*, tensor) {
      if (!*tensor)
         continue;
      pipe_resource_reference(&(*tensor)->resource, NULL);
      free(*tensor);
   }
   util_dynarray_fini(&subgraph->tensors);

   free(subgraph);
}
