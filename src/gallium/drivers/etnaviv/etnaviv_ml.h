/*
 * Copyright (c) 2023-2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#ifndef H_ETNA_ML
#define H_ETNA_ML

#include "pipe/p_state.h"
#include "util/u_dynarray.h"
#include "util/macros.h"
#include "etnaviv_context.h"

#define MAX_CONFIG_BOS 4

struct etna_ml_device {
   struct pipe_ml_device base;
};

static inline struct etna_ml_device *
etna_ml_device(struct pipe_ml_device *dev)
{
   return (struct etna_ml_device *)dev;
}

enum etna_job_type {
    ETNA_JOB_TYPE_NN,
    ETNA_JOB_TYPE_TP,
    ETNA_JOB_TYPE_SH,
    ETNA_JOB_TYPE_CONCAT, /* Fake operation, won't execute on HW. Hack will go away after the move to NIR. */
    ETNA_JOB_TYPE_SPLIT, /* Fake operation, won't execute on HW. Hack will go away after the move to NIR. */
    ETNA_JOB_TYPE_BYPASS, /* Fake operation, won't execute on HW. Hack will go away after the move to NIR. */
};

enum etna_ml_sh_type {
   ETNA_ML_SH_LUT,
   ETNA_ML_SH_COPY,
};

enum etna_ml_tp_type {
   ETNA_ML_TP_TRANSPOSE,
   ETNA_ML_TP_DETRANSPOSE,
   ETNA_ML_TP_RESHUFFLE,
   ETNA_ML_TP_PAD,
   ETNA_ML_TP_RELU,
   ETNA_ML_TP_ABSOLUTE,
   ETNA_ML_TP_LOGISTIC,
   ETNA_ML_TP_MAX_POOL, /* CPU only */
   ETNA_ML_TP_RESIZE_2X, /* CPU only */
};

enum etna_ml_tensor_layout {
   ETNA_ML_LAYOUT_ANY = 0,
   ETNA_ML_LAYOUT_NHWC,
   ETNA_ML_LAYOUT_NCHW,
};

struct etna_ml_tensor {
   struct pipe_resource *resource;
   unsigned offset;
   unsigned size;
   enum etna_ml_tensor_layout exp_layout; /* expected */
   enum etna_ml_tensor_layout act_layout; /* actual */
   unsigned dims[4]; /* NHWC dimensions of an operation output, 0 if unknown */
};

struct etna_ml_subgraph {
   struct pipe_ml_subgraph base;
   struct etna_screen *screen;

   struct util_dynarray operations;

   /* Indexed by tensor index */
   struct util_dynarray tensors; /* Contains struct etna_ml_tensor */

   /* Tensors from this index on were added by the lowering (implicit
    * transposes, reshuffles); they are never subgraph inputs or outputs. */
   unsigned first_internal_tensor;

   /* CPU-staged TP jobs that only depend on the subgraph inputs run while the
    * inputs are copied in, on cached memory (see plan_input_staging()). */
   struct {
      bool planned;
      unsigned inputs_count;
      unsigned *input_idxs;
      bool *write_input;   /* the raw input must still reach the NPU buffer */
      uint8_t **input_bufs; /* sign-converted copy of a signed input */
      uint8_t **job_bufs;   /* per instruction: result of a folded TP job */
   } staging;
};

/* A byte range of a buffer object; size 0 means "to the end of the BO". */
struct etna_ml_bo_range {
   struct etna_bo *bo;
   unsigned offset;
   unsigned size;
};

struct etna_vip_instruction {
   enum etna_job_type type;
   enum etna_ml_tp_type tp_type;
   enum etna_ml_sh_type sh_type;

   struct etna_bo *configs[MAX_CONFIG_BOS];
   struct etna_bo *coefficients;
   struct etna_bo *pwl_lut;
   struct pipe_resource *input;
   unsigned input_offset;
   struct pipe_resource *output;
   unsigned output_offset;

   /* HW_V83 NN jobs: the memory the job reads and writes, used to decide
    * whether the next NN job may start before this one has finished
    * (nn_overlap, instruction address + 1). */
   struct etna_ml_bo_range reads[2];
   unsigned num_reads;
   struct etna_ml_bo_range write;
   bool nn_overlap;
   bool has_sp_lut;
   char label[96]; /* for ETNA_ML_PROFILE */

   /* CPU-staged TP job done while the inputs are copied in. Its result is
    * written to the NPU buffer only when cpu_staged_write is set (a job that
    * runs on the NPU, or the subgraph output, reads it). */
   bool cpu_staged;
   bool cpu_staged_write;
   int cpu_staged_src; /* staged job it reads, or -1 - subgraph input */

   struct etna_bo *kernel;

   struct {
      unsigned elem_count;
      unsigned inst_count;
      unsigned temp_regs;
      bool vec4;
   } sh;

   /* Saved parameters for CPU TP fallback when hardware TP_ENGINE == 0 */
   struct {
      unsigned input_width;
      unsigned input_height;
      unsigned input_channels;
      unsigned output_width;
      unsigned output_height;
      unsigned output_channels;
      unsigned stride;
      unsigned weight_width;
      unsigned weight_height;
      unsigned padding_top;
      unsigned padding_left;
      bool padding_same;
      uint8_t input_zero_point;
      bool output_internal;
   } tp_cpu;
};

#define MAX_TENSORS 10
struct etna_operation {
   struct list_head link;

   enum etna_job_type type;
   enum etna_ml_tp_type tp_type;
   enum etna_ml_sh_type sh_type;

   bool addition;
   bool depthwise;
   bool pointwise;
   bool pass_through; /* 1x1 convolution that copies its input */
   bool fully_connected;
   bool pooling_first_pixel;
   unsigned max_pool; /* window of the max pooling behind a stride 2 convolution */
   bool native_stride2; /* HW_V83: the NN engine does the stride itself */
   bool padding_same;
   bool relu;
   bool has_clamp;
   float clamp_min;
   float clamp_max;
   bool has_sp_lut;
   float sp_pre_scale;
   uint8_t sp_pre_zero_point;
   uint8_t lut[256];

   unsigned stride;
   unsigned padding_top;
   unsigned padding_left;
   unsigned bypass_offset; /* of the output in the input */

   unsigned input_tensors[MAX_TENSORS];
   unsigned input_count;
   unsigned input_tensor_sizes[MAX_TENSORS];

   /* The following apply to the first input tensor only */
   unsigned input_width;
   unsigned input_height;
   unsigned input_channels;
   uint8_t input_zero_point;
   float input_scale;

   unsigned output_tensors[MAX_TENSORS];
   unsigned output_count;
   unsigned output_tensor_sizes[MAX_TENSORS];

   /* The following apply to the first output tensor only */
   unsigned output_width;
   unsigned output_height;
   unsigned output_channels;
   uint8_t output_zero_point;
   float output_scale;

   uint8_t *weight_tensor;
   unsigned weight_tensor_size;
   unsigned weight_width;
   unsigned weight_height;
   uint8_t weight_zero_point;
   float weight_scale;
   float *weight_scales;
   bool weight_signed;

   uint8_t addition_offset;

   uint8_t *bias_tensor;
   unsigned bias_tensor_size;

   unsigned pad_before_x;
   unsigned pad_after_x;
   unsigned pad_before_y;
   unsigned pad_after_y;
   unsigned pad_before_z;
   unsigned pad_after_z;
};

#define ML_DBG(fmt, ...)                                  \
   do {                                                   \
      if (DBG_ENABLED(ETNA_DBG_ML_MSGS))                  \
         _debug_printf(fmt, ##__VA_ARGS__);             \
   } while (0)

unsigned etna_ml_allocate_tensor(struct etna_ml_subgraph *subgraph);
void etna_ml_create_tensor(struct etna_ml_subgraph *subgraph, unsigned idx, unsigned size);
struct etna_ml_tensor *etna_ml_get_tensor(struct etna_ml_subgraph *subgraph, unsigned idx);
struct pipe_resource *etna_ml_get_resource(struct etna_ml_subgraph *subgraph, unsigned idx);
unsigned etna_ml_get_offset(struct etna_ml_subgraph *subgraph, unsigned idx);
unsigned etna_ml_get_size(struct etna_ml_subgraph *subgraph, unsigned idx);

struct etna_bo *etna_ml_create_bo(struct etna_screen *screen, size_t size);

struct pipe_resource *etna_ml_create_resource(struct pipe_screen *pscreen, size_t size);

struct etna_core_npu_info *etna_ml_get_core_info(struct etna_screen *screen);

bool
etna_ml_operation_supported(struct pipe_ml_device *pdevice,
                            const struct pipe_ml_operation *operation);

struct pipe_ml_subgraph *
etna_ml_subgraph_create(struct pipe_ml_device *pdevice,
                        const struct pipe_ml_operation *operations,
                        unsigned count);

void
etna_ml_subgraph_invoke(struct pipe_context *pctx, struct pipe_ml_subgraph *psubgraph,
                        unsigned inputs_count, unsigned input_idxs[], void *inputs[], bool is_signed[]);

void
etna_ml_subgraph_read_outputs(struct pipe_context *context, struct pipe_ml_subgraph *subgraph,
                              unsigned outputs_count, unsigned output_idxs[], void *outputs[],
                              bool is_signed[]);

void
etna_ml_subgraph_destroy(struct pipe_ml_device *pdevice, struct pipe_ml_subgraph *subgraph);

#endif
