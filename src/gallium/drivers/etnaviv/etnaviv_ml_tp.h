/*
 * Copyright (c) 2023-2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#include "etnaviv_ml.h"

void
etna_ml_lower_transpose(struct etna_ml_subgraph *subgraph,
                        const struct pipe_tensor *input_tensor,
                        struct etna_operation *operation);

void
etna_ml_lower_detranspose(struct etna_ml_subgraph *subgraph,
                          const struct pipe_tensor *output_tensor,
                          struct etna_operation *operation);

void
etna_ml_lower_reshuffle(struct etna_ml_subgraph *subgraph,
                        const struct pipe_ml_operation *first_operation,
                        struct etna_operation *operation);

void
etna_ml_lower_pad(struct etna_ml_subgraph *subgraph,
                  const struct pipe_ml_operation *pad,
                  struct etna_operation *operation);

void
etna_ml_lower_relu(struct etna_ml_subgraph *subgraph,
                   const struct pipe_ml_operation *operation,
                   const struct pipe_tensor *input_tensor,
                   struct etna_operation *relu);

void
etna_ml_lower_absolute(struct etna_ml_subgraph *subgraph,
                       const struct pipe_ml_operation *pad,
                       struct etna_operation *operation);

void
etna_ml_lower_logistic(struct etna_ml_subgraph *subgraph,
                       const struct pipe_ml_operation *pad,
                       struct etna_operation *operation);

void
etna_ml_compile_operation_tp(struct etna_ml_subgraph *subgraph,
                             const struct etna_operation *operation,
                             struct etna_vip_instruction *instruction);

void
etna_ml_emit_operation_tp(struct pipe_context *pctx,
                          struct etna_ml_subgraph *subgraph,
                          struct etna_vip_instruction *operation,
                          unsigned idx);

void
etna_ml_lower_max_pool(struct etna_ml_subgraph *subgraph,
                       const struct pipe_ml_operation *poperation,
                       struct etna_operation *operation);

void
etna_ml_lower_resize_2x(struct etna_ml_subgraph *subgraph,
                        const struct pipe_ml_operation *poperation,
                        struct etna_operation *operation);

void
etna_ml_execute_operation_tp_cpu(struct pipe_context *pctx,
                                 struct etna_vip_instruction *operation);

unsigned
etna_ml_tp_cpu_input_size(const struct etna_vip_instruction *operation);

unsigned
etna_ml_tp_cpu_output_size(const struct etna_vip_instruction *operation);

void
etna_ml_tp_cpu_run(const struct etna_vip_instruction *operation,
                   const uint8_t *src, uint8_t *dst);

void
etna_ml_transpose_2d_u8(const uint8_t *src, uint8_t *dst, unsigned rows, unsigned cols);