/*
 * Copyright (c) 2026 Tim Michals <tcmichals@gmail.com>
 * SPDX-License-Identifier: MIT
 */

#ifndef H_ETNA_ML_SH
#define H_ETNA_ML_SH

#include "etnaviv_ml.h"

void
etna_ml_lower_lut(struct etna_ml_subgraph *subgraph,
                  const struct pipe_ml_operation *poperation,
                  struct etna_operation *operation);

void
etna_ml_lower_sh_copy(struct etna_ml_subgraph *subgraph,
                      unsigned size,
                      struct etna_operation *operation);

void
etna_ml_compile_operation_sh(struct etna_ml_subgraph *subgraph,
                             const struct etna_operation *operation,
                             struct etna_vip_instruction *instruction);

void
etna_ml_emit_operation_sh(struct pipe_context *pctx,
                          struct etna_ml_subgraph *subgraph,
                          struct etna_vip_instruction *operation,
                          unsigned idx);

#endif
