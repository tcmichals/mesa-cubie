/*
 * Copyright (c) 2026 Tim Michals <tcmichals@gmail.com>
 * SPDX-License-Identifier: MIT
 */

#include <string.h>

#include "pipe/p_state.h"
#include "util/macros.h"
#include "util/u_inlines.h"
#include "util/u_math.h"

#include "hw/state.xml.h"
#include "hw/state_3d.xml.h"
#include "etnaviv_asm.h"
#include "etnaviv_context.h"
#include "etnaviv_debug.h"
#include "etnaviv_emit.h"
#include "etnaviv_ml.h"
#include "etnaviv_ml_sh.h"
#include "etnaviv_resource.h"
#include "etnaviv_screen.h"

static struct etna_inst_src
src_temp(unsigned reg, uint8_t swiz)
{
   return (struct etna_inst_src) {
      .use = 1,
      .rgroup = ISA_REG_GROUP_TEMP,
      .reg = reg,
      .swiz = swiz,
   };
}

static struct etna_inst_src
src_uni0(unsigned reg, uint8_t swiz)
{
   return (struct etna_inst_src) {
      .use = 1,
      .rgroup = ISA_REG_GROUP_UNIFORM_0,
      .reg = reg,
      .swiz = swiz,
   };
}

static struct etna_inst_dst
dst_temp_x(unsigned reg)
{
   return (struct etna_inst_dst) {
      .use = 1,
      .reg = reg,
      .write_mask = ISA_WRMASK_X___,
   };
}

static unsigned
assemble_lut_u8_shader(uint32_t *out, bool vec4)
{
   struct etna_inst insts[32];
   unsigned n = 0;
   uint8_t x = INST_SWIZ_BROADCAST(0);
   uint8_t y = INST_SWIZ_BROADCAST(1);
   uint8_t z = INST_SWIZ_BROADCAST(2);
   uint8_t w = INST_SWIZ_BROADCAST(3);

   memset(insts, 0, sizeof(insts));

   if (!vec4) {
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_BRANCH_BINARY,
         .cond = ISA_COND_GE,
         .type = ISA_TYPE_U32,
         .src[0] = src_temp(0, x),
         .src[1] = src_uni0(0, w),
         .imm = 5,
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_LOAD,
         .type = ISA_TYPE_U8,
         .denorm = 1,
         .dst = dst_temp_x(1),
         .src[0] = src_uni0(0, x),
         .src[1] = src_temp(0, x),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_AND,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(1),
         .src[0] = src_temp(1, x),
         .src[1] = etna_immediate_src(2, 0xffu),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_LOAD,
         .type = ISA_TYPE_U8,
         .denorm = 1,
         .dst = dst_temp_x(1),
         .src[0] = src_uni0(0, z),
         .src[1] = src_temp(1, x),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_STORE,
         .type = ISA_TYPE_U8,
         .denorm = 1,
         .dst.write_mask = ISA_WRMASK_X___,
         .src[0] = src_uni0(0, y),
         .src[1] = src_temp(0, x),
         .src[2] = src_temp(1, x),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_NOP,
         .type = ISA_TYPE_F32,
      };
   } else {
      unsigned br_idx = n++;
      /* load.u32 t1.x, u0.x, t0.x */
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_LOAD,
         .type = ISA_TYPE_U32,
         .denorm = 1,
         .dst = dst_temp_x(1),
         .src[0] = src_uni0(0, x),
         .src[1] = src_temp(0, x),
      };
      /* byte 0 -> t2.x */
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_AND,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(2),
         .src[0] = src_temp(1, x),
         .src[1] = etna_immediate_src(2, 0xffu),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_LOAD,
         .type = ISA_TYPE_U8,
         .denorm = 1,
         .dst = dst_temp_x(2),
         .src[0] = src_uni0(0, z),
         .src[1] = src_temp(2, x),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_AND,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(2),
         .src[0] = src_temp(2, x),
         .src[1] = etna_immediate_src(2, 0xffu),
      };
      /* byte 1 -> t3.x, pack into t2.x */
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_RSHIFT,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(3),
         .src[0] = src_temp(1, x),
         .src[1] = etna_immediate_src(2, 8u),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_AND,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(3),
         .src[0] = src_temp(3, x),
         .src[1] = etna_immediate_src(2, 0xffu),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_LOAD,
         .type = ISA_TYPE_U8,
         .denorm = 1,
         .dst = dst_temp_x(3),
         .src[0] = src_uni0(0, z),
         .src[1] = src_temp(3, x),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_AND,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(3),
         .src[0] = src_temp(3, x),
         .src[1] = etna_immediate_src(2, 0xffu),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_LSHIFT,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(3),
         .src[0] = src_temp(3, x),
         .src[1] = etna_immediate_src(2, 8u),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_OR,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(2),
         .src[0] = src_temp(2, x),
         .src[1] = src_temp(3, x),
      };
      /* byte 2 -> t3.x, pack into t2.x */
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_RSHIFT,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(3),
         .src[0] = src_temp(1, x),
         .src[1] = etna_immediate_src(2, 16u),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_AND,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(3),
         .src[0] = src_temp(3, x),
         .src[1] = etna_immediate_src(2, 0xffu),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_LOAD,
         .type = ISA_TYPE_U8,
         .denorm = 1,
         .dst = dst_temp_x(3),
         .src[0] = src_uni0(0, z),
         .src[1] = src_temp(3, x),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_AND,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(3),
         .src[0] = src_temp(3, x),
         .src[1] = etna_immediate_src(2, 0xffu),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_LSHIFT,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(3),
         .src[0] = src_temp(3, x),
         .src[1] = etna_immediate_src(2, 16u),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_OR,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(2),
         .src[0] = src_temp(2, x),
         .src[1] = src_temp(3, x),
      };
      /* byte 3 -> t1.x, pack into t2.x */
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_RSHIFT,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(1),
         .src[0] = src_temp(1, x),
         .src[1] = etna_immediate_src(2, 24u),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_LOAD,
         .type = ISA_TYPE_U8,
         .denorm = 1,
         .dst = dst_temp_x(1),
         .src[0] = src_uni0(0, z),
         .src[1] = src_temp(1, x),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_LSHIFT,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(1),
         .src[0] = src_temp(1, x),
         .src[1] = etna_immediate_src(2, 24u),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_OR,
         .type = ISA_TYPE_U32,
         .dst = dst_temp_x(2),
         .src[0] = src_temp(2, x),
         .src[1] = src_temp(1, x),
      };
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_STORE,
         .type = ISA_TYPE_U32,
         .denorm = 1,
         .dst.write_mask = ISA_WRMASK_X___,
         .src[0] = src_uni0(0, y),
         .src[1] = src_temp(0, x),
         .src[2] = src_temp(2, x),
      };
      unsigned end_idx = n;
      insts[n++] = (struct etna_inst) {
         .opcode = ISA_OPC_NOP,
         .type = ISA_TYPE_F32,
      };
      insts[br_idx] = (struct etna_inst) {
         .opcode = ISA_OPC_BRANCH_BINARY,
         .cond = ISA_COND_GE,
         .type = ISA_TYPE_U32,
         .src[0] = src_temp(0, x),
         .src[1] = src_uni0(0, w),
         .imm = end_idx,
      };
   }

   assert(n <= ARRAY_SIZE(insts));
   for (unsigned i = 0; i < n; i++) {
      int err = etna_assemble(out + i * 4, &insts[i], false);
      assert(err == 0);
   }
   return n;
}

static unsigned
assemble_copy_u8_shader(uint32_t *out, bool vec4)
{
   struct etna_inst insts[8];
   unsigned n = 0;
   uint8_t x = INST_SWIZ_BROADCAST(0);
   uint8_t y = INST_SWIZ_BROADCAST(1);
   uint8_t w = INST_SWIZ_BROADCAST(3);
   enum isa_type ld_st_type = vec4 ? ISA_TYPE_U32 : ISA_TYPE_U8;

   memset(insts, 0, sizeof(insts));

   insts[n++] = (struct etna_inst) {
      .opcode = ISA_OPC_BRANCH_BINARY,
      .cond = ISA_COND_GE,
      .type = ISA_TYPE_U32,
      .src[0] = src_temp(0, x),
      .src[1] = src_uni0(0, w),
      .imm = 3,
   };
   insts[n++] = (struct etna_inst) {
      .opcode = ISA_OPC_LOAD,
      .type = ld_st_type,
      .denorm = 1,
      .dst = dst_temp_x(1),
      .src[0] = src_uni0(0, x),
      .src[1] = src_temp(0, x),
   };
   insts[n++] = (struct etna_inst) {
      .opcode = ISA_OPC_STORE,
      .type = ld_st_type,
      .denorm = 1,
      .dst.write_mask = ISA_WRMASK_X___,
      .src[0] = src_uni0(0, y),
      .src[1] = src_temp(0, x),
      .src[2] = src_temp(1, x),
   };
   insts[n++] = (struct etna_inst) {
      .opcode = ISA_OPC_NOP,
      .type = ISA_TYPE_F32,
   };

   assert(n <= ARRAY_SIZE(insts));
   for (unsigned i = 0; i < n; i++) {
      int err = etna_assemble(out + i * 4, &insts[i], false);
      assert(err == 0);
   }
   return n;
}

void
etna_ml_lower_lut(struct etna_ml_subgraph *subgraph,
                  const struct pipe_ml_operation *poperation,
                  struct etna_operation *operation)
{
   assert(poperation->type == PIPE_ML_OPERATION_TYPE_LUT);

   operation->type = ETNA_JOB_TYPE_SH;
   operation->sh_type = ETNA_ML_SH_LUT;

   operation->input_count = 1;
   operation->input_width = poperation->input_tensors[0]->dims[1];
   operation->input_height = poperation->input_tensors[0]->dims[2];
   operation->input_channels = poperation->input_tensors[0]->dims[3];
   operation->input_tensor_sizes[0] = poperation->input_tensors[0]->dims[0] *
                                      operation->input_width *
                                      operation->input_height *
                                      operation->input_channels;

   operation->output_count = 1;
   operation->output_width = poperation->output_tensors[0]->dims[1];
   operation->output_height = poperation->output_tensors[0]->dims[2];
   operation->output_channels = poperation->output_tensors[0]->dims[3];
   operation->output_tensor_sizes[0] = poperation->output_tensors[0]->dims[0] *
                                       operation->output_width *
                                       operation->output_height *
                                       operation->output_channels;

   memcpy(operation->lut, poperation->lut.table, sizeof(operation->lut));
}

void
etna_ml_lower_sh_copy(struct etna_ml_subgraph *subgraph,
                      unsigned size,
                      struct etna_operation *operation)
{
   operation->type = ETNA_JOB_TYPE_SH;
   operation->sh_type = ETNA_ML_SH_COPY;

   operation->input_count = 1;
   operation->input_tensor_sizes[0] = size;

   operation->output_count = 1;
   operation->output_tensor_sizes[0] = size;
}

void
etna_ml_compile_operation_sh(struct etna_ml_subgraph *subgraph,
                             const struct etna_operation *operation,
                             struct etna_vip_instruction *instruction)
{
   struct pipe_resource *input = etna_ml_get_resource(subgraph, operation->input_tensors[0]);
   struct pipe_resource *output = etna_ml_get_resource(subgraph, operation->output_tensors[0]);
   assert(input && output);

   instruction->type = ETNA_JOB_TYPE_SH;
   instruction->sh_type = operation->sh_type;

   pipe_resource_reference(&instruction->input, input);
   pipe_resource_reference(&instruction->output, output);
   instruction->input_offset = etna_ml_get_offset(subgraph, operation->input_tensors[0]);
   instruction->output_offset = etna_ml_get_offset(subgraph, operation->output_tensors[0]);

   unsigned elem_count = operation->input_tensor_sizes[0];
   bool vec4 = (elem_count % 4 == 0) &&
               (instruction->input_offset % 4 == 0) &&
               (instruction->output_offset % 4 == 0) &&
               elem_count <= 4u * 128u * 65535u;
   if (!vec4 && elem_count > 64u * 65535u)
      vec4 = false;

   uint32_t sh_buf[32 * 4];
   unsigned inst_count;
   if (operation->sh_type == ETNA_ML_SH_COPY) {
      inst_count = assemble_copy_u8_shader(sh_buf, vec4);
      instruction->sh.temp_regs = 2;
      instruction->pwl_lut = NULL;
   } else {
      assert(operation->sh_type == ETNA_ML_SH_LUT);
      inst_count = assemble_lut_u8_shader(sh_buf, vec4);
      instruction->sh.temp_regs = vec4 ? 4 : 3;
      instruction->pwl_lut = etna_ml_create_bo(subgraph->screen, 256);
      etna_bo_cpu_prep(instruction->pwl_lut, DRM_ETNA_PREP_WRITE);
      memcpy(etna_bo_map(instruction->pwl_lut), operation->lut, 256);
      etna_bo_cpu_fini(instruction->pwl_lut);
   }

   instruction->sh.elem_count = elem_count;
   instruction->sh.inst_count = inst_count;
   instruction->sh.vec4 = vec4;

   instruction->kernel = etna_ml_create_bo(subgraph->screen, align(inst_count * 16, 64));
   etna_bo_cpu_prep(instruction->kernel, DRM_ETNA_PREP_WRITE);
   memcpy(etna_bo_map(instruction->kernel), sh_buf, inst_count * 16);
   etna_bo_cpu_fini(instruction->kernel);

   instruction->reads[0] = (struct etna_ml_bo_range) {
      .bo = etna_buffer_resource(input)->bo,
      .offset = instruction->input_offset,
      .size = elem_count,
   };
   instruction->num_reads = 1;
   instruction->write = (struct etna_ml_bo_range) {
      .bo = etna_buffer_resource(output)->bo,
      .offset = instruction->output_offset,
      .size = elem_count,
   };
}

void
etna_ml_emit_operation_sh(struct pipe_context *pctx,
                          struct etna_ml_subgraph *subgraph,
                          struct etna_vip_instruction *operation,
                          unsigned idx)
{
   struct etna_cmd_stream *stream = etna_context(pctx)->stream;
   unsigned elem_count = operation->sh.elem_count;
   unsigned inst_count = operation->sh.inst_count;
   bool vec4 = operation->sh.vec4;
   unsigned scale_x = vec4 ? 4u : 1u;
   unsigned wg_x = vec4 ? 128u : 64u;
   unsigned n_threads = DIV_ROUND_UP(elem_count, scale_x);
   unsigned cnt_x = DIV_ROUND_UP(n_threads, wg_x);
   const uint32_t wg_regs[6] = {
      cnt_x - 1,
      0xffffffffu,
      0xffffffffu,
      wg_x - 1,
      0xffffffffu,
      0x3ffu,
   };

   etna_stall(stream, SYNC_RECIPIENT_FE, SYNC_RECIPIENT_PE);

   etna_cmd_stream_reserve(stream, 6);
   etna_emit_load_state(stream, VIVS_SH_HALTI5_UNIFORMS(0) >> 2, 4, 0);
   etna_cmd_stream_reloc(stream, &(struct etna_reloc) {
      .bo = etna_buffer_resource(operation->input)->bo,
      .flags = ETNA_RELOC_READ,
      .offset = operation->input_offset,
   });
   etna_cmd_stream_reloc(stream, &(struct etna_reloc) {
      .bo = etna_buffer_resource(operation->output)->bo,
      .flags = ETNA_RELOC_WRITE,
      .offset = operation->output_offset,
   });
   if (operation->pwl_lut) {
      etna_cmd_stream_reloc(stream, &(struct etna_reloc) {
         .bo = operation->pwl_lut,
         .flags = ETNA_RELOC_READ,
         .offset = 0,
      });
   } else {
      etna_cmd_stream_emit(stream, 0x0);
   }
   etna_cmd_stream_emit(stream, elem_count);
   etna_cmd_stream_emit(stream, 0x0);

   etna_set_state(stream, VIVS_CL_CONFIG,
                  VIVS_CL_CONFIG_DIMENSIONS(1) | VIVS_CL_CONFIG_VALUE_ORDER(3));
   etna_set_state(stream, VIVS_VS_ICACHE_INVALIDATE, 0x1f);
   etna_set_state(stream, VIVS_PS_VARYING_NUM_COMPONENTS(0), 0);
   etna_set_state(stream, VIVS_PS_TEMP_REGISTER_CONTROL,
                  VIVS_PS_TEMP_REGISTER_CONTROL_NUM_TEMPS(operation->sh.temp_regs));
   etna_set_state(stream, VIVS_PS_SAMPLER_BASE, 0);
   etna_set_state(stream, VIVS_PS_UNIFORM_BASE, 0);
   etna_set_state(stream, VIVS_PS_NEWRANGE_LOW, 0);
   etna_set_state(stream, VIVS_PS_HALTI5_RANGE_HIGH, inst_count);
   etna_set_state_reloc(stream, VIVS_PS_INST_ADDR, &(struct etna_reloc) {
      .bo = operation->kernel,
      .flags = ETNA_RELOC_READ,
      .offset = 0,
   });
   etna_set_state(stream, VIVS_SH_CONFIG, VIVS_SH_CONFIG_RTNE_ROUNDING);
   etna_set_state(stream, VIVS_SH_ICACHE_CONTROL, VIVS_SH_ICACHE_CONTROL_ENABLE);
   etna_set_state(stream, VIVS_PS_ICACHE_COUNT, inst_count - 1);
   etna_set_state(stream, VIVS_PS_INPUT_COUNT, 0x1f01);
   etna_set_state(stream, VIVS_VS_HALTI5_UNK008A0, 0);
   etna_set_state(stream, VIVS_PA_VS_OUTPUT_COUNT, 0);
   etna_set_state(stream, VIVS_GL_VARYING_TOTAL_COMPONENTS, 0);
   etna_set_state(stream, VIVS_PS_CONTROL_EXT, 0);
   etna_set_state(stream, VIVS_VS_OUTPUT_COUNT, 1);
   etna_set_state(stream, VIVS_GL_HALTI5_SH_SPECIALS, 0);
   etna_set_state(stream, VIVS_PS_ICACHE_PREFETCH, 0);
   etna_set_state(stream, VIVS_CL_UNK00924, 0);
   etna_set_state(stream, VIVS_VS_HALTI5_UNK008B8, 0x80);
   etna_set_state(stream, VIVS_CL_THREAD_ALLOCATION, 4);

   etna_set_state(stream, VIVS_CL_GLOBAL_WORK_OFFSET_X, 0);
   etna_set_state(stream, VIVS_CL_GLOBAL_WORK_OFFSET_Y, 0);
   etna_set_state(stream, VIVS_CL_GLOBAL_WORK_OFFSET_Z, 0);

   etna_set_state(stream, VIVS_CL_GLOBAL_SCALE_X, scale_x);
   etna_set_state(stream, VIVS_CL_GLOBAL_SCALE_Y, 1);
   etna_set_state(stream, VIVS_CL_GLOBAL_SCALE_Z, 1);

   etna_set_state_multi(stream, VIVS_CL_WORKGROUP_COUNT_X, ARRAY_SIZE(wg_regs), wg_regs);

   etna_set_state(stream, VIVS_CL_KICKER, 0xbadabeeb);
   etna_set_state(stream, VIVS_GL_FLUSH_CACHE,
                  VIVS_GL_FLUSH_CACHE_SHADER_L1 |
                  VIVS_GL_FLUSH_CACHE_UNK10 |
                  VIVS_GL_FLUSH_CACHE_UNK11);
   etna_stall(stream, SYNC_RECIPIENT_FE, SYNC_RECIPIENT_PE);
}
