/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef HISPARSE_FUSED_COPY_SFA_C8_TORCH_ADPT_H
#define HISPARSE_FUSED_COPY_SFA_C8_TORCH_ADPT_H

#include <cmath>
#include "op_kernel/hisparse_fused_copy_sfa_c8_contract.h"

namespace vllm_ascend {

inline void npu_hisparse_fused_copy_sfa_c8(
    const at::Tensor& query, at::Tensor hbm_kv_bytes, const at::Tensor& dram_kv_bytes,
    const at::Tensor& source_block_table, const at::Tensor& resident_block_table,
    const at::Tensor& hot_block_table, const at::Tensor& actual_seq_lengths_query,
    const at::Tensor& actual_seq_lengths_key, const at::Tensor& is_first_fill,
    const at::Tensor& topk_src_ids, const at::Tensor& topk_dst_slots, const at::Tensor& topk_miss_counts,
    const at::Tensor& copy_src_ids, const at::Tensor& copy_dst_slots, const at::Tensor& copy_counts,
    double scale_value, at::Tensor attention_out)
{
  using namespace hisparse_fused_copy_sfa_c8;
  TORCH_CHECK(query.dim() == 3 && query.size(0) > 0 && query.size(2) == QUERY_DIM &&
                  query.size(1) <= MAX_QUERY_HEAD_COUNT && IsSupportedHeadCount(query.size(1)),
              "query must be [T, H, 576], H in {8, 16, 32, 64, 128}.");
  TORCH_CHECK(query.scalar_type() == at::kBFloat16 || query.scalar_type() == at::kHalf,
              "query must be bfloat16 or float16.");
  TORCH_CHECK(query.is_privateuseone() && query.is_contiguous(),
              "query must be contiguous on an NPU.");
  const auto device = query.device();
  const int64_t batch = actual_seq_lengths_query.numel();
  const int64_t rows = query.size(0);
  TORCH_CHECK(actual_seq_lengths_query.dim() == 1 && batch > 0 && batch <= INT32_MAX / MAX_QUERY_COUNT &&
                  rows <= batch * MAX_QUERY_COUNT,
              "actual_seq_lengths_query must be [B] with 0 < T <= 16B.");

  for (const auto* cache : {static_cast<const at::Tensor*>(&hbm_kv_bytes), &dram_kv_bytes}) {
    TORCH_CHECK(cache->device() == device && cache->scalar_type() == at::kChar &&
                    cache->dim() == 4 && cache->size(0) > 0 && cache->size(0) <= UINT32_MAX &&
                    IsSupportedKvBlockSize(cache->size(1)) && cache->size(2) == KV_HEAD_COUNT &&
                    cache->size(3) == PACKED_KV_ROW_BYTES && cache->stride(3) == 1 &&
                    cache->stride(1) == PACKED_KV_ROW_BYTES && cache->stride(0) >= DensePageBytes(cache->size(1)),
                "KV caches must be int8 [blocks, block_size, 1, 656] with dense rows on the query NPU. "
                "For mapped Host KV, pass its device-address view.");
  }
  TORCH_CHECK(hbm_kv_bytes.size(1) == dram_kv_bytes.size(1),
              "HBM and DRAM KV must have the same block_size.");
  for (const auto* table : {&source_block_table, &resident_block_table, &hot_block_table}) {
    TORCH_CHECK(table->device() == device && table->scalar_type() == at::kInt &&
                    table->dim() == 2 && table->size(0) == batch &&
                    table->size(1) > 0 && table->size(1) <= INT32_MAX &&
                    table->stride(1) == 1 && table->stride(0) >= table->size(1),
                "Block tables must be int32 [B, blocks] with dense columns on the query NPU.");
  }

  for (const auto* metadata : {&actual_seq_lengths_query, &actual_seq_lengths_key, &is_first_fill,
           &topk_src_ids, &topk_dst_slots, &topk_miss_counts, &copy_src_ids, &copy_dst_slots, &copy_counts}) {
    TORCH_CHECK(metadata->device() == device && metadata->is_contiguous() &&
                    metadata->scalar_type() == at::kInt,
                "Lengths, flags and copy plans must be contiguous int32 tensors on the query NPU.");
  }
  for (const auto* values : {&actual_seq_lengths_key, &is_first_fill, &copy_counts}) {
    TORCH_CHECK(values->dim() == 1 && values->size(0) == batch, "Key lengths, first-fill and copy counts must be [B].");
  }
  TORCH_CHECK(topk_miss_counts.dim() == 1 && topk_miss_counts.size(0) == rows,
              "topk_miss_counts must be [T].");
  for (const auto* ids : {&topk_src_ids, &topk_dst_slots}) {
    TORCH_CHECK(ids->dim() == 3 && ids->size(0) == rows && ids->size(1) == 1 && ids->size(2) == TOPK_CAPACITY,
                "topk_src_ids and topk_dst_slots must be [T, 1, 2048].");
  }
  for (const auto* ids : {&copy_src_ids, &copy_dst_slots}) {
    TORCH_CHECK(ids->dim() == 3 && ids->size(0) == batch && ids->size(1) == 1 && ids->size(2) == COPY_CAPACITY,
                "copy_src_ids and copy_dst_slots must be [B, 1, 32768].");
  }
  TORCH_CHECK(attention_out.dim() == 3 && attention_out.size(0) == rows && attention_out.size(1) == query.size(1) &&
                  attention_out.size(2) == ATTENTION_OUTPUT_DIM && attention_out.scalar_type() == query.scalar_type() &&
                  attention_out.device() == device && attention_out.is_contiguous(),
              "attention_out must be contiguous [T, H, 512] with the query dtype and device.");
  TORCH_CHECK(std::isfinite(static_cast<float>(scale_value)), "scale_value must be finite in float32.");

  const auto hbm_stride = hbm_kv_bytes.stride(0);
  const auto dram_stride = dram_kv_bytes.stride(0);
  const auto source_stride = source_block_table.stride(0);
  const auto resident_stride = resident_block_table.stride(0);
  const auto hot_stride = hot_block_table.stride(0);
  // ACLNN exposes hbm_kv_bytes as a single mutable Ref argument.
  EXEC_NPU_CMD(aclnnHisparseFusedCopySfaC8,
      query, hbm_kv_bytes, dram_kv_bytes, source_block_table, resident_block_table, hot_block_table,
      actual_seq_lengths_query, actual_seq_lengths_key, is_first_fill, topk_src_ids, topk_dst_slots,
      topk_miss_counts, copy_src_ids, copy_dst_slots, copy_counts, scale_value, hbm_stride, dram_stride,
      source_stride, resident_stride, hot_stride, attention_out);
}

}  // namespace vllm_ascend
#endif
