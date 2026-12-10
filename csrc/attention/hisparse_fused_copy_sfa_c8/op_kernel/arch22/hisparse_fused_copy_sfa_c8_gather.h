/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HISPARSE_FUSED_COPY_SFA_C8_ARCH22_GATHER_H
#define HISPARSE_FUSED_COPY_SFA_C8_ARCH22_GATHER_H

#include "../hisparse_fused_copy_sfa_c8_copy.h"

namespace hisparse_fused_copy_sfa_c8 {
class Arch22Gather {
public:
    __aicore__ inline void Init(const HisparseFusedCopySfaC8TilingData &td, GM_ADDR hbm, GM_ADDR dram,
        GM_ADDR source, GM_ADDR resident, GM_ADDR hot, GM_ADDR ends, GM_ADDR fill, GM_ADDR slots,
        GM_ADDR misses, bool copyAll)
    {
        td_ = &td;
        copyAll_ = copyAll;
        hbm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(hbm));
        dram_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(dram));
        source_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(source));
        resident_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(resident));
        hot_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(hot));
        ends_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ends));
        fill_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(fill));
        slots_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(slots));
        missCounts_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(misses));
    }

    __aicore__ inline void BeginTile(uint32_t batch, int32_t query, LocalTensor<int32_t> scratch)
    {
        if (query == query_) return;
        batch_ = batch;
        query_ = query;
        misses_ = UsesCopyList(copyAll_, fill_.GetValue(batch)) ? 0 : missCounts_.GetValue(query);
        if (misses_ == 0) return;
        owners_ = scratch.ReinterpretCast<uint32_t>();
        const int32_t first = batch == 0 ? 0 : ends_.GetValue(batch - 1);
        hasEarlier_ = query > first;
        if (!hasEarlier_) return;
        // Each AIV can independently determine the first writer from immutable LIM metadata.
        for (uint32_t w = 0; w < OWNER_BITMAP_WORD_COUNT; ++w) owners_.SetValue(w, 0U);
        for (int32_t t = first; t < query; ++t) {
            const int32_t count = missCounts_.GetValue(t);
            for (int32_t i = 0; i < count; ++i) {
                const int32_t slot = slots_.GetValue(static_cast<uint64_t>(t) * TOPK_CAPACITY + i);
                ASSERT(slot >= 0 && slot < static_cast<int32_t>(OWNER_SLOT_CAPACITY));
                const uint32_t word = slot / BITMAP_WORD_BITS;
                owners_.SetValue(word, owners_.GetValue(word) | (1U << (slot % BITMAP_WORD_BITS)));
            }
        }
    }

    template<uint32_t maxRows>
    __aicore__ inline uint32_t LoadRows(LocalTensor<int8_t> raw, GlobalTensor<int32_t> &sources,
        uint64_t rowBase, uint32_t first, uint32_t rows)
    {
        ASSERT(rows <= maxRows);
        int64_t destinations[maxRows];
        const DataCopyExtParams copy{1, PACKED_KV_ROW_BYTES, 0, 0, 0};
        const DataCopyPadExtParams<int8_t> pad{true, 0, KV_ROW_PADDING_BYTES, 0};
        uint32_t loaded = 0;
        bool writeback = false;
        for (; loaded < rows; ++loaded) {
            const uint32_t index = first + loaded;
            const int32_t token = sources.GetValue(rowBase + index);
            if (token < 0) break;
            auto dst = raw[loaded * ALIGNED_KV_ROW_BYTES];
            destinations[loaded] = -1;
            if (index < misses_) {
                const int64_t offset = RowOffsetInRequest(source_, td_->sourceWidth, td_->dramPhysicalBlocks,
                    batch_ * td_->sourceTableStride, td_->dramPageStride, token, *td_);
                ASSERT(offset >= 0);
                DataCopyPad(dst, dram_[offset], copy, pad);
                const int32_t slot = slots_.GetValue(rowBase + index);
                ASSERT(slot >= 0 && slot < static_cast<int32_t>(OWNER_SLOT_CAPACITY));
                if (!hasEarlier_ || !(owners_.GetValue(slot / BITMAP_WORD_BITS) & (1U << (slot % BITMAP_WORD_BITS)))) {
                    destinations[loaded] = HotOffset(slot);
                    writeback = true;
                }
            } else {
                int64_t offset = RowOffsetInRequest(resident_, td_->residentWidth, td_->hbmPhysicalBlocks,
                    batch_ * td_->residentTableStride, td_->hbmPageStride, token, *td_);
                if (offset < 0) offset = HotOffset(slots_.GetValue(rowBase + index));
                DataCopyPad(dst, hbm_[offset], copy, pad);
            }
        }
        if (writeback) {
            // Arch22 QSFA manages fixed event IDs. Keep the raw writeback off its output-buffer flags (4/5).
            constexpr event_t read = static_cast<event_t>(6);
            SetFlag<HardEvent::MTE2_MTE3>(read);
            WaitFlag<HardEvent::MTE2_MTE3>(read);
            for (uint32_t i = 0; i < loaded; ++i) {
                if (destinations[i] >= 0) DataCopyPad(hbm_[destinations[i]], raw[i * ALIGNED_KV_ROW_BYTES], copy);
            }
            // Dequantization may overwrite the raw BF16 RoPE for an FP16 query.
            constexpr event_t done = static_cast<event_t>(6);
            SetFlag<HardEvent::MTE3_V>(done);
            WaitFlag<HardEvent::MTE3_V>(done);
        }
        return loaded;
    }

    __aicore__ inline void ConvertRopeToHalf(LocalTensor<int8_t> raw, LocalTensor<float> tmp, uint32_t rows)
    {
        constexpr uint8_t rawStride = ALIGNED_KV_ROW_BYTES / DATA_BLOCK_BYTES;
        constexpr uint8_t tmpStride = ROPE_DIM * sizeof(float) / DATA_BLOCK_BYTES;
        auto rope = raw[ATTENTION_OUTPUT_DIM];
        const auto repeats = static_cast<uint8_t>(rows);
        Cast(tmp, rope.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE,
            ROPE_DIM, repeats, {1, 1, tmpStride, rawStride});
        PipeBarrier<PIPE_V>();
        Cast(rope.ReinterpretCast<half>(), tmp, RoundMode::CAST_ROUND,
            ROPE_DIM, repeats, {1, 1, rawStride, tmpStride});
        PipeBarrier<PIPE_V>();
    }

private:
    __aicore__ inline int64_t HotOffset(int32_t slot)
    {
        const int64_t offset = RowOffsetInRequest(hot_, td_->hotWidth, td_->hbmPhysicalBlocks,
            batch_ * td_->hotTableStride, td_->hbmPageStride, slot, *td_, true);
        ASSERT(offset >= 0);
        return offset;
    }

    const HisparseFusedCopySfaC8TilingData *td_ = nullptr;
    GlobalTensor<int8_t> hbm_, dram_;
    GlobalTensor<int32_t> source_, resident_, hot_, ends_, fill_, slots_, missCounts_;
    LocalTensor<uint32_t> owners_;
    uint32_t batch_ = 0, misses_ = 0;
    int32_t query_ = -1;
    bool copyAll_ = false, hasEarlier_ = false;
};
} // namespace hisparse_fused_copy_sfa_c8
#endif
