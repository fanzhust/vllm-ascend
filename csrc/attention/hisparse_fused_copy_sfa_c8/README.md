# A3 / A5 HiSparse C8 CopySFA

`torch.ops._C_ascend.npu_hisparse_fused_copy_sfa_c8` 在一次 MIX kernel 调用内执行 HiSparse KV 搬运和稀疏注意力。LIM 提供 TopK 和搬运计划。算子原地更新 Hot KV 和调用方预分配的 `attention_out`，返回 `None`。

## Torch 接口

```python
torch.ops._C_ascend.npu_hisparse_fused_copy_sfa_c8(
    query,
    hbm_kv_bytes,
    dram_kv_bytes,
    source_block_table,
    resident_block_table,
    hot_block_table,
    actual_seq_lengths_query,
    actual_seq_lengths_key,
    is_first_fill,
    topk_src_ids,
    topk_dst_slots,
    topk_miss_counts,
    copy_src_ids,
    copy_dst_slots,
    copy_counts,
    scale_value,
    attention_out,
)
```

| 参数 | 类型和形状 | 含义 |
| --- | --- | --- |
| `query`, `attention_out` | BF16 / FP16，分别为 `[T,H,576]` 和 `[T,H,512]` | Query 按 512 维 NoPE、64 维 RoPE 拼接。输出与 Query 使用相同 dtype。H 支持 8、16、32、64、128。 |
| `hbm_kv_bytes`, `dram_kv_bytes` | INT8 字节视图 `[blocks,block_size,1,656]` | 每行由 512 字节 latent（A3 为有符号 INT8，A5 为 E4M3FN）、128 字节 BF16 RoPE、16 字节 FP32 scales 组成。FP16 Query 会将 RoPE 转为 FP16。HBM 的 Resident 和 Hot 表使用同一个物理页编号空间。 |
| `source_block_table`, `resident_block_table` | INT32 `[B,blocks]` | 逻辑序列块分别映射到 DRAM Source 和 HBM Resident。0 为 null page，负数也视为无效。 |
| `hot_block_table` | INT32 `[B,blocks]` | Hot 逻辑槽位所在块映射到 HBM 页。负数视为无效，物理页号 0 可用。 |
| `actual_seq_lengths_query`, `actual_seq_lengths_key` | INT32 `[B]` | 有效请求的 TND 累计 Query 结束位置严格递增，每请求 1～16 路 Query。图模式允许尾部填充。Key 长度为包含 MTP 新增 token 的原始长度。 |
| `is_first_fill` | INT32 `[B]` | 1 代表请求首填，0 代表稳态。 |
| `topk_src_ids`, `topk_dst_slots`, `topk_miss_counts` | INT32 `[T,1,2048]`、`[T,1,2048]`、`[T]` | Source ID 为逻辑序列 token，有效项连续且末尾用 -1 填充。Resident 项允许目标为 -1。其余项提供 Hot 逻辑 slot。Miss 位于每路 TopK 的有效前缀。 |
| `copy_src_ids`, `copy_dst_slots`, `copy_counts` | INT32 `[B,1,32768]`、`[B,1,32768]`、`[B]` | 请求级去重后的搬运计划，长度为 `copy_counts[b]`。Source 为逻辑序列 token，目标为 Hot 逻辑 slot。 |
| `scale_value` | 浮点标量 | Attention score 缩放系数。 |

三张表按本次 batch 的请求顺序排列，表宽可以独立，列必须连续。页长取两个 KV 视图的 `shape[1]`，两者须一致，支持 1～4096 的 2 的幂。
每页内部的 token 行必须连续，页步长可以包含 padding。FP8 cache 用 `.view(torch.int8)` 传入。已注册的 HiSparse Host KV 可通过 `vllm_ascend.hisparse.c8.c8_mapped_source_view(host_cache, mapping)` 建立设备地址视图。三维或四维 Host 缓存从形状推导页长，二维扁平视图沿用 128-token 页。
调用方在 kernel 和图使用结束前保留映射。

## ACLGraph 有效请求

图捕获时 `B` 和 `T` 是张量容量。有效请求从第 0 行开始，最后一个有效累计结束位置给出实际 Query 数。
在第一条填充请求处，将 `actual_seq_lengths_query` 写成 0 或重复上一条的累计结束位置。
整批为空时将首项置 0。有效请求之后的其他元数据及 LIM 输出可以保留旧值。
CopySFA 每次回放在设备上读取有效范围，填充 Query 的 `attention_out` 保留调用前的内容。

如果 LIM 用独立的设备端 `num_valid_rows` 表示有效请求数，调用方可在图内用
`query_ends.masked_fill(request_rows >= num_valid_rows, 0)` 生成传给 CopySFA 的累计长度，其中
`request_rows` 是预分配的 `[0, B)` 设备张量。

## 搬运和注意力计算

- 任一请求 `copy_counts[b] > 512` 时，整批按请求级 `copy_*` 先搬完，MIX 同步后从 HBM 计算 SFA。
- 其余 batch 先处理 `is_first_fill[b] == 1` 的请求，按 `copy_*` 搬运并同步。稳态请求在 SFA 流水中按逐 Query 的 miss 前缀搬运。512 本身允许走这条路径。
- 每个有效 TopK token 优先查 Resident，未命中时通过对应 Hot slot 寻址。稳态 miss 由 Source 直接参与当前 Query 的 SFA，并原地写入 Hot。空 TopK 行输出全零。
- LIM 在每路 Query 按因果可见范围选择 TopK。每个将由本批搬入的 Hot token，在引用它的各路 Query 中都标为 miss。这些引用使用同一个 Hot slot。请求级计划中每个目标 slot 只出现一次。稳态 Hot slot 的范围为 `[0,32768)`。

## 构建和测试

A3 和 A5 的默认自定义算子包均包含此算子。单独编译 ACLNN 时，可在 `csrc` 下按目标设备运行：

```bash
# A3
bash build.sh --pkg --soc=ascend910_93 --ops=hisparse_fused_copy_sfa_c8
# A5
bash build.sh --pkg --soc=ascend950 --ops=hisparse_fused_copy_sfa_c8
```

安装自定义算子包和 Torch 扩展后，在 A3 或 A5 上运行 `pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_hisparse_fused_copy_sfa_c8.py`。测试用独立 CPU 参考检查 SFA，逐字节校验 HBM Cache，同时覆盖 512/513 阈值、混合首填与稳态、短 TopK、空行、不同页长、非连续页、16 路 MTP、完整首填列表以及有效行变化的 ACLGraph 回放。
