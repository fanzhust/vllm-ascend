# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

PAGE = 128
PACKED = 656
TOPK = 2048
COPY_CAPACITY = 32768
HEADS = 8
SCALE = 576**-0.5


def make_case(union_count, dtype, heads=HEADS):
    generator = torch.Generator().manual_seed(186)
    batch, pages = 3, 18
    tokens = batch * pages * PAGE
    latent = torch.randn(tokens, 512, generator=generator).to(torch.float8_e4m3fn)
    rope = torch.randn(tokens, 64, generator=generator).bfloat16()
    scales = torch.rand(tokens, 4, generator=generator) * 0.12 + 0.01
    packed = torch.cat([latent.view(torch.int8), rope.view(torch.int8), scales.view(torch.int8)], dim=-1)
    source_pages = torch.arange(1, 1 + batch * pages, dtype=torch.int32).reshape(batch, pages).flip(1)
    source = torch.full((1 + batch * pages, PAGE, 1, PACKED), -61, dtype=torch.int8)
    source[source_pages.flatten().long(), :, 0] = packed.reshape(-1, PAGE, PACKED)

    resident = torch.zeros_like(source_pages)
    hot = torch.full_like(source_pages, -1)
    resident[:, :12] = torch.arange(15, 51, dtype=torch.int32).reshape(batch, 12).flip(1)
    hot[:, :5] = torch.arange(15, dtype=torch.int32).reshape(batch, 5).flip(1)
    hbm = torch.full((51, PAGE, 1, PACKED), -63, dtype=torch.int8)
    hbm[resident[:, :12].flatten().long()] = source[source_pages[:, :12].flatten().long()]
    hot_hit_token, hot_hit_slot = 2200, 550
    hbm[hot[0, hot_hit_slot // PAGE], hot_hit_slot % PAGE] = source[
        source_pages[0, hot_hit_token // PAGE], hot_hit_token % PAGE
    ]

    # Request 0 hits the threshold exactly, or exceeds it while each query is below it.
    # Both queries reference some of the same misses. Request 1 first-fills and
    # has an empty query. Request 2 has a short steady-state miss prefix.
    request_0_misses = list(range(1536, 1536 + union_count))
    first_end = union_count if union_count == 512 else 330
    query_sources = [
        request_0_misses[:first_end] + list(range(1536)),
        request_0_misses[first_end - 10 :] + [hot_hit_token, 127, 128],
        request_0_misses[2:7] + [29, 99],
        [1, 129, 260],
        list(range(1540, 1552)) + [255, 256],
        [],
        list(range(1570, 1579)) + [3, 144],
    ]
    row_requests = [0, 0, 0, 0, 1, 1, 2]
    rows = len(row_requests)
    unions = [request_0_misses, list(range(1540, 1552)), list(range(1570, 1579))]
    slots = [{token: slot for slot, token in enumerate(request_union)} for request_union in unions]

    topk_src = torch.full((rows, 1, TOPK), -1, dtype=torch.int32)
    topk_dst = torch.full_like(topk_src, -1)
    topk_miss_counts = torch.zeros(rows, dtype=torch.int32)
    for row, (request, ids) in enumerate(zip(row_requests, query_sources, strict=True)):
        topk_src[row, 0, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
        topk_dst[row, 0, : len(ids)] = torch.tensor(
            [slots[request].get(token, hot_hit_slot if token == hot_hit_token else -1) for token in ids],
            dtype=torch.int32,
        )
        topk_miss_counts[row] = sum(token in slots[request] for token in ids)

    copy_src = torch.full((batch, 1, COPY_CAPACITY), -1, dtype=torch.int32)
    copy_dst = torch.full_like(copy_src, -1)
    expected_cache = hbm.clone()
    for request, ids in enumerate(unions):
        copy_src[request, 0, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
        copy_dst[request, 0, : len(ids)] = torch.arange(len(ids), dtype=torch.int32)
        logical = copy_src[request, 0, : len(ids)].long()
        dest = copy_dst[request, 0, : len(ids)].long()
        expected_cache[hot[request, dest // PAGE].long(), dest % PAGE] = source[
            source_pages[request, logical // PAGE].long(), logical % PAGE
        ]

    query = torch.randn(rows, heads, 576, generator=generator).to(dtype)
    latent = (latent.float() * scales.repeat_interleave(PAGE, dim=-1)).to(dtype).float()
    keys = torch.cat((latent, rope.to(dtype).float()), dim=-1)
    expected_out = torch.zeros(rows, heads, 512)
    for row, (request, ids) in enumerate(zip(row_requests, query_sources, strict=True)):
        if ids:
            selected = torch.tensor(ids) + request * pages * PAGE
            scores = (query[row].float() @ keys[selected].T) * SCALE
            expected_out[row] = scores.softmax(-1) @ latent[selected]

    metadata = dict(
        source_block_table=source_pages,
        resident_block_table=resident,
        hot_block_table=hot,
        actual_seq_lengths_query=torch.tensor([4, 6, 7], dtype=torch.int32),
        actual_seq_lengths_key=torch.full((batch,), pages * PAGE, dtype=torch.int32),
        is_first_fill=torch.tensor([0, 1, 0], dtype=torch.int32),
        topk_src_ids=topk_src,
        topk_dst_slots=topk_dst,
        topk_miss_counts=topk_miss_counts,
        copy_src_ids=copy_src,
        copy_dst_slots=copy_dst,
        copy_counts=torch.tensor([len(ids) for ids in unions], dtype=torch.int32),
    )
    return query, source, hbm, metadata, expected_out, expected_cache


@pytest.fixture
def copy_sfa():
    pytest.importorskip("torch_npu")
    from vllm_ascend.utils import AscendDeviceType, enable_custom_op, get_ascend_device_type

    if not torch.npu.is_available() or get_ascend_device_type() != AscendDeviceType.A5:
        pytest.skip("requires Ascend A5")
    enable_custom_op()
    return torch.ops._C_ascend.npu_hisparse_fused_copy_sfa_c8


def device_case(case):
    query, source, initial_cache, metadata, _, _ = case
    blocks = initial_cache.shape[0]
    backing = torch.full((blocks * PAGE * 2 + 1, PACKED), -71, dtype=torch.int8, device="npu")
    cache = backing.as_strided(initial_cache.shape, (2 * PAGE * PACKED, PACKED, PACKED, 1), PACKED)
    cache.copy_(initial_cache)
    args = {}
    for name, tensor in metadata.items():
        if name.endswith("block_table"):
            table = torch.empty((tensor.shape[0], tensor.shape[1] + 3), dtype=torch.int32, device="npu")
            view = table[:, : tensor.shape[1]]
            args[name] = view.copy_(tensor)
        else:
            args[name] = tensor.npu()
    args.update(query=query.npu(), hbm_kv_bytes=cache, dram_kv_bytes=source.npu(), scale_value=SCALE)
    args["attention_out"] = torch.full((*query.shape[:2], 512), 99, dtype=query.dtype, device="npu")
    return backing, args


def assert_case(case, backing, args):
    _, _, _, _, expected_out, expected_cache = case
    torch.testing.assert_close(args["attention_out"].float().cpu(), expected_out, atol=0.012, rtol=0.035)
    assert torch.equal(args["hbm_kv_bytes"].cpu(), expected_cache)
    assert torch.all(backing[0].cpu() == -71)
    assert torch.all(backing[PAGE + 1 : 2 * PAGE + 1].cpu() == -71)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("union_count", [512, 513])
def test_hisparse_fused_copy_sfa_c8_mixed_routes(copy_sfa, dtype, union_count):
    case = make_case(union_count, dtype)
    backing, args = device_case(case)
    copy_sfa(**args)
    assert_case(case, backing, args)


def test_hisparse_fused_copy_sfa_c8_split_heads(copy_sfa):
    case = make_case(512, torch.bfloat16, heads=128)
    backing, args = device_case(case)
    copy_sfa(**args)
    assert_case(case, backing, args)


def test_hisparse_fused_copy_sfa_c8_graph_switches_to_full_batch_copy(copy_sfa):
    initial = make_case(512, torch.bfloat16)
    updated = make_case(513, torch.bfloat16)
    backing, args = device_case(initial)
    copy_sfa(**args)
    assert_case(initial, backing, args)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        copy_sfa(**args)

    for name, tensor in updated[3].items():
        args[name].copy_(tensor)
    args["hbm_kv_bytes"].copy_(updated[2])
    graph.replay()
    assert_case(updated, backing, args)


def test_hisparse_fused_copy_sfa_c8_mapped_host_source(copy_sfa):
    from vllm_ascend.hisparse.c8 import c8_mapped_source_view
    from vllm_ascend.hisparse.host_pool import allocate_mapped_host

    case = make_case(512, torch.bfloat16)
    backing, args = device_case(case)
    source = case[1].reshape(-1, PACKED)
    try:
        host = allocate_mapped_host(source.shape, source.dtype)
    except RuntimeError as exc:
        if "requires AIV host-memory mapping" in str(exc):
            pytest.skip(str(exc))
        raise
    mapping = host._hisparse_registration
    try:
        host.copy_(source)
        args["dram_kv_bytes"] = c8_mapped_source_view(host, mapping)
        copy_sfa(**args)
        assert_case(case, backing, args)
    finally:
        torch.npu.synchronize()
        del args["dram_kv_bytes"]
        mapping.close()
