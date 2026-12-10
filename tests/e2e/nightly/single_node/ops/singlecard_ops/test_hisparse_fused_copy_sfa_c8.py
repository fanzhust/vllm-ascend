# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from functools import partial

import pytest
import torch

PAGE = 128
QUANT_GROUP_SIZE = 128
OUTPUT_SENTINEL = 99
PACKED = 656
TOPK = 2048
COPY_CAPACITY = 32768
HEADS = 8
SCALE = 576**-0.5


def make_case(union_count, dtype, *, cache_dtype, heads=HEADS, block_size=PAGE, routes=4, fill_entire_hot=False):
    generator = torch.Generator().manual_seed(186)
    batch = 3
    resident_tokens = 1536
    request_tokens = 4096 if fill_entire_hot else 2304
    pages = request_tokens // block_size
    resident_pages = resident_tokens // block_size
    hot_tokens = request_tokens - resident_tokens if fill_entire_hot else 640
    hot_pages = (hot_tokens + block_size - 1) // block_size
    tokens = batch * request_tokens
    if cache_dtype == torch.int8:
        latent = torch.randint(-128, 128, (tokens, 512), dtype=torch.int8, generator=generator)
    else:
        latent = torch.randn(tokens, 512, generator=generator).to(cache_dtype)
    rope = torch.randn(tokens, 64, generator=generator).bfloat16()
    scales = torch.rand(tokens, 4, generator=generator) * 0.12 + 0.01
    if cache_dtype == torch.int8:
        scales /= 32
    packed = torch.cat([latent.view(torch.int8), rope.view(torch.int8), scales.view(torch.int8)], dim=-1)
    source_pages = torch.arange(1, 1 + batch * pages, dtype=torch.int32).reshape(batch, pages).flip(1)
    source = torch.full((1 + batch * pages, block_size, 1, PACKED), -61, dtype=torch.int8)
    source[source_pages.flatten().long(), :, 0] = packed.reshape(-1, block_size, PACKED)

    resident = torch.zeros_like(source_pages[:, :-1])
    resident_start = batch * hot_pages + 1
    hbm_blocks = resident_start + batch * resident_pages
    resident[:, :resident_pages] = (
        torch.arange(resident_start, hbm_blocks, dtype=torch.int32).reshape(batch, resident_pages).flip(1)
    )
    hot = torch.arange(1, resident_start, dtype=torch.int32).reshape(batch, hot_pages).flip(0, 1)
    hbm = torch.full((hbm_blocks, block_size, 1, PACKED), -63, dtype=torch.int8)
    hbm[resident[:, :resident_pages].flatten().long()] = source[source_pages[:, :resident_pages].flatten().long()]
    hot_hit_token, hot_hit_slot = 2200, 550
    hbm[hot[2, hot_hit_slot // block_size], hot_hit_slot % block_size] = source[
        source_pages[2, hot_hit_token // block_size], hot_hit_token % block_size
    ]

    # Only the last request can cross the threshold. At 513, every query is
    # below it and several queries refer to the same miss slots.
    request_misses = list(range(resident_tokens, resident_tokens + union_count))
    first_end = union_count if union_count == 512 else 330
    query_sources = [
        list(range(1540, 1552)) + [255, 256],
        [],
        list(range(1570, 1579)) + [3, 144],
        request_misses[:first_end] + list(range(resident_tokens)),
        request_misses[first_end - 10 :] + [hot_hit_token, 127, 128],
        request_misses[2:7] + [29, 99],
        [1, 129, 260],
    ]
    query_sources.extend([request_misses[-5:] + [127, 128, hot_hit_token]] * (routes - 4))
    row_requests = [0, 0, 1] + [2] * routes
    rows = len(row_requests)
    fill_sources = list(range(1540, 1552))
    if fill_entire_hot:
        # Each first-fill query has a full TopK. LIM then fills the remaining Hot slots.
        fill_start = resident_tokens + 4
        fill_stop = fill_start + TOPK - resident_tokens
        fill_sources = list(range(fill_start, fill_stop))
        query_sources[:2] = [fill_sources + list(range(resident_tokens))] * 2
        fill_sources += list(range(resident_tokens, fill_start)) + list(range(fill_stop, request_tokens))
    unions = [fill_sources, list(range(1570, 1579)), request_misses]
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
        expected_cache[hot[request, dest // block_size].long(), dest % block_size] = source[
            source_pages[request, logical // block_size].long(), logical % block_size
        ]

    query = torch.randn(rows, heads, 576, generator=generator).to(dtype)
    latent = (latent.float() * scales.repeat_interleave(QUANT_GROUP_SIZE, dim=-1)).to(dtype).float()
    keys = torch.cat((latent, rope.to(dtype).float()), dim=-1)
    expected_out = torch.zeros(rows, heads, 512)
    for row, (request, ids) in enumerate(zip(row_requests, query_sources, strict=True)):
        if ids:
            selected = torch.tensor(ids) + request * request_tokens
            scores = (query[row].float() @ keys[selected].T) * SCALE
            expected_out[row] = scores.softmax(-1) @ latent[selected]

    metadata = dict(
        source_block_table=source_pages,
        resident_block_table=resident,
        hot_block_table=hot,
        actual_seq_lengths_query=torch.tensor([2, 3, rows], dtype=torch.int32),
        actual_seq_lengths_key=torch.full((batch,), request_tokens, dtype=torch.int32),
        is_first_fill=torch.tensor([1, 0, 0], dtype=torch.int32),
        topk_src_ids=topk_src,
        topk_dst_slots=topk_dst,
        topk_miss_counts=topk_miss_counts,
        copy_src_ids=copy_src,
        copy_dst_slots=copy_dst,
        copy_counts=torch.tensor([len(ids) for ids in unions], dtype=torch.int32),
    )
    return query, source, hbm, metadata, expected_out, expected_cache


@pytest.fixture
def device_type():
    pytest.importorskip("torch_npu")
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    soc = get_ascend_device_type()
    if soc not in (AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("requires Ascend A3 or A5")
    return soc


@pytest.fixture
def case_factory(device_type):
    from vllm_ascend.utils import AscendDeviceType

    return partial(make_case, cache_dtype=torch.int8 if device_type == AscendDeviceType.A3 else torch.float8_e4m3fn)


@pytest.fixture
def copy_sfa(device_type):
    from vllm_ascend.utils import enable_custom_op

    enable_custom_op()
    return torch.ops._C_ascend.npu_hisparse_fused_copy_sfa_c8


def device_case(case):
    query, source, initial_cache, metadata, _, _ = case
    blocks, block_size = initial_cache.shape[:2]
    backing = torch.full((blocks * block_size * 2 + 1, PACKED), -71, dtype=torch.int8, device="npu")
    cache = backing.as_strided(initial_cache.shape, (2 * block_size * PACKED, PACKED, PACKED, 1), PACKED)
    cache.copy_(initial_cache)
    args = {}
    for name, tensor in metadata.items():
        if name.endswith("block_table"):
            table = torch.empty((tensor.shape[0], tensor.shape[1] + 3), dtype=torch.int32, device="npu")
            view = table[:, : tensor.shape[1]]
            args[name] = view.copy_(tensor)
        else:
            args[name] = tensor.npu()
    source_backing = torch.empty((len(source), block_size + 2, 1, PACKED), dtype=source.dtype, device="npu")
    device_source = source_backing[:, 1 : block_size + 1].copy_(source)
    args.update(query=query.npu(), hbm_kv_bytes=cache, dram_kv_bytes=device_source, scale_value=SCALE)
    args["attention_out"] = torch.full((*query.shape[:2], 512), OUTPUT_SENTINEL, dtype=query.dtype, device="npu")
    return backing, args


def assert_case(case, backing, args):
    _, _, _, _, expected_out, expected_cache = case
    torch.testing.assert_close(args["attention_out"].float().cpu(), expected_out, atol=0.012, rtol=0.035)
    assert torch.equal(args["hbm_kv_bytes"].cpu(), expected_cache)
    assert torch.all(backing[0].cpu() == -71)
    block_size = expected_cache.shape[1]
    assert torch.all(backing[block_size + 1 : 2 * block_size + 1].cpu() == -71)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("union_count", [512, 513])
def test_hisparse_fused_copy_sfa_c8_mixed_routes(copy_sfa, case_factory, dtype, union_count):
    case = case_factory(union_count, dtype)
    backing, args = device_case(case)
    copy_sfa(**args)
    assert_case(case, backing, args)


def test_hisparse_fused_copy_sfa_c8_split_heads(copy_sfa, case_factory):
    case = case_factory(512, torch.bfloat16, heads=128)
    backing, args = device_case(case)
    copy_sfa(**args)
    assert_case(case, backing, args)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hisparse_fused_copy_sfa_c8_a3_steady_64_heads(copy_sfa, device_type, dtype):
    from vllm_ascend.utils import AscendDeviceType

    if device_type != AscendDeviceType.A3:
        pytest.skip("arch22 INT8 64-head vector path")
    case = make_case(512, dtype, cache_dtype=torch.int8, heads=64)
    case[3]["is_first_fill"].zero_()
    backing, args = device_case(case)
    copy_sfa(**args)
    assert_case(case, backing, args)


def test_hisparse_fused_copy_sfa_c8_graph_switches_to_full_batch_copy(copy_sfa, case_factory):
    initial = case_factory(512, torch.bfloat16)
    updated = case_factory(513, torch.bfloat16)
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


@pytest.mark.parametrize(("block_size", "union_count", "heads"), [(64, 512, 64), (256, 513, 128)])
def test_hisparse_fused_copy_sfa_c8_mtp15_dynamic_page(copy_sfa, case_factory, block_size, union_count, heads):
    case = case_factory(union_count, torch.float16, block_size=block_size, routes=16, heads=heads)
    backing, args = device_case(case)
    copy_sfa(**args)
    assert_case(case, backing, args)


def test_hisparse_fused_copy_sfa_c8_first_fill_includes_unselected_tokens(copy_sfa, case_factory):
    case = case_factory(512, torch.bfloat16, block_size=256, fill_entire_hot=True)
    assert case[3]["copy_counts"][0] == 2560
    assert case[3]["topk_miss_counts"][0] == 512
    backing, args = device_case(case)
    copy_sfa(**args)
    assert_case(case, backing, args)


def test_hisparse_fused_copy_sfa_c8_rejects_mismatched_pages(copy_sfa, case_factory):
    case = case_factory(512, torch.bfloat16, block_size=64)
    _, args = device_case(case)
    args["dram_kv_bytes"] = args["dram_kv_bytes"][:, :32]
    with pytest.raises(RuntimeError, match="same block_size"):
        copy_sfa(**args)


def test_hisparse_fused_copy_sfa_c8_graph_ignores_stale_padding(copy_sfa, case_factory):
    case = case_factory(513, torch.bfloat16, block_size=64, routes=16, heads=128)
    backing, args = device_case(case)
    copy_sfa(**args)
    assert_case(case, backing, args)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        copy_sfa(**args)

    # Keep all plans from the full batch, including request 2's 513 misses.
    _, _, initial_cache, meta, golden_out, golden_cache = case
    for ends, valid_requests, valid_queries in (
        ([2, 3, 0], 2, 3),
        ([0, 0, 0], 0, 0),
        ([2, 2, 2], 1, 2),
        ([2, 3, 7], 3, 7),
        ([2, 3, 19], 3, 19),
    ):
        args["hbm_kv_bytes"].copy_(initial_cache)
        args["attention_out"].fill_(OUTPUT_SENTINEL)
        args["actual_seq_lengths_query"].copy_(torch.tensor(ends, dtype=torch.int32))
        graph.replay()
        output = args["attention_out"].float().cpu()
        torch.testing.assert_close(output[:valid_queries], golden_out[:valid_queries], atol=0.012, rtol=0.035)
        assert torch.all(output[valid_queries:] == OUTPUT_SENTINEL)
        expected = initial_cache.clone()
        active_pages = meta["hot_block_table"][:valid_requests].flatten().long()
        expected[active_pages] = golden_cache[active_pages]
        assert torch.equal(args["hbm_kv_bytes"].cpu(), expected)


@pytest.mark.parametrize("block_size", [PAGE, 64])
def test_hisparse_fused_copy_sfa_c8_mapped_host_source(copy_sfa, case_factory, block_size):
    from vllm_ascend.hisparse.c8 import c8_mapped_source_view
    from vllm_ascend.hisparse.host_pool import allocate_mapped_host

    case = case_factory(512, torch.bfloat16, block_size=block_size)
    backing, args = device_case(case)
    source = case[1].reshape(-1, PACKED) if block_size == PAGE else case[1]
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
