# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""C8 payload packing, shared-slab views and physical index conversion."""

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm_ascend.hisparse.host_pool import MappedHostTensor

_LATENT = 512
_ROPE_BYTES = 128
_SCALE_BYTES = 16
C8_ROW_BYTES = _LATENT + _ROPE_BYTES + _SCALE_BYTES
_INT32_MAX = 2**31 - 1
_COPY_SFA_PAGE_ROWS = 128


def pack_c8_components(nope: torch.Tensor, rope: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack existing SFA quantizer outputs using byte copies only."""
    if nope.dtype not in (torch.int8, torch.float8_e4m3fn):
        raise ValueError("HiSparse C8 requires INT8 or FP8 E4M3 NoPE")
    components = (nope, rope, scales)
    if any(t.device != nope.device or not t.is_contiguous() for t in components):
        raise ValueError("HiSparse C8 components must be contiguous on one device")
    rows = nope.numel() // _LATENT
    if rows == 0 or nope.numel() != rows * _LATENT:
        raise ValueError("HiSparse C8 requires complete 512-element NoPE rows")
    if rope.numel() * rope.element_size() != rows * _ROPE_BYTES:
        raise ValueError("HiSparse C8 requires 64 BF16 RoPE elements per row")
    if scales.numel() * scales.element_size() != rows * _SCALE_BYTES:
        raise ValueError("HiSparse C8 requires four FP32 scale values per row")
    return torch.cat(
        [
            t.view(torch.uint8).reshape(rows, width)
            for t, width in zip(components, (_LATENT, _ROPE_BYTES, _SCALE_BYTES))
        ],
        dim=-1,
    )


def c8_mapped_source_view(cache: torch.Tensor, mapping: "MappedHostTensor") -> torch.Tensor:
    """Expose a mapped Host cache as the device-readable source for CopySFA."""
    page_layout = (_COPY_SFA_PAGE_ROWS, 1, C8_ROW_BYTES)
    if cache.ndim == 2:
        if cache.shape[1] != C8_ROW_BYTES or cache.shape[0] % _COPY_SFA_PAGE_ROWS:
            raise ValueError("HiSparse C8 Host rows must form complete 128-token pages")
    elif cache.ndim == 3:
        if cache.shape[1:] != (_COPY_SFA_PAGE_ROWS, C8_ROW_BYTES):
            raise ValueError("HiSparse C8 Host pages must use 128 tokens and 656 bytes per row")
    elif cache.ndim != 4 or cache.shape[1:] != page_layout:
        raise ValueError("HiSparse C8 Host KV must use 128-token packed pages")
    if cache.dtype not in (torch.int8, torch.uint8, torch.float8_e4m3fn):
        raise ValueError("HiSparse C8 Host cache must use byte storage")
    address = mapping.address_of(cache)
    byte_pages = cache.view(torch.int8).view(-1, *page_layout)
    return torch.ops._C_ascend.hisparse_c8_host_view(byte_pages, address, mapping.device)


def c8_storage_view(cache: torch.Tensor) -> tuple[torch.Tensor, int, int, int]:
    """Alias all addressable pages, retaining HMA gaps and the layer offset.

    The allocator must align the physical block stride to a whole packed row.
    The returned TND view shares storage; no payload is gathered or dequantized.
    """
    if cache.ndim != 3 or cache.dtype not in (torch.int8, torch.float8_e4m3fn) or cache.shape[-1] != C8_ROW_BYTES:
        raise ValueError("HiSparse C8 cache must be INT8 or FP8 [pages, block_size, 656]")
    pages, block, width = cache.shape
    stride = cache.stride(0)
    if min(pages, block) <= 0 or cache.stride(1) != width or cache.stride(2) != 1:
        raise ValueError("HiSparse C8 requires nonempty pages with dense token rows")
    if stride < block * width or stride % width:
        raise ValueError("HiSparse C8 physical block stride must cover whole packed rows")
    logical_capacity = pages * block
    span = (pages - 1) * stride + block * width
    addressable_rows = span // width
    if max(logical_capacity, addressable_rows) > _INT32_MAX:
        raise ValueError("HiSparse C8 physical row IDs must fit int32")
    offset = cache.storage_offset()
    if (offset + span) * cache.element_size() > cache.untyped_storage().nbytes():
        raise ValueError("HiSparse C8 view exceeds its backing allocation")
    view = torch.as_strided(cache, (addressable_rows, 1, width), (width, width, 1), storage_offset=offset)
    return view, block, stride // width, logical_capacity


def map_c8_physical_indices(indices: torch.Tensor, block: int, stride_rows: int, capacity: int) -> torch.Tensor:
    """Map virtual page rows to native contiguous-row addresses on device."""
    if indices.ndim != 2 or indices.dtype != torch.int32 or block <= 0 or stride_rows < block:
        raise ValueError("HiSparse C8 requires int32 [queries, top_k] indices and valid page geometry")
    if capacity <= 0 or capacity % block or (capacity // block - 1) * stride_rows + block > _INT32_MAX:
        raise ValueError("HiSparse C8 physical row capacity is invalid")
    valid = (indices >= 0) & (indices < capacity)
    if stride_rows == block:
        return torch.where(valid, indices, -1)
    safe = indices.clamp_min(0).to(torch.int64)
    mapped = safe.div(block, rounding_mode="floor") * stride_rows + safe.remainder(block)
    return torch.where(valid, mapped, -1).to(torch.int32)


def compact_c8_indices(indices: torch.Tensor) -> torch.Tensor:
    """Keep valid IDs in their original order, including every duplicate."""
    if indices.ndim != 2 or indices.dtype != torch.int32:
        raise ValueError("C8 compaction requires int32 [queries, top_k] indices")
    width = indices.shape[1]
    if width > 2**23:
        raise ValueError("C8 compaction keys must remain exact FP32 integers")
    positions = torch.arange(width, dtype=torch.float32, device=indices.device)
    keys = positions + (indices < 0).to(torch.float32) * width
    order = torch.argsort(keys, dim=-1)
    return torch.gather(indices, -1, order)
