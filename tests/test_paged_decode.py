"""Compare the L4 decode path with dense reference attention on fragmented KV pages."""

import pytest


def test_paged_decode():
    torch = pytest.importorskip("torch")
    from prefill_lab.triton_kernels import HAS_TRITON, paged_decode, paged_kv_write

    if not HAS_TRITON or not torch.cuda.is_available():
        pytest.skip("requires CUDA and Triton")
    torch.manual_seed(42)
    for dim in (64, 128):
        lengths = [1, 15, 16, 17, 31, 32, 33, 145, 257, 2558]
        batch = len(lengths)
        options = {"device": "cuda", "dtype": torch.bfloat16}
        q = torch.randn(batch, 16, dim, **options)
        pool = torch.full((2, 256, 2, 16, dim), float("nan"), **options)
        table = torch.zeros(batch, 160, device="cuda", dtype=torch.int32)
        pages = torch.randperm(256).tolist()
        expected = []
        new_kv = torch.randn(2, batch, 2, dim, **options)
        for i, length in enumerate(lengths):
            ids = [pages.pop() for _ in range((length + 15) // 16)]
            table[i, : len(ids)] = torch.tensor(ids, device="cuda")
            kv = torch.randn(2, length, 2, dim, **options)
            kv[:, -1] = new_kv[:, i]
            for j, page in enumerate(ids):
                prior = kv[:, j * 16 : min(length - 1, (j + 1) * 16)]
                pool[:, page, :, : prior.shape[1]] = prior.transpose(1, 2)
            k, v = kv.transpose(1, 2).repeat_interleave(8, dim=1).float()
            ref = torch.nn.functional.scaled_dot_product_attention(q[i, :, None].float(), k, v)
            expected.append(ref[:, 0])
        pos = torch.tensor(lengths, device="cuda") - 1
        blocks = table.gather(1, (pos // 16)[:, None]).squeeze(1)
        paged_kv_write(*new_kv, *pool, blocks, pos % 16)
        actual = paged_decode(q, pool, table, pos)
        torch.testing.assert_close(actual.float(), torch.stack(expected), rtol=0.005, atol=0.001)
