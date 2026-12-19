"""Unit tests for Phase 1 M4 Max memory reclamation, BF16 Tree fix, and width-12 copy escalation."""

from __future__ import annotations

import numpy as np
import pytest

import mlx.core as mx

from mtplx import runtime as rt_mod
from mtplx.block_draft.serve_loop import _PromptCopy
from mtplx.block_draft.tree import (
    DraftTree,
    verify_tree_greedy,
    verify_tree_stochastic,
)
from mtplx.server import openai as srv

GIB = 1024**3
MIB = 1024**2


def test_pin_metadata_enabled_headroom_aware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MTPLX_PLE_PIN_META", raising=False)
    monkeypatch.delenv("MTPLX_MEMORY_BUDGET", raising=False)
    # 64 GiB Mac with 35 GiB resident weights leaves 29 GiB headroom -> stays pinned.
    assert rt_mod.pin_metadata_enabled(64 * GIB, weight_bytes=35 * GIB) is True
    # 64 GiB Mac under a 40 GiB budget with 30 GiB weights leaves 10 GiB (< 16 GiB) -> unpins (~6 GiB saved).
    assert rt_mod.pin_metadata_enabled(64 * GIB, budget_bytes=40 * GIB, weight_bytes=30 * GIB) is False
    # Env budget <= 32 GiB auto-unpins even on a 64 GiB Mac.
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "32G")
    assert rt_mod.pin_metadata_enabled(64 * GIB) is False
    # Explicit override always wins.
    monkeypatch.setenv("MTPLX_PLE_PIN_META", "1")
    assert rt_mod.pin_metadata_enabled(64 * GIB, budget_bytes=40 * GIB, weight_bytes=30 * GIB) is True


def test_mlx_cache_limit_headroom_aware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(srv, "_total_ram_bytes", lambda: 64 * GIB)
    # Normal 64 GiB default unchanged (4 GiB).
    assert srv._default_mlx_cache_limit_bytes() == 4 * GIB
    # Tight headroom (< 14 GiB remaining inside 40 GiB budget with 30 GiB weights) -> 512 MiB.
    assert srv._default_mlx_cache_limit_bytes(memory_budget=40 * GIB, weight_bytes=30 * GIB) == 512 * MIB
    # Same check against physical RAM when budget is unset.
    assert srv._default_mlx_cache_limit_bytes(weight_bytes=52 * GIB) == 512 * MIB


def test_verify_tree_greedy_and_stochastic_accept_bfloat16() -> None:
    # Tree: 0(root=10) -> 1(20) -> 2(30), plus sibling 3(25)
    tree = DraftTree.from_parents([10, 20, 30, 25], [-1, 0, 1, 0])
    logits_f32 = np.full((4, 64), -10.0, dtype=np.float32)
    logits_f32[0, 20] = 10.0
    logits_f32[1, 30] = 10.0
    logits_f32[2, 42] = 10.0
    logits_f32[3, 55] = 10.0
    logits_bf16 = mx.array(logits_f32).astype(mx.bfloat16)

    acc_g, nodes_g, bonus_g = verify_tree_greedy(tree, logits_bf16)
    assert acc_g == [20, 30]
    assert nodes_g == [0, 1, 2]
    assert bonus_g == 42

    # Stochastic path with bf16 target logits must not raise PEP 3118 ValueError.
    acc_s, nodes_s, bonus_s = verify_tree_stochastic(
        tree,
        draft_probs=None,
        target_logits=logits_bf16,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        rng_key=7,
    )
    assert acc_s == [20, 30]
    assert nodes_s == [0, 1, 2]
    assert bonus_s == 42


def test_native_prompt_copy_width_12_and_escalation() -> None:
    from mtplx.engine import runtime as eng_rt

    native = eng_rt.native_module()
    assert native is not None
    prompt = tuple(range(100, 160))
    idx = native.BatchMtpPromptIndex(prompt)
    tokens = list(range(100, 115))
    res12 = idx.block(tokens, 12, 200000, 20)
    assert res12 is not None
    drafts, block_ids, cand_ids, q_probs = res12
    assert drafts == list(range(115, 126))
    assert tuple(block_ids.shape) == (1, 12)
    assert tuple(cand_ids.shape) == (11, 20)
    assert tuple(q_probs.shape) == (11, 20)

    # Verify _PromptCopy escalates 4 -> 8 -> 12 -> 16 on uninterrupted exact streaks,
    # and re-locks in 6 tokens (span_short=6) after a single-token edit.
    pc = _PromptCopy(native.BatchMtpPromptIndex, 200000, 20, False, True, True, True)
    b1 = pc.propose(prompt, tokens, 4, 100)
    assert b1 is not None and len(b1[0]) == 3
    tokens.extend(b1[0])
    pc.record(4, 3, 3, "native", len(tokens))

    b2 = pc.propose(prompt, tokens, 4, 100)
    assert b2 is not None and len(b2[0]) == 7
    assert pc.promotions == 1
    tokens.extend(b2[0])
    pc.record(8, 7, 7, "native", len(tokens))

    b3 = pc.propose(prompt, tokens, 4, 100)
    assert b3 is not None and len(b3[0]) == 11
    assert pc.promotions_12 == 1
    tokens.extend(b3[0])
    pc.record(12, 11, 11, "native", len(tokens))

    b4 = pc.propose(prompt, tokens, 4, 100)
    assert b4 is not None and len(b4[0]) == 15
    assert pc.promotions_16 == 1

    # Single-token edit breaks 10-token match; 6-token tail re-locks immediately at width=4!
    edited_tail = [99999] + list(range(105, 111))
    relock = idx.block(edited_tail, 4, 200000, 20)
    assert relock is not None and relock[0] == [111, 112, 113]


def test_dynamic_offset_target_buffers_allows_consumer_singleton_stride():
    """compute_dynamic_offset* resolves extent-1 strides strictly from its dynamic_copy consumer."""
    from types import SimpleNamespace
    from mtplx.engine.site import _bound_free_strides, _dynamic_offset_target_buffers

    class _FakeLaunch:
        def __init__(self, name, accs):
            self.kernel_name = name
            self._accs = accs

        def accesses(self):
            return self._accs

    l_off = _FakeLaunch("compute_dynamic_offset_int32", [(0, 10, 0, "r"), (1, 20, 0, "w")])
    l_cpy = _FakeLaunch("gg1_dynamic_copybfloat16bfloat16", [(0, 30, 0, "r"), (1, 40, 0, "w"), (7, 20, 0, "r")])
    arr_pooled = SimpleNamespace(buffer=40, shape=(1, 255, 128), strides=(32768, 128, 1))
    arr_unrelated = SimpleNamespace(buffer=99, shape=(1, 64, 128), strides=(8192, 128, 1))
    ir = SimpleNamespace(steps=[l_off, l_cpy], inputs=[arr_pooled, arr_unrelated], outputs=[])

    tgts = _dynamic_offset_target_buffers(ir, 0, l_off)
    assert 40 in tgts and 99 not in tgts
    assert _bound_free_strides(ir, tgts) == {32768}


def test_decode_gdn_checkpointer_interval_and_think_end():
    """_DecodeGdnCheckpointer triggers on </think> and periodic stride and flushes deferred GDN."""
    import mlx.core as mx
    from mtplx.block_draft.serve_loop import _DecodeGdnCheckpointer

    class _RecurrentEntry:
        def __init__(self):
            self.state = [mx.zeros((1, 4, 4), dtype=mx.float32)]
            self.meta_state = ()

        def is_trimmable(self):
            return False

    class _TrimmableEntry:
        def is_trimmable(self):
            return True

    class _FakeAdapter:
        def __init__(self):
            self.length = 100
            self.flushes = 0
            self.cache = [_RecurrentEntry(), _TrimmableEntry()]

        def flush_deferred_gdn(self):
            self.flushes += 1
            return True

    ckpt = _DecodeGdnCheckpointer(interval=64, think_end_tok_id=777, last_captured_pos=100)
    adapter = _FakeAdapter()
    sink: list = []

    # 30 tokens decoded (no </think>, below interval 64) -> no capture
    tokens = list(range(1, 32))
    adapter.length = 130
    assert not ckpt.should_capture(130, tokens, prompt_len=100)

    # </think> committed at gen index 31 (position 132) -> triggers immediately!
    tokens.append(777)
    tokens.append(55)
    adapter.length = 132
    assert ckpt.should_capture(132, tokens, prompt_len=100)
    assert ckpt.capture(adapter, sink)
    assert adapter.flushes == 1
    assert [r[0] for r in sink] == [132]
    assert ckpt.think_end_captured

    # Periodic stride: 132 + 64 = 196 -> triggers second capture!
    tokens.extend(range(1000, 1064))
    adapter.length = 196
    assert ckpt.should_capture(196, tokens, prompt_len=100)
    assert ckpt.capture(adapter, sink)
    assert [r[0] for r in sink] == [132, 196]
    assert ckpt.summary()["captured"] == 2


def test_generation_final_prompt_boundaries_preserves_decode_checkpoints():
    """_generation_final_prompt_boundaries retains decode checkpoints <= live shared prefix."""
    from types import SimpleNamespace
    from mtplx.server.openai import _generation_final_prompt_boundaries

    prompt_ids = [1, 2, 3, 4]
    gen_ids = (10, 11, 12, 13, 14, 15)
    final_state = SimpleNamespace(
        prompt_gdn_boundaries=((2, "s2", None), (4, "s4", None), (7, "s7", None), (9, "s9", None)),
        generated_token_ids=gen_ids,
    )
    # Full live stream matches all 10 tokens -> keeps prompt + decode checkpoints!
    live_final = prompt_ids + list(gen_ids)
    kept_live = _generation_final_prompt_boundaries(
        final_state, prompt_ids=prompt_ids, final_token_ids=live_final, shared_prefix_len=4
    )
    assert [r[0] for r in kept_live] == [2, 4, 7, 9]

    # Re-rendered stream diverges at token index 8 -> keeps 2, 4, 7; drops 9 safely!
    diverged = prompt_ids + [10, 11, 12, 13, 999, 15]
    kept_div = _generation_final_prompt_boundaries(
        final_state, prompt_ids=prompt_ids, final_token_ids=diverged, shared_prefix_len=4
    )
    assert [r[0] for r in kept_div] == [2, 4, 7]


def test_fused_qsa_cache_writers_bit_exact():
    """Track 2A: write_kv_pair_rows and write_rows_3d match mx.slice_update bit-exactly."""
    from mtplx.engine import runtime
    from mtplx.kernels import launch_cuts

    if not runtime.available():
        pytest.skip("native engine not available")
    eng = runtime.native_module()
    assert hasattr(eng, "write_kv_pair_rows")
    assert hasattr(eng, "write_rows_3d")

    for dt in (mx.bfloat16, mx.float16):
        kb = mx.random.randint(0, 65536, (1, 2, 64, 128), key=mx.random.key(11)).astype(mx.uint16).view(dt)
        vb = mx.random.randint(0, 65536, (1, 2, 64, 128), key=mx.random.key(12)).astype(mx.uint16).view(dt)
        pk = mx.random.randint(0, 65536, (1, 4, 2, 128), key=mx.random.key(13)).astype(mx.uint16).view(dt).transpose(0, 2, 1, 3)
        pv = mx.random.randint(0, 65536, (1, 4, 2, 128), key=mx.random.key(14)).astype(mx.uint16).view(dt).transpose(0, 2, 1, 3)
        for off in (0, 19, 60):
            pos = mx.array(off, dtype=mx.int32)
            ek = mx.slice_update(kb, pk, pos, axes=(2,))
            ev = mx.slice_update(vb, pv, pos, axes=(2,))
            ak, av = eng.write_kv_pair_rows(kb, vb, pk, pv, pos)
            assert launch_cuts.bits_equal(ek, ak)
            assert launch_cuts.bits_equal(ev, av)

        b3 = mx.random.randint(0, 65536, (1, 64, 128), key=mx.random.key(15)).astype(mx.uint16).view(dt)
        p3 = mx.random.randint(0, 65536, (1, 128, 4), key=mx.random.key(16)).astype(mx.uint16).view(dt).transpose(0, 2, 1)
        for off in (0, 23, 60):
            pos = mx.array(off, dtype=mx.int32)
            e3 = mx.slice_update(b3, p3, pos, axes=(1,))
            a3 = eng.write_rows_3d(b3, p3, pos)
            assert launch_cuts.bits_equal(e3, a3)
