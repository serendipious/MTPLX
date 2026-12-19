# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Metal ProgramIR bottleneck profiler & off-by-default launch-cut analyzer.

Reads sealed ``*.ir.json`` dumps produced by ``MTPLX_NATIVE_ENGINE_DUMP`` (or
inspects MTPLX's registered ``launch_cuts`` catalog) to pinpoint:
  - Total GPU launches per verify/propose step (the Launch Wall)
  - Copy/layout-glue kernel counts (``copy*``, ``compute_dynamic_offset*``, ``dynamic_copy*``)
  - Adjacent fusable elementwise/reduction/norm chains
  - Candidate off-by-default Class A / Class C launch cuts already in the repo
"""

from __future__ import annotations

from collections import Counter
import glob
import importlib
import json
from pathlib import Path
from typing import Any


def classify_kernel(kernel_name: str) -> str:
    low = kernel_name.lower()
    if "compute_dynamic_offset" in low:
        return "dynamic_offset_glue"
    if "dynamic_copy" in low or "_copy" in low or low.startswith(("copy", "v_copy", "g1_copy", "gg")):
        return "copy_and_layout_glue"
    if "moe" in low or "lut4" in low or "expert" in low or "route_logits" in low:
        return "moe_and_routing"
    if "gdn" in low or "conv" in low or "recurrent" in low:
        return "gdn_recurrent"
    if "qsa" in low or "sdpa" in low or "attention" in low or "rope" in low:
        return "attention_and_qsa"
    if "qmv" in low or "qmm" in low or "gemm" in low or "quantized" in low or "steel" in low:
        return "dense_matmul"
    if "rms" in low or "norm" in low or "softmax" in low or "silu" in low or "gelu" in low:
        return "norms_and_activations"
    if "accept" in low or "sample" in low or "topk" in low or "argmax" in low:
        return "sampling_and_accept"
    if "gather" in low or "scatter" in low or "slice" in low or "concat" in low:
        return "gather_slice_glue"
    return "elementwise_and_other"


def profile_ir_file(ir_path: str | Path) -> dict[str, Any]:
    """Summarize dispatch counts, glue overhead, and adjacent pairs from one ``*.ir.json``."""
    p = Path(ir_path)
    ir = json.loads(p.read_text(encoding="utf-8"))
    steps = ir.get("steps") or []
    by_category: Counter[str] = Counter()
    by_kernel: Counter[str] = Counter()
    adjacent_pairs: Counter[tuple[str, str]] = Counter()
    prev_k: str | None = None
    for st in steps:
        kname = str(st.get("kernel_name") or "unknown")
        cat = classify_kernel(kname)
        by_category[cat] += 1
        by_kernel[kname] += 1
        if prev_k is not None:
            adjacent_pairs[(prev_k, kname)] += 1
        prev_k = kname

    total = len(steps)
    glue = (
        by_category["copy_and_layout_glue"]
        + by_category["dynamic_offset_glue"]
        + by_category["gather_slice_glue"]
    )
    return {
        "file": str(p),
        "name": ir.get("name"),
        "total_launches": total,
        "glue_launches": glue,
        "glue_pct": round(100.0 * glue / max(1, total), 1),
        "n_inputs": len(ir.get("inputs") or ()),
        "n_outputs": len(ir.get("outputs") or ()),
        "by_category": dict(by_category.most_common()),
        "top_kernels": [{"kernel": k, "count": c} for k, c in by_kernel.most_common(12)],
        "top_adjacent_pairs": [
            {"pair": [a, b], "count": c} for (a, b), c in adjacent_pairs.most_common(8)
        ],
    }


def discover_launch_cuts(repo_root: str | Path = "/Users/ark/GitHub/MTPLX") -> dict[str, Any]:
    """Import all kernel modules and return registered DEFAULT_ON vs off-by-default cuts."""
    root = Path(repo_root)
    patterns = [
        str(root / "mtplx/kernels/*.py"),
        str(root / "mtplx/kernels/*/__init__.py"),
        str(root / "mtplx/kernels/*/v3_panel.py"),
    ]
    for pat in patterns:
        for file_path in sorted(glob.glob(pat)):
            rel = Path(file_path).relative_to(root).with_suffix("")
            mod = ".".join(rel.parts)
            if mod.endswith(".__init__"):
                mod = mod[:-9]
            try:
                importlib.import_module(mod)
            except Exception:
                continue

    from mtplx.kernels import launch_cuts as lc

    default_on = sorted(lc.DEFAULT_ON)
    off_class_a = []
    off_class_c = []
    for name, (cls, desc) in sorted(lc.CUTS.items()):
        if name in lc.DEFAULT_ON:
            continue
        item = {"name": name, "class": cls, "description": desc}
        if cls == "A":
            off_class_a.append(item)
        else:
            off_class_c.append(item)
    return {
        "total_registered": len(lc.CUTS),
        "default_on_count": len(default_on),
        "default_on": default_on,
        "off_by_default_class_a": off_class_a,
        "off_by_default_class_c": off_class_c,
    }


def format_bottleneck_report(
    ir_profiles: list[dict[str, Any]],
    cuts_catalog: dict[str, Any],
) -> str:
    """Render a compact text report suitable for humans and LLM mutator prompts."""
    lines: list[str] = ["## Metal IR & Launch-Cut Bottleneck Profile"]
    for prof in ir_profiles:
        lines.append(
            f"\n### Program `{prof.get('name')}` ({prof.get('total_launches')} launches; "
            f"{prof.get('glue_launches')} glue = {prof.get('glue_pct')}%)"
        )
        lines.append("Category breakdown: " + ", ".join(f"{k}={v}" for k, v in prof["by_category"].items()))
        lines.append("Top repeated kernels:")
        for item in prof["top_kernels"][:8]:
            lines.append(f"  - {item['count']:4d}x {item['kernel']}")
        lines.append("Top adjacent fusable pairs:")
        for item in prof["top_adjacent_pairs"][:5]:
            lines.append(f"  - {item['count']:4d}x {item['pair'][0]} -> {item['pair'][1]}")

    lines.append(
        f"\n### Unenabled Class-A (Bit-Exact) Launch Cuts Available ({len(cuts_catalog['off_by_default_class_a'])})"
    )
    for c in cuts_catalog["off_by_default_class_a"]:
        lines.append(f"  - `+{c['name']}`: {c['description']}")
    return "\n".join(lines)
