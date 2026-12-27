"""Profile the full K-34 path and its directly separable sections."""
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

import torch

from profile_tree_cost import Operations


def profile(call, model, device):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    initial = torch.cuda.memory_allocated(device)
    call()
    torch.cuda.synchronize(device)
    memory = dict(resident_allocated=initial, peak_allocated=torch.cuda.max_memory_allocated(device),
                  peak_reserved=torch.cuda.max_memory_reserved(device))
    memory["extra_allocated"] = memory["peak_allocated"] - initial
    events, sections = {}, {}
    operations = Operations()

    def instrument(obj, name, label):
        original = getattr(obj, name)

        @wraps(original)
        def measured(*args, **kwargs):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            before = operations.covered.total()
            start.record()
            try:
                return original(*args, **kwargs)
            finally:
                end.record()
                events.setdefault(label, []).append((start, end))
                sections[label] = sections.get(label, 0) + operations.covered.total() - before
        return patch.object(obj, name, measured)

    with ExitStack() as stack:
        for obj, key, label in ((model, "forward", "model_forward"),
                                (model.bar.vlm, "get_image_features", "vision"),
                                (model, "_layer", "backbone_with_joint_attention"),
                                (model, "_head", "action_readout")):
            stack.enter_context(instrument(obj, key, label))
        if getattr(model, "router", None) is not None:
            stack.enter_context(instrument(model.router, "forward", "action_router"))
        for layer in model.bar.action_expert.layers:
            for obj in (layer.input_layernorm, layer.post_attention_layernorm, layer.mlp,
                        layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj,
                        layer.self_attn.o_proj):
                stack.enter_context(instrument(obj, "forward", "action_expert_inside_backbone"))
        with operations:
            call()
        # Use the same scope boundaries without dispatch tracing for the CUDA event spans.
        events.clear()
        call()
    torch.cuda.synchronize(device)
    counter = getattr(model, "counters", {})
    return dict(
        estimated_flops=operations.covered.total(), flop_by_operation=dict(operations.covered),
        unsupported_operator_calls=dict(operations.uncovered), sections_flops=sections,
        sections_cuda_span_ms={key: sum(a.elapsed_time(b) for a, b in pairs) for key, pairs in events.items()},
        parameters=sum(p.numel() for p in model.parameters()),
        parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
        query_layers=sum(counter["active"]), execution=counter, vram_bytes=memory,
        section_note="Action expert is nested inside the backbone; shared attention is attributed to the backbone.",
        memory_note="Resident and peak memory reflect all models loaded in the measurement process.",
    )
