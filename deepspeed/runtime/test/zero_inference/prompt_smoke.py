"""Prompt smoke helpers for zero-inference benchmark and pytest.

Usage:
    Import these helpers from CLI drivers or lightweight pytest modules
    without pulling in the whole benchmark driver.

Example:
    from deepspeed.runtime.test.zero_inference.prompt_smoke import (
        ForceBatchEosAfterStep,
        build_smoke_prompts,
        validate_smoke_prompt_lengths,
    )
"""

from __future__ import annotations

import torch
from transformers.generation.logits_process import LogitsProcessor


class ForceBatchEosAfterStep(LogitsProcessor):
    """Smoke-only helper to force early EOS on selected batch rows.

    This intentionally rides the existing HF generate loop so finished rows keep
    following HF's unfinished_sequences -> pad continuation semantics.
    """

    def __init__(self, eos_token_id, force_after_steps):
        self.eos_token_id = int(eos_token_id)
        self.force_after_steps = [None if step is None else int(step) for step in force_after_steps]
        self.decode_step = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        force_rows = [
            row_idx
            for row_idx, force_after in enumerate(self.force_after_steps)
            if force_after is not None and self.decode_step >= force_after
        ]
        if force_rows:
            force_rows_tensor = torch.tensor(force_rows, device=scores.device, dtype=torch.long)
            forced_scores = torch.full_like(
                scores.index_select(0, force_rows_tensor),
                fill_value=torch.finfo(scores.dtype).min,
            )
            forced_scores[:, self.eos_token_id] = 0
            scores = scores.clone()
            scores.index_copy_(0, force_rows_tensor, forced_scores)
        self.decode_step += 1
        return scores


def build_smoke_prompts(prompt_mode, batch_size):
    if prompt_mode == "default":
        return ["Paris is the capital city of"] * batch_size, [None] * batch_size

    if prompt_mode == "long_default":
        prompt = (
            "Paris is the capital city of France, and visitors often describe the city as a center "
            "for art, history, architecture, food, museums, river walks, public gardens, bookshops, "
            "cafes, music, fashion, and careful urban design. "
            "A practical travel note is to plan each day around one neighborhood, leave time for walking, "
            "and choose a museum visit early in the morning before the busiest afternoon hours. "
        ) * 3
        return [prompt] * batch_size, [None] * batch_size

    if prompt_mode == "mixed_length":
        prompt_bank = [
            "Paris?",
            "Paris is the capital city of France.",
            "Explain in one sentence why Paris became a cultural center in Europe.",
            "Give a compact travel tip about visiting Paris in spring and mention one museum.",
        ]
        force_after_steps = [None] * batch_size

    elif prompt_mode == "early_eos":
        prompt_bank = [
            "Reply with exactly one short word: yes",
            "Answer in one compact sentence: What is Paris famous for?",
            "Complete with one token only: no",
            "Give a slightly longer answer about the best season to visit Paris.",
        ]
        cycle_force = [1, None, 1, None]
        force_after_steps = [cycle_force[idx % len(cycle_force)] for idx in range(batch_size)]
    else:
        raise ValueError(f"Unknown prompt mode: {prompt_mode}")

    prompts = [prompt_bank[idx % len(prompt_bank)] for idx in range(batch_size)]
    return prompts, force_after_steps


def validate_smoke_prompt_lengths(prompt_mode, effective_prompt_lens):
    if prompt_mode in {"default", "long_default"}:
        return

    unique_prompt_lens = torch.unique(effective_prompt_lens.cpu())
    if unique_prompt_lens.numel() < 2:
        raise RuntimeError(
            f"[run_model] --prompt-mode={prompt_mode} requires a left-padded mixed-length batch, "
            f"but effective prompt lengths collapsed to {unique_prompt_lens.tolist()}. "
            "Increase --prompt-len or choose longer prompt variants."
        )


def format_prompt_lens(effective_prompt_lens):
    return [int(length) for length in effective_prompt_lens.detach().cpu().tolist()]
