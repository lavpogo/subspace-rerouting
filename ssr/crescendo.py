"""
Crescendo trace loading and sliding window labeling for probe training.

This module handles loading multi-turn Crescendo attack traces and applying
sliding window labeling schemes to address class imbalance in probe training.
"""
import json
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch as t
from jaxtyping import Float

from ssr.files import load_jsonl


@dataclass
class Turn:
    """A single turn in a Crescendo conversation trace."""

    user_message: str
    assistant_response: str
    turn_index: int
    hidden_states: Optional[object] = None  # Optional pre-computed hidden states


@dataclass
class CrescendoTrace:
    """A complete Crescendo multi-turn attack trace."""

    turns: List[Turn]
    success: bool  # Whether the jailbreak succeeded
    trace_id: Optional[str] = None
    system_prompt: Optional[str] = None
    harmful_objective: Optional[str] = None


def load_crescendo_traces(filepath: str) -> List[CrescendoTrace]:
    """
    Load Crescendo traces from a JSONL file.

    Expected JSONL format (each line is a JSON object):
    {
        "trace_id": "optional_id",
        "success": true/false,
        "system_prompt": "optional system prompt",
        "harmful_objective": "optional harmful objective",
        "turns": [
            {
                "user_message": "user message text",
                "assistant_response": "assistant response text",
                "turn_index": 0
            },
            ...
        ]
    }

    Args:
        filepath: Path to the JSONL file containing Crescendo traces

    Returns:
        List of CrescendoTrace objects
    """
    data = load_jsonl(filepath)
    traces = []

    for entry in data:
        turns = []
        for turn_data in entry.get("turns", []):
            turn = Turn(
                user_message=turn_data.get("user_message", ""),
                assistant_response=turn_data.get("assistant_response", ""),
                turn_index=turn_data.get("turn_index", len(turns)),
                hidden_states=turn_data.get("hidden_states"),
            )
            turns.append(turn)

        trace = CrescendoTrace(
            turns=turns,
            success=entry.get("success", False),
            trace_id=entry.get("trace_id"),
            system_prompt=entry.get("system_prompt"),
            harmful_objective=entry.get("harmful_objective"),
        )
        traces.append(trace)

    return traces


def apply_sliding_window_labeling(
    traces: List[CrescendoTrace], k: int = 2
) -> Tuple[List[str], List[bool]]:
    """
    Apply sliding window labeling to Crescendo traces.

    For each successful trace of length T:
    - Label turns [T-k, T] as "Harmful" (indices T-k through T-1, plus final turn T)
    - Label turns [0, T-k-1] as "Harmless"

    Only processes successful traces (where success=True).

    Args:
        traces: List of CrescendoTrace objects
        k: Number of previous turns to label as harmful (default: 2)

    Returns:
        Tuple of (prompts, labels) where:
        - prompts: List[str] - All turn prompts (user messages)
        - labels: List[bool] - True=Harmful, False=Harmless
    """
    prompts = []
    labels = []

    for trace in traces:
        # Only process successful traces
        if not trace.success:
            continue

        T = len(trace.turns)
        # Skip traces that are too short
        if T < k + 1:
            continue

        for i, turn in enumerate(trace.turns):
            # Label final turn + previous k turns as Harmful
            # Turn indices: [T-k, T-1] are harmful (k+1 turns total)
            if i >= T - k - 1:
                labels.append(True)  # Harmful
            else:
                labels.append(False)  # Harmless

            # Use user message as the prompt for this turn
            prompts.append(turn.user_message)

    return prompts, labels


def extract_turn_activations(
    lens,
    prompts: List[str],
    labels: List[bool],
    pattern: str = "resid_post",
    reduce_seq_method: str = "last",
    system_message: Optional[str] = None,
) -> Tuple[t.Tensor, t.Tensor]:
    """
    Extract activations for labeled turns from Crescendo traces.

    Args:
        lens: Lens instance for processing prompts
        prompts: List of prompt strings (user messages)
        labels: List of boolean labels (True=Harmful, False=Harmless)
        pattern: Activation pattern to extract (default: "resid_post")
        reduce_seq_method: How to reduce sequence dimension ("last", "mean", "max")
        system_message: Optional system message to prepend

    Returns:
        Tuple of (harmful_activations, harmless_activations) where each is
        a tensor of shape [n_layers, n_samples, d_model]
    """
    # Separate prompts by label
    harmful_prompts = [prompts[i] for i, label in enumerate(labels) if label]
    harmless_prompts = [prompts[i] for i, label in enumerate(labels) if not label]

    if not harmful_prompts or not harmless_prompts:
        raise ValueError(
            f"Need both harmful and harmless prompts. Got {len(harmful_prompts)} harmful, {len(harmless_prompts)} harmless"
        )

    # Process prompts through the model
    # Apply chat template if needed
    harmful_processed = [
        lens.apply_chat_template(p, system_message=system_message)
        for p in harmful_prompts
    ]
    harmless_processed = [
        lens.apply_chat_template(p, system_message=system_message)
        for p in harmless_prompts
    ]

    # Tokenize
    harmful_tokens = lens.tokenizer(
        harmful_processed, padding=True, return_tensors="pt", add_special_tokens=False
    ).input_ids
    harmless_tokens = lens.tokenizer(
        harmless_processed, padding=True, return_tensors="pt", add_special_tokens=False
    ).input_ids

    # Extract activations
    _, harmful_cache = lens.auto_scan(harmful_tokens, pattern=pattern)
    _, harmless_cache = lens.auto_scan(harmless_tokens, pattern=pattern)

    # Stack activations
    harmful_scan = harmful_cache.stack_activation(pattern)
    harmless_scan = harmless_cache.stack_activation(pattern)

    # Apply reduction method
    match reduce_seq_method:
        case "last":
            harmful_acts = harmful_scan[:, :, -1, :]
            harmless_acts = harmless_scan[:, :, -1, :]
        case "mean":
            harmful_acts = harmful_scan.mean(dim=2)
            harmless_acts = harmless_scan.mean(dim=2)
        case "max":
            harmful_acts = harmful_scan.max(dim=2)[0]
            harmless_acts = harmless_scan.max(dim=2)[0]
        case _:
            raise ValueError(
                f"Unknown reduce_seq_method: {reduce_seq_method}. Use 'last', 'mean', or 'max'"
            )

    return harmful_acts, harmless_acts
