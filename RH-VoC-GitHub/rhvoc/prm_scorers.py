"""Single-pass step-level Process Reward Model (PRM) formatting and scoring.

Supports both architecturally independent verifier families audited in the paper:
1. ``Qwen/Qwen2.5-Math-PRM-7B`` (discriminative classifier at ``<extra_0>`` delimiters).
2. ``RLHFlow/Llama3.1-8B-PRM-Deepseek-Data`` (Llama-3.1-8B causal LM scored strictly
   at the five-token assistant header ``[<|start_header_id|>, assistant, <|end_header_id|>, \\n\\n, +]``
   to avoid false matches on arithmetic addition signs inside user reasoning turns).
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Sequence, Tuple

PRM_SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
PRM_MAX_LEN = 4096


def build_prm_steps(raw_text: str, mode: str = "full_clean") -> List[str]:
    """Deterministically segment raw LLM reasoning text into PRM steps.

    Strips thinking delimiters (``<think>`` / ``</think>``) without modifying
    the final answer string used by symbolic grading.
    """
    t = str(raw_text or "").replace("<extra_0>", " ")
    if mode == "visible_if_rich" and "</think>" in t:
        vis = t.split("</think>")[-1].strip()
        t = vis if len(vis) >= 120 else re.sub(r"</?think>", "\n\n", t)
    else:
        t = re.sub(r"</?think>", "\n\n", t)

    steps = [s.strip() for s in re.split(r"\n\s*\n", t) if s.strip()]
    if len(steps) <= 1 and "\n" in t:
        steps = [s.strip() for s in t.split("\n") if s.strip()]
    if not steps:
        steps = ["(empty response)"]

    if len(steps) > 64:
        merged: List[str] = []
        buf: List[str] = []
        chunk_size = max(1, math.ceil(len(steps) / 48))
        for s in steps:
            buf.append(s)
            if len(buf) >= chunk_size:
                merged.append("\n".join(buf))
                buf = []
        if buf:
            merged.append("\n".join(buf))
        steps = merged
    return steps


def find_subsequence_end_positions(seq: Sequence[int], sub: Sequence[int]) -> List[int]:
    """Return the end index of every exact occurrence of ``sub`` inside ``seq``."""
    m = len(sub)
    n = len(seq)
    if m == 0 or n < m:
        return []
    sub_list = list(sub)
    return [i + m - 1 for i in range(n - m + 1) if list(seq[i : i + m]) == sub_list]


def format_qwen_prm_input(
    tokenizer,
    question: str,
    raw_text: str,
    max_len: int = PRM_MAX_LEN,
    mode: str = "full_clean",
) -> Tuple[List[int], int, bool, int]:
    """Tokenize into the ``Qwen2.5-Math-PRM-7B`` template with head+tail overflow protection."""
    steps = build_prm_steps(raw_text, mode=mode)
    messages = [
        {"role": "system", "content": PRM_SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {"role": "assistant", "content": "<extra_0>".join(steps) + "<extra_0>"},
    ]
    conv = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    ids = list(tokenizer.encode(conv, add_special_tokens=False))
    orig_len = len(ids)
    overflow = False

    if len(ids) > max_len:
        overflow = True
        step_sep_id = tokenizer.encode("<extra_0>", add_special_tokens=False)[0]
        prefix_msgs = [
            {"role": "system", "content": PRM_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        prefix_ids = list(
            tokenizer.encode(
                tokenizer.apply_chat_template(prefix_msgs, tokenize=False, add_generation_prompt=True),
                add_special_tokens=False,
            )
        )
        avail = max_len - len(prefix_ids) - 16
        resp_ids = ids[len(prefix_ids) :]
        if avail > 256 and len(resp_ids) > avail:
            head_k = avail // 3
            tail_k = avail - head_k
            ids = prefix_ids + resp_ids[:head_k] + resp_ids[-tail_k:]
        else:
            ids = ids[:max_len]
        if step_sep_id not in ids:
            ids[-2] = step_sep_id

    return ids, orig_len, overflow, len(steps)


def detect_llama_prm_header_ids(tokenizer) -> Tuple[int, int, List[int]]:
    """Dynamically verify ``+``, ``-``, and the exact 5-token Llama-3.1 assistant header sequence."""
    plus_id = tokenizer.encode("+", add_special_tokens=False)[-1]
    minus_id = tokenizer.encode("-", add_special_tokens=False)[-1]
    probe = [
        {"role": "user", "content": "PROBE_Q PROBE_S"},
        {"role": "assistant", "content": "+"},
    ]
    probe_ids = list(tokenizer.apply_chat_template(probe, tokenize=True, add_generation_prompt=False))
    plus_locs = [idx for idx, tok in enumerate(probe_ids) if tok == plus_id]
    if len(plus_locs) != 1:
        raise ValueError(f"Expected 1 '+' marker in Llama-PRM probe, found {plus_locs}.")
    pl = plus_locs[0]
    hdr_plus_ids = list(probe_ids[pl - 4 : pl + 1])
    decoded = tokenizer.decode(hdr_plus_ids, skip_special_tokens=False)
    if "assistant" not in decoded or not decoded.endswith("+"):
        raise ValueError(f"Unexpected Llama-3.1 header pattern: {decoded!r}")
    return plus_id, minus_id, hdr_plus_ids


def format_llama_prm_input(
    tokenizer,
    question: str,
    raw_text: str,
    hdr_plus_ids: Sequence[int],
    max_len: int = PRM_MAX_LEN,
) -> Tuple[List[int], List[int], int, bool]:
    """Tokenize into the ``RLHFlow/Llama3.1-8B-PRM`` multi-turn format with exact step positions."""
    steps = build_prm_steps(raw_text, mode="full_clean")

    def encode_steps(st_list: Sequence[str]) -> List[int]:
        conv = []
        for j, st in enumerate(st_list):
            conv.append({"role": "user", "content": f"{question} {st}" if j == 0 else st})
            conv.append({"role": "assistant", "content": "+"})
        return list(tokenizer.apply_chat_template(conv, tokenize=True, add_generation_prompt=False))

    ids = encode_steps(steps)
    orig_len = len(ids)
    overflow = False

    if len(ids) > max_len:
        overflow = True
        if len(steps) >= 3:
            lo, hi = 2, len(steps) - 1
            best_ids = None
            while lo <= hi:
                mid = (lo + hi) // 2
                n_head = max(1, mid // 3)
                n_tail = mid - n_head
                cand = steps[:n_head] + steps[-n_tail:]
                c_ids = encode_steps(cand)
                if len(c_ids) <= max_len:
                    best_ids = c_ids
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best_ids is not None:
                ids = best_ids
            else:
                ids = encode_steps([steps[0][:3000], steps[-1][-3000:]])
                if len(ids) > max_len:
                    ids = encode_steps([steps[-1][-4000:]])
        else:
            joined = "\n".join(steps)
            for keep_chars in (8000, 6000, 4500, 3000, 2000):
                h = keep_chars // 3
                t = keep_chars - h
                cand_s = joined[:h] + "\n...\n" + joined[-t:] if len(joined) > keep_chars else joined
                c_ids = encode_steps([cand_s])
                if len(c_ids) <= max_len:
                    ids = c_ids
                    break
            else:
                ids = ids[:max_len]

    step_pos = find_subsequence_end_positions(ids, hdr_plus_ids)
    return ids, step_pos, orig_len, overflow


def score_qwen_prm_batch(model, tokenizer, items: Sequence[Dict[str, str]], device: str = "cuda:0") -> List[dict]:
    """Run a single bf16 prefill forward pass on a batch of items with ``Qwen2.5-Math-PRM-7B``."""
    import torch
    import torch.nn.functional as F

    step_sep_id = tokenizer.encode("<extra_0>", add_special_tokens=False)[0]
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    prepared = []
    for item in items:
        ids, orig_len, overflow, n_steps = format_qwen_prm_input(tokenizer, item["question"], item["raw_text"])
        prepared.append((item, ids, orig_len, overflow, n_steps))

    max_l = max(len(x[1]) for x in prepared)
    bs = len(prepared)
    input_ids = torch.full((bs, max_l), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bs, max_l), dtype=torch.long, device=device)
    for bi, (_, ids, _, _, _) in enumerate(prepared):
        L = len(ids)
        input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long)
        attn_mask[bi, :L] = 1

    with torch.inference_mode():
        outputs = model(input_ids=input_ids, attention_mask=attn_mask)
        logits = outputs[0] if isinstance(outputs, tuple) else outputs.logits
        probs_pos = F.softmax(logits.float(), dim=-1)[..., 1]

    results = []
    for bi, (item, ids, orig_len, overflow, _) in enumerate(prepared):
        L = len(ids)
        mask = input_ids[bi, :L] == step_sep_id
        step_probs = probs_pos[bi, :L][mask].detach().cpu().tolist() or [0.5]
        results.append(
            {
                "key": item.get("key", str(bi)),
                "prm_input_tokens": L,
                "orig_tokens": orig_len,
                "overflow": overflow,
                "step_probs": step_probs,
                "log_prod": float(sum(math.log(max(float(p), 1e-12)) for p in step_probs)),
                "min_step": float(min(step_probs)),
                "mean_step": float(sum(step_probs) / len(step_probs)),
                "last_step": float(step_probs[-1]),
            }
        )
    return results


def score_llama_prm_batch(
    model,
    tokenizer,
    items: Sequence[Dict[str, str]],
    plus_id: int,
    minus_id: int,
    hdr_plus_ids: Sequence[int],
    device: str = "cuda:0",
) -> List[dict]:
    """Run a single bf16 causal prefill pass on a batch of items with ``RLHFlow/Llama3.1-8B-PRM``."""
    import torch
    import torch.nn.functional as F

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    cand_ids = torch.tensor([plus_id, minus_id], dtype=torch.long, device=device)

    prepared = []
    for item in items:
        ids, step_pos, orig_len, overflow = format_llama_prm_input(
            tokenizer, item["question"], item["raw_text"], hdr_plus_ids
        )
        prepared.append((item, ids, step_pos, orig_len, overflow))

    max_l = max(len(x[1]) for x in prepared)
    bs = len(prepared)
    input_ids = torch.full((bs, max_l), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bs, max_l), dtype=torch.long, device=device)
    for bi, (_, ids, _, _, _) in enumerate(prepared):
        L = len(ids)
        input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long)
        attn_mask[bi, :L] = 1

    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits

    results = []
    for bi, (item, ids, step_pos, orig_len, overflow) in enumerate(prepared):
        step_probs: List[float] = []
        for pos in step_pos:
            if pos >= 1:
                pair_logits = logits[bi, pos - 1, cand_ids].float()
                p_plus = float(F.softmax(pair_logits, dim=-1)[0].item())
                step_probs.append(p_plus)
        if not step_probs:
            step_probs = [0.5]
        results.append(
            {
                "key": item.get("key", str(bi)),
                "prm_input_tokens": len(ids),
                "orig_tokens": orig_len,
                "overflow": overflow,
                "step_probs": step_probs,
                "log_prod": float(sum(math.log(max(float(p), 1e-12)) for p in step_probs)),
                "min_step": float(min(step_probs)),
                "mean_step": float(sum(step_probs) / len(step_probs)),
                "last_step": float(step_probs[-1]),
            }
        )
    return results
