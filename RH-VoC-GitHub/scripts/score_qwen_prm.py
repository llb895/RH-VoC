#!/usr/bin/env python3
"""Batched bf16 single-pass prefill step scoring with Qwen/Qwen2.5-Math-PRM-7B."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rhvoc.prm_scorers import score_qwen_prm_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Score candidate reasoning traces with Qwen2.5-Math-PRM-7B")
    parser.add_argument("--model-name-or-path", type=str, default="Qwen/Qwen2.5-Math-PRM-7B")
    parser.add_argument("--input-jsonl", type=Path, required=True, help="JSONL with {key, question, raw_text}")
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = (
        AutoModel.from_pretrained(args.model_name_or_path, torch_dtype=torch.bfloat16, trust_remote_code=True)
        .to(args.device)
        .eval()
    )

    with args.input_jsonl.open("r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as fout:
        for i in range(0, len(items), args.batch_size):
            batch = items[i : i + args.batch_size]
            for res in score_qwen_prm_batch(model, tokenizer, batch, device=args.device):
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(f"Scored {len(items)} traces -> {args.output_jsonl}")


if __name__ == "__main__":
    main()
