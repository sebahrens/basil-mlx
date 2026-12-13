"""Run the Basil-1B reference sampler on Apple Silicon or CPU."""

import argparse

import torch

from basil_infer import generate_ancestral, load_basil_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--checkpoint", default="Rhine-AI/basil-1b")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--steps-per-block", type=int, default=32)
    parser.add_argument("--think", action="store_true")
    args = parser.parse_args()

    if args.max_new_tokens < 1 or args.steps_per_block < 1:
        parser.error("token and step counts must be positive")
    mps = torch.backends.mps.is_available()
    device = ("mps" if mps else "cpu") if args.device == "auto" else args.device
    if device == "mps" and not mps:
        parser.error("MPS is unavailable. Use --device cpu or native arm64 Python on Apple Silicon.")

    revision = "4a6f256d268118832c62fa6e27aa2df9c3d3bd75" if args.checkpoint == "Rhine-AI/basil-1b" else None
    print(f"Loading {args.checkpoint} on {device} (FP32)…", flush=True)
    model = load_basil_checkpoint(args.checkpoint, device=device, revision=revision)
    text, stats = generate_ancestral(
        model,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        steps_per_block=args.steps_per_block,
        think=args.think,
    )
    print(text)
    print(f"Generated {stats.tokens} tokens in {stats.elapsed_s:.1f}s ({stats.tps:.1f} tok/s)")


if __name__ == "__main__":
    main()
