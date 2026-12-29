#!/usr/bin/env python3
"""Evaluate a Stable-Baselines3 2048 agent over a fixed set of games.

Supports the PPO family only (MaskablePPO, falling back to PPO). The name is
deliberately not algorithm-specific: other algorithms are worth investigating,
and only load_model would need to change.

Plays greedily (deterministic policy) with illegal moves masked out, and
reports the mean score with its standard error, the median highest tile and
the full tile distribution.

Example:
    python evaluate.py ppo_model_final_123.zip --episodes 300

Comparing two models:
    python evaluate.py a.zip b.zip --episodes 1000
"""
from __future__ import annotations

import argparse
import collections
import math
import statistics

import numpy as np

from env.envs.game2048_env import Game2048Env


def load_model(path: str, device: str = "cpu"):
    """Load a MaskablePPO model, falling back to plain PPO.

    The policy is forced into evaluation mode. This matters: SB3 returns a
    loaded policy with training=True, and the feature extractor contains
    BatchNorm layers. predict() switches to eval mode internally, but any
    direct call into the policy (get_distribution, evaluate_actions, ...)
    would otherwise run BatchNorm in training mode and update its running
    statistics, silently changing the model part-way through a run and
    making results irreproducible.
    """
    try:
        from sb3_contrib import MaskablePPO

        model = MaskablePPO.load(path, device=device)
    except Exception:
        from stable_baselines3 import PPO

        model = PPO.load(path, device=device)
    model.policy.set_training_mode(False)
    return model


def play_episode(model, seed: int, masked: bool = True, max_steps: int = 20000):
    """Play one game greedily; return (score, highest tile, moves)."""
    env = Game2048Env()
    obs, _ = env.reset(seed=seed)
    steps = 0
    while steps < max_steps:
        mask = env.action_mask()
        if not mask.any():
            break  # no legal move: game over
        if masked:
            action, _ = model.predict(obs, deterministic=True, action_masks=mask)
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, _, _ = env.step(int(action))
        steps += 1
        if terminated:
            break
    return env.score, int(env.highest()), steps


def evaluate(model, episodes: int, seed0: int, masked: bool = True) -> dict:
    """Play `episodes` games from consecutive seeds starting at `seed0`."""
    scores, tiles, moves = [], [], []
    for i in range(episodes):
        score, tile, n = play_episode(model, seed0 + i, masked=masked)
        scores.append(score)
        tiles.append(tile)
        moves.append(n)
    sd = statistics.stdev(scores) if len(scores) > 1 else 0.0
    counts = collections.Counter(tiles)
    reached = sum(v for k, v in counts.items() if k >= 1024)
    return {
        "mean": statistics.mean(scores),
        "se": sd / math.sqrt(len(scores)) if scores else 0.0,
        # median_low always returns a tile that actually occurred; plain
        # median averages the two middle values on an even count and can
        # report a number that is not a power of two.
        "median_tile": statistics.median_low(tiles),
        "mean_moves": statistics.mean(moves),
        "tiles": dict(sorted(counts.items())),
        "rate_1024": reached / len(scores) if scores else 0.0,
        "n": len(scores),
    }


def main() -> None:
    args = parse_args()
    results = {}
    for path in args.models:
        model = load_model(path, device=args.device)
        r = evaluate(model, args.episodes, args.seed, masked=not args.no_mask)
        results[path] = r
        print(
            f"{path}\n"
            f"  mean score  {r['mean']:9.1f} +/- {r['se']:.1f} (SE, n={r['n']})\n"
            f"  median tile {r['median_tile']:9d}\n"
            f"  mean moves  {r['mean_moves']:9.1f}\n"
            f"  >=1024 in   {100 * r['rate_1024']:8.1f}% of games\n"
            f"  tiles       {r['tiles']}\n"
        )

    if len(args.models) == 2:
        a, b = (results[m] for m in args.models)
        diff = b["mean"] - a["mean"]
        dse = math.sqrt(a["se"] ** 2 + b["se"] ** 2)
        sigma = diff / dse if dse else float("nan")
        print(f"difference (second - first) = {diff:+.1f} +/- {dse:.1f}  => {sigma:.2f} SE")
        if abs(sigma) < 2:
            print("  Not significant: treat these models as indistinguishable.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+", help="Path(s) to saved model .zip files")
    p.add_argument("--episodes", type=int, default=300,
                   help="Games per model. Scores vary enough that fewer than ~300 "
                        "cannot separate two good models (default: 300)")
    p.add_argument("--seed", type=int, default=5000,
                   help="First episode seed; games use consecutive seeds from here. "
                        "Use a seed range you did not select the model on (default: 5000)")
    p.add_argument("--no-mask", action="store_true",
                   help="Do not mask illegal moves. An illegal move ends the episode, "
                        "so unmasked scores are far lower and are not comparable")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


if __name__ == "__main__":
    main()
