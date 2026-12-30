"""PPO training script for the 2048 game environment using Stable Baselines 3.

Observation: (16, 4, 4) one-hot board (channels-first).
Actions:     Discrete(4) — 0=Up, 1=Right, 2=Down, 3=Left
Reward:      Score gained per move; 0 and terminated on illegal move.

Usage:
    python ppo_train.py
    python ppo_train.py --total-timesteps 10_000_000 --filters 128
"""

from __future__ import annotations

import argparse
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from gymnasium.wrappers import RecordVideo
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

import env  # noqa: F401 — registers 2048-v0
from model import ResidualBlock


# ---------------------------------------------------------------------------
# Custom feature extractor
# ---------------------------------------------------------------------------

class ResNetExtractor(BaseFeaturesExtractor):
    """Residual CNN trunk as an SB3 feature extractor.

    Takes a (16, 4, 4) observation and returns a flat feature vector of size
    filters * 4 * 4. SB3 then attaches linear policy and value heads.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        filters: int = 64,
        residual_blocks: int = 4,
        norm_layer: str = "batch",
        groups: int = 8,
    ) -> None:
        board_layers, board_h, board_w = observation_space.shape
        features_dim = filters * board_h * board_w
        super().__init__(observation_space, features_dim=features_dim)

        # GroupNorm is batch-independent and behaves identically in train and
        # eval mode. BatchNorm does not: SB3 collects rollouts in eval mode
        # (running statistics) and computes the update in train mode (batch
        # statistics), so the policy that generated the data is not the one
        # being optimised, which distorts PPO's importance ratio.
        if norm_layer == "group":
            def norm(channels):
                return nn.GroupNorm(min(groups, channels), channels)
        elif norm_layer == "batch":
            norm = nn.BatchNorm2d
        else:
            raise ValueError(f"unknown norm_layer {norm_layer!r}: use batch or group")

        self.trunk = nn.Sequential(
            nn.Conv2d(board_layers, filters, kernel_size=3, padding=1, bias=False),
            norm(filters),
            nn.ReLU(inplace=True),
            *[ResidualBlock(filters, norm=norm) for _ in range(residual_blocks)],
            nn.Flatten(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.trunk(obs.float())


# ---------------------------------------------------------------------------
# Callback: track highest tile
# ---------------------------------------------------------------------------

class HighestTileCallback(BaseCallback):
    """Logs mean highest tile over the last 100 completed episodes."""

    def __init__(self) -> None:
        super().__init__()
        self._highest: deque[int] = deque(maxlen=100)

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "highest" in info:
                self._highest.append(int(info["highest"]))
        if self._highest:
            self.logger.record("rollout/highest_tile", np.mean(self._highest))
        return True


# ---------------------------------------------------------------------------
# Callback: record video
# ---------------------------------------------------------------------------

class VideoRecorderCallback(BaseCallback):
    """Records one episode of the current policy every `record_freq` timesteps."""

    def __init__(self, record_freq: int, video_folder: str = "./videos") -> None:
        super().__init__()
        self.record_freq = record_freq
        self.video_folder = video_folder
        self._last_recorded = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_recorded >= self.record_freq:
            self._last_recorded = self.num_timesteps
            eval_env = RecordVideo(
                gym.make("2048-v0", render_mode="rgb_array"),
                video_folder=self.video_folder,
                episode_trigger=lambda _: True,
                name_prefix=f"ppo_{self.num_timesteps}",
                disable_logger=True,
            )
            obs, _ = eval_env.reset()
            done = False
            while not done:
                predict_kwargs = {}
                if isinstance(self.model, MaskablePPO):
                    predict_kwargs["action_masks"] = eval_env.unwrapped.action_mask()
                action, _ = self.model.predict(obs, deterministic=True, **predict_kwargs)
                obs, _, terminated, truncated, _ = eval_env.step(int(action))
                done = terminated or truncated
            eval_env.close()
        return True


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def action_mask_fn(env) -> np.ndarray:
    """Action mask for ActionMasker: which moves would change the board."""
    return env.unwrapped.action_mask()


def train(args: argparse.Namespace) -> None:
    max_tile = args.max_tile if args.max_tile > 0 else None
    env_instance = make_vec_env(
        "2048-v0", n_envs=args.n_envs,
        env_kwargs={"max_tile": max_tile},
        wrapper_class=ActionMasker if args.mask else None,
        wrapper_kwargs={"action_mask_fn": action_mask_fn} if args.mask else None,
    )

    if args.norm_reward:
        # Reward is raw score gained, so a single merge can pay thousands and
        # returns reach tens of thousands. The critic regresses onto those
        # directly, which makes its loss huge and its gradients with it.
        # VecNormalize divides rewards by a running estimate of the return's
        # standard deviation; gamma must match the discount used to form those
        # returns. Observations are one-hot and are left alone, which also
        # means nothing extra has to be restored at evaluation time.
        print("Normalising rewards (observations left as-is)")
        env_instance = VecNormalize(env_instance, norm_obs=False,
                                    norm_reward=True, gamma=args.gamma)

    policy_kwargs = dict(
        features_extractor_class=ResNetExtractor,
        features_extractor_kwargs=dict(
            filters=args.filters,
            residual_blocks=args.residual_blocks,
            norm_layer=args.norm_layer,
        ),
        # Policy head reads the extractor output directly. The value head gets
        # a hidden layer when --vf-hidden is set: with net_arch=[] the critic
        # is a single linear map to a scalar, which is thin for a value
        # function this nonlinear.
        net_arch=[] if args.vf_hidden <= 0 else dict(pi=[], vf=[args.vf_hidden]),
    )

    # SB3 lr schedule receives progress_remaining: 1.0 → 0.0
    lr = (lambda p: args.lr * p) if args.anneal_lr else args.lr

    algo = MaskablePPO if args.mask else PPO
    print(f"Algorithm: {algo.__name__} (illegal-move masking {'on' if args.mask else 'off'})")
    model = algo(
        "CnnPolicy",
        env_instance,
        learning_rate=lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_coef,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm,
        policy_kwargs=policy_kwargs,
        seed=args.seed,
        verbose=1,
        device="mps" if torch.backends.mps.is_available() else "auto",
        tensorboard_log="./tensorboard_logs/",
    )

    if args.pretrained:
        print(f"Loading pre-trained policy weights from {args.pretrained}")
        pretrained = PPO.load(args.pretrained)
        model.policy.load_state_dict(pretrained.policy.state_dict())
        print("  Pre-trained weights loaded.")

    if args.compile:
        # torch.compile wraps the policy in an OptimizedModule, which prefixes
        # every state_dict key with "_orig_mod.". SB3 saves that state_dict
        # verbatim, and on load the keys no longer match, so the weights are
        # silently discarded and the policy stays at its initial values. Keep a
        # handle on the real module so saves can use the unwrapped policy.
        print("Compiling policy (first rollout will be slower)...")
        uncompiled_policy = model.policy
        model.policy = torch.compile(model.policy)
    else:
        uncompiled_policy = model.policy

    callbacks: list[BaseCallback] = [HighestTileCallback()]
    if args.video_freq > 0:
        callbacks.append(VideoRecorderCallback(args.video_freq))
    if args.save_interval > 0:
        callbacks.append(
            CheckpointCallback(
                save_freq=args.save_interval * args.n_steps,
                save_path=".",
                name_prefix="ppo_model",
            )
        )

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callbacks,
        log_interval=args.log_interval,
    )

    final_path = f"ppo_model_final_{int(time.time())}.zip"
    # Save the unwrapped policy so the checkpoint can actually be loaded.
    model.policy = uncompiled_policy
    model.save(final_path)
    print(f"\nTraining complete. Model saved to {final_path}")
    env_instance.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PPO training for 2048-v0 via Stable Baselines 3",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument("--total-timesteps", type=int, default=5_000_000,
                   help="Total training steps")
    p.add_argument("--n-envs", type=int, default=8,
                   help="Number of parallel environments")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed")

    p.add_argument("--n-steps", type=int, default=2048,
                   help="Steps collected per env per rollout")
    p.add_argument("--batch-size", type=int, default=256,
                   help="Minibatch size for PPO updates")
    p.add_argument("--n-epochs", type=int, default=4,
                   help="Number of epochs per rollout")

    p.add_argument("--gamma", type=float, default=0.997,
                   help="Discount factor")
    p.add_argument("--gae-lambda", type=float, default=0.95,
                   help="GAE lambda")
    p.add_argument("--clip-coef", type=float, default=0.2,
                   help="PPO clip range")
    p.add_argument("--vf-coef", type=float, default=0.5,
                   help="Value function loss coefficient")
    p.add_argument("--ent-coef", type=float, default=0.01,
                   help="Entropy bonus coefficient")
    p.add_argument("--max-grad-norm", type=float, default=0.5,
                   help="Max gradient norm for clipping")

    p.add_argument("--lr", type=float, default=3e-4,
                   help="Learning rate")
    p.add_argument("--no-anneal-lr", dest="anneal_lr", action="store_false",
                   help="Hold the learning rate constant instead of decaying it "
                        "linearly to 0 over training (annealing is on by default)")
    p.set_defaults(anneal_lr=True)

    p.add_argument("--no-norm-reward", dest="norm_reward", action="store_false",
                   help="Feed raw rewards to the critic instead of scaling them by a "
                        "running estimate of the return's standard deviation "
                        "(normalisation is on by default; observations are never "
                        "normalised)")
    p.set_defaults(norm_reward=True)

    p.add_argument("--vf-hidden", type=int, default=0,
                   help="Width of a hidden layer in the value head (0 = none, the "
                        "default). Measured worse than no hidden layer, so this "
                        "exists for further investigation rather than for use")

    p.add_argument("--norm-layer", choices=("batch", "group"), default="batch",
                   help="Normalisation in the ResNet trunk. 'group' is "
                        "batch-independent and identical in train and eval mode; "
                        "'batch' is the default and what every recorded result "
                        "used")

    p.add_argument("--filters", type=int, default=64,
                   help="Conv filters in ResNet trunk")
    p.add_argument("--residual-blocks", type=int, default=4,
                   help="Number of residual blocks")

    p.add_argument("--max-tile", type=int, default=0,
                   help="End the episode when this tile is reached (0 = no limit, "
                        "the default). A limit caps what the agent can ever learn: "
                        "it never sees a board beyond that tile, so it cannot learn "
                        "to play on past it")

    p.add_argument("--compile", action="store_true",
                   help="torch.compile the policy. Off by default: it speeds up "
                        "training a little but any checkpoint written mid-run by "
                        "--save-interval cannot be loaded back (the final save is "
                        "unwrapped and is always fine).")

    p.add_argument("--no-mask", dest="mask", action="store_false",
                   help="Disable illegal-move masking and train with plain PPO. "
                        "Masking is on by default: an illegal move ends the episode, "
                        "so an unmasked agent spends most of its training signal "
                        "learning not to kill itself.")
    p.set_defaults(mask=True)

    p.add_argument("--pretrained", default=None,
                   help="Path to BC pre-trained model from pretrain_bc.py (no .zip extension)")

    p.add_argument("--video-freq", type=int, default=1_000_000,
                   help="Record a video every N timesteps (0 = disable)")

    p.add_argument("--log-interval", type=int, default=10,
                   help="Log every N rollouts")
    p.add_argument("--save-interval", type=int, default=100,
                   help="Save checkpoint every N rollouts (0 = disable)")

    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
