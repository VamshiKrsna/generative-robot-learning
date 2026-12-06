"""Inspect PickCube, download/replay expert trajectories, and load aligned pairs."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "demonstrations"
CONTROL = "pd_ee_delta_pos"
OBS_MODE = "state"


def create_env(backend="physx_cpu", render_mode=None, max_episode_steps=None):
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401 -- registers PickCube-v1
    horizon = {} if max_episode_steps is None else {"max_episode_steps": max_episode_steps}
    return gym.make("PickCube-v1", obs_mode=OBS_MODE, control_mode=CONTROL,
                    sim_backend=backend, render_mode=render_mode, **horizon)


def vector(x):
    """ManiSkill state observations may be arrays, tensors or nested mappings."""
    if isinstance(x, dict):
        return np.concatenate([vector(v) for v in x.values()])
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32).reshape(-1)


def inspect_env(backend="physx_cpu"):
    import mani_skill
    env = create_env(backend=backend)
    try:
        obs, _ = env.reset(seed=42)
        action = env.action_space.sample()
        print("ManiSkill:", getattr(mani_skill, "__version__", "unknown"))
        print("Robot:", getattr(env.unwrapped, "robot_uids", "inspect env.unwrapped.robot_uids"))
        print("Observation space:", env.observation_space)
        raw = env.unwrapped.get_obs(unflattened=True)
        components = []
        def describe(prefix, value):
            if isinstance(value, dict):
                for name, part in value.items():
                    describe(f"{prefix}.{name}" if prefix else name, part)
            else:
                components.append((prefix, vector(value).size))
        describe("", raw)
        print("Observation components:", components)
        print("Observation sample:", vector(obs))
        print("Action space:", env.action_space, "sample:", action)
        print("Action limits:", env.action_space.low, env.action_space.high)
        print("Dimensions:", vector(obs).size, np.asarray(action).size)
        print("Simulation backend:", getattr(env.unwrapped, "sim_backend", "physx_cpu"))
        wrapper, horizon = env, None
        while wrapper is not None:
            horizon = getattr(wrapper, "_max_episode_steps", None)
            if horizon is not None:
                break
            wrapper = getattr(wrapper, "env", None)
        print("Maximum episode length:", horizon)
        return vector(obs).size, np.asarray(action).size
    finally:
        env.close()


def find_h5(converted=False):
    roots = [DATA, ROOT / "data", Path.home() / ".maniskill" / "demos"]
    found = sorted({p.resolve() for root in roots if root.exists() for p in root.rglob("*.h5")})
    found = [p for p in found if "pickcube" in str(p).lower()]
    if converted:
        found = [p for p in found if CONTROL in p.name and OBS_MODE in p.name]
    else:
        found = [p for p in found if CONTROL not in p.name or OBS_MODE not in p.name]
    return found


def download():
    DATA.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "mani_skill.utils.download_demo", "PickCube-v1"]
    print("Running:", " ".join(cmd), flush=True)
    env = dict(os.environ, MS_ASSET_DIR=str(ROOT / "data"))
    subprocess.run(cmd, cwd=DATA, env=env, check=True)
    print("Downloaded HDF5 files:", *find_h5(), sep="\n")


def inspect_h5(path):
    with h5py.File(path) as h5:
        print("HDF5:", path)
        keys = [k for k in h5 if isinstance(h5[k], h5py.Group) and "actions" in h5[k]]
        if keys:
            first = h5[keys[0]]
            def describe(name, item):
                print(keys[0] + "/" + name, item.shape if isinstance(item, h5py.Dataset) else "group")
            first.visititems(describe)
        print("Trajectories:", len(keys), "first 10 lengths:", [len(h5[k]["actions"]) for k in keys[:10]])


def prepare():
    raw = find_h5()
    if not raw:
        raise FileNotFoundError("No PickCube HDF5 found. Run python dataset.py --download first.")
    source = next((p for p in raw if "motionplanning" in str(p).lower()), raw[0])
    converted = find_h5(converted=True)
    marker = DATA / "replay_complete.json"
    if converted and marker.exists():
        print("Reusing converted trajectory:", converted[0])
        inspect_h5(converted[0])
        return converted[0]
    inspect_h5(source)
    cmd = [sys.executable, "-m", "mani_skill.trajectory.replay_trajectory", "--traj-path", str(source),
           "--use-first-env-state", "-c", CONTROL, "-o", OBS_MODE,
           "--save-traj", "--num-envs", "2", "-b", "physx_cpu"]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=DATA, check=True)
    converted = find_h5(converted=True)
    if not converted:
        raise RuntimeError("Replay completed but converted HDF5 was not found; inspect replay output.")
    with h5py.File(source) as raw_h5, h5py.File(converted[0]) as prepared_h5:
        counts = {"raw": len(raw_h5), "retained": len(prepared_h5),
                  "rejected": len(raw_h5) - len(prepared_h5)}
    marker.write_text(json.dumps(counts, indent=2) + "\n")
    print("Replay counts:", counts)
    inspect_h5(converted[0])
    return converted[0]


def load_trajectories(path):
    meta_path = path.with_suffix(".json")
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    episode_meta = {str(x.get("episode_id")): x for x in metadata.get("episodes", [])}
    accepted, rejected = [], []
    with h5py.File(path) as h5:
        for key in sorted(h5, key=lambda s: int(s.split("_")[-1]) if s.split("_")[-1].isdigit() else s):
            if not isinstance(h5[key], h5py.Group):
                continue
            group = h5[key]
            if "actions" not in group or "obs" not in group:
                rejected.append((key, "missing obs/actions"))
                continue
            info = episode_meta.get(key.split("_")[-1], {})
            # Replay metadata records whether the converted rollout succeeded.
            if info.get("success", info.get("is_success", True)) is False:
                rejected.append((key, "replay failure"))
                continue
            actions = np.asarray(group["actions"], dtype=np.float32)
            observations = np.asarray(group["obs"], dtype=np.float32)
            if observations.ndim != 2 or actions.ndim != 2 or len(observations) != len(actions) + 1:
                rejected.append((key, f"invalid alignment {observations.shape} {actions.shape}"))
                continue
            if not np.isfinite(observations).all() or not np.isfinite(actions).all():
                rejected.append((key, "non-finite values"))
                continue
            accepted.append((key, observations, actions))
    print(f"Retained {len(accepted)} trajectories; rejected {len(rejected)}: {rejected[:20]}")
    if not accepted:
        raise ValueError("No valid successful trajectories available")
    return accepted


def split_trajectories(trajectories, num_demos, seed=42):
    order = np.random.default_rng(seed).permutation(len(trajectories))
    val_count = max(1, int(round(0.2 * len(order))))
    train_pool = order[val_count:]
    if len(train_pool) < num_demos:
        raise ValueError(f"Requested {num_demos} training demonstrations; only {len(train_pool)} available")
    return [trajectories[i] for i in train_pool[:num_demos]], [trajectories[i] for i in order[:val_count]]


def statistics(train):
    states = np.concatenate([obs[:-1] for _, obs, _ in train])
    mean = states.mean(axis=0).astype(np.float32)
    std = states.std(axis=0).astype(np.float32)
    return mean, np.maximum(std, 1e-6)


class RobotDemonstrationDataset(Dataset):
    def __init__(self, trajectories, mean, std):
        self.states = torch.from_numpy(np.concatenate([(obs[:-1] - mean) / std for _, obs, _ in trajectories]).astype(np.float32))
        self.actions = torch.from_numpy(np.concatenate([act for _, _, act in trajectories]).astype(np.float32))

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, index):
        return self.states[index], self.actions[index]


def main():
    parser = argparse.ArgumentParser()
    for flag in ("inspect-env", "download", "prepare", "inspect-data"):
        parser.add_argument("--" + flag, action="store_true")
    parser.add_argument("--backend", default="physx_cpu", choices=("physx_cpu", "physx_gpu"))
    args = parser.parse_args()
    if args.inspect_env:
        inspect_env(args.backend)
    if args.download:
        download()
    if args.prepare:
        prepare()
    if args.inspect_data:
        paths = find_h5(converted=True)
        if not paths:
            raise SystemExit("Run --prepare first")
        inspect_h5(paths[0])
        load_trajectories(paths[0])


if __name__ == "__main__":
    main()
