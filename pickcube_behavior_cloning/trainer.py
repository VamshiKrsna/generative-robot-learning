"""Train, evaluate and compare state-based behaviour cloning on PickCube-v1."""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import ROOT, CONTROL, OBS_MODE, RobotDemonstrationDataset, create_env
from dataset import find_h5, load_trajectories, split_trajectories, statistics, vector
from model import BehaviorCloningMLP

OUT = ROOT / "outputs"
EVAL_HORIZON = 120  # The replayed expert demonstrations reach 103 steps.


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def action_bounds():
    env = create_env()
    try:
        obs, _ = env.reset(seed=0)
        low, high = np.asarray(env.action_space.low), np.asarray(env.action_space.high)
        return vector(obs).size, low.size, bool(np.allclose(low, -1) and np.allclose(high, 1))
    finally:
        env.close()


def train(args, num_demos=None, seed=None, epochs=None, output=None):
    num_demos = num_demos or args.num_demos
    seed = args.seed if seed is None else seed
    epochs = epochs or args.epochs
    output = output or OUT
    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    (output / "plots").mkdir(exist_ok=True)
    seed_all(seed)
    converted = find_h5(converted=True)
    if not converted:
        raise FileNotFoundError("No converted trajectories; run dataset.py --download and --prepare")
    trajectories = load_trajectories(converted[0])
    train_traj, val_traj = split_trajectories(trajectories, num_demos, args.split_seed)
    mean, std = statistics(train_traj)
    (output / "run_config.json").write_text(json.dumps({
        "environment": "PickCube-v1", "observation_mode": OBS_MODE,
        "control_mode": CONTROL, "simulation_backend": "physx_cpu",
        "evaluation_horizon": EVAL_HORIZON,
        "num_demos": num_demos, "seed": seed, "split_seed": args.split_seed,
        "epochs": epochs, "batch_size": args.batch_size, "learning_rate": args.lr,
        "source_trajectory": str(converted[0].relative_to(ROOT)) if converted[0].is_relative_to(ROOT) else str(converted[0]),
    }, indent=2) + "\n")
    train_ds = RobotDemonstrationDataset(train_traj, mean, std)
    val_ds = RobotDemonstrationDataset(val_traj, mean, std)
    obs_dim, action_dim, bounded = action_bounds()
    if train_ds.states.shape[1] != obs_dim or train_ds.actions.shape[1] != action_dim:
        raise ValueError(f"Replay dimensions {train_ds.states.shape[1]}, {train_ds.actions.shape[1]} disagree with env {obs_dim}, {action_dim}")
    if not bounded:
        print("Actions are not bounded by [-1,1]; disabling final Tanh")
    model = BehaviorCloningMLP(obs_dim, action_dim, args.hidden_dim, bounded).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_epoch, best = 0, float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location=args.device, weights_only=False)
        if ck["obs_dim"] != obs_dim or ck["action_dim"] != action_dim:
            raise ValueError("Checkpoint dimensions differ from environment")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, best = ck["epoch"], ck["best_val"]
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            num_workers=args.workers, persistent_workers=args.workers > 0)
    history = []
    started = time.perf_counter()
    print("Model:", model, "parameters:", sum(p.numel() for p in model.parameters()))
    print("Samples:", len(train_ds), len(val_ds), "dimensions:", obs_dim, action_dim)
    for epoch in range(start_epoch, epochs):
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(args.device), y.to(args.device)
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        model.eval()
        sq = torch.zeros(action_dim, device=args.device)
        with torch.no_grad():
            for x, y in val_loader:
                error = model(x.to(args.device)) - y.to(args.device)
                sq += error.square().sum(dim=0)
        per_dim = (sq / len(val_ds)).cpu().tolist()
        val = float(np.mean(per_dim))
        history.append((epoch + 1, total / len(train_ds), val))
        if val < best:
            best = val
            checkpoint = dict(model=model.state_dict(), optimizer=opt.state_dict(),
                              epoch=epoch + 1, best_val=best, mean=mean, std=std,
                              obs_dim=obs_dim, action_dim=action_dim, hidden_dim=args.hidden_dim,
                              bounded=bounded, control_mode=CONTROL, obs_mode=OBS_MODE,
                              sim_backend="physx_cpu", eval_horizon=EVAL_HORIZON,
                              train_ids=[t[0] for t in train_traj], val_ids=[t[0] for t in val_traj],
                              seed=seed)
            torch.save(checkpoint, output / "checkpoints" / "best.pt")
            if output == OUT:
                torch.save(checkpoint, output / "best.pt")
        print(f"epoch {epoch+1}/{epochs}: train={history[-1][1]:.6f} val={val:.6f} per_action={per_dim}", flush=True)
    elapsed = time.perf_counter() - started
    fig, ax = plt.subplots()
    ax.plot([x[0] for x in history], [x[1] for x in history], label="train")
    ax.plot([x[0] for x in history], [x[2] for x in history], label="validation")
    ax.set(xlabel="epoch", ylabel="action MSE")
    ax.legend()
    fig.savefig(output / "plots" / "loss.png", dpi=160)
    plt.close(fig)
    model.eval()
    with torch.no_grad():
        x, y = val_ds[:min(200, len(val_ds))]
        prediction = model(x.to(args.device)).cpu().numpy()
    fig, axes = plt.subplots(action_dim, 1, figsize=(9, 2 * action_dim), sharex=True)
    for i, ax in enumerate(np.atleast_1d(axes)):
        ax.plot(y[:, i], label="expert", alpha=.7)
        ax.plot(prediction[:, i], label="predicted", alpha=.7)
        ax.set_ylabel(f"action {i}")
    axes[0].legend()
    fig.savefig(output / "plots" / "actions.png", dpi=160)
    plt.close(fig)
    print(f"Training time {elapsed:.1f}s; peak CUDA memory {torch.cuda.max_memory_allocated()/2**20:.1f} MiB" if args.device == "cuda" else f"Training time {elapsed:.1f}s (CPU)")
    return output / "checkpoints" / "best.pt", len(train_ds), best, elapsed


def _scalar(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    a = np.asarray(x)
    return float(a.reshape(-1)[0]) if a.size else None


def _point(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    a = np.asarray(x).reshape(-1)
    return a[:3].astype(float) if a.size >= 3 else None


def evaluate(checkpoint, episodes=100, record_video=False, random_policy=False,
             out=OUT, seed_start=100000):
    import imageio.v2 as imageio
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BehaviorCloningMLP(ck["obs_dim"], ck["action_dim"], ck["hidden_dim"], ck["bounded"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    env = create_env(render_mode="rgb_array" if record_video else None,
                     max_episode_steps=ck.get("eval_horizon", EVAL_HORIZON))
    rng = np.random.default_rng(2027)
    rows, paths = [], []
    video_saved = {True: False, False: False}
    for episode in range(episodes):
        obs, info = env.reset(seed=seed_start + episode)
        done, steps, reward_sum, once, grasped_once, inference = False, 0, 0., False, False, []
        gripper_path, object_path, frames = [], [], []
        while not done:
            if random_policy:
                action = rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
            else:
                state = (vector(obs) - ck["mean"]) / ck["std"]
                t0 = time.perf_counter()
                with torch.inference_mode():
                    action = model(torch.from_numpy(state).float().to(device)).cpu().numpy()
                if device == "cuda":
                    torch.cuda.synchronize()
                inference.append(time.perf_counter() - t0)
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(_scalar(terminated) or _scalar(truncated))
            steps += 1
            reward_sum += _scalar(reward) or 0.
            success = bool(_scalar(info.get("success")) or 0)
            once |= success
            grasped_once |= bool(_scalar(info.get("is_grasped")) or 0)
            if record_video and len(frames) < 500:
                try:
                    frame = env.render()
                    if isinstance(frame, torch.Tensor):
                        frame = frame.detach().cpu().numpy()
                    frame = np.asarray(frame)
                    if frame.ndim == 4 and frame.shape[0] == 1:
                        frame = frame[0]
                    frames.append(frame)
                except Exception as exc:
                    print("Rendering unavailable:", exc)
                    record_video = False
            if episode == 0:
                unwrapped = env.unwrapped
                gripper_path.append(_point(getattr(getattr(getattr(unwrapped, "agent", None), "tcp", None), "pose", None).p) if getattr(getattr(getattr(unwrapped, "agent", None), "tcp", None), "pose", None) is not None else None)
                object_path.append(_point(unwrapped.cube.pose.p) if hasattr(unwrapped, "cube") else None)
        final_success = bool(_scalar(info.get("success")) or 0)
        distance = None
        if hasattr(env.unwrapped, "cube") and hasattr(env.unwrapped, "goal_site"):
            p, goal = _point(env.unwrapped.cube.pose.p), _point(env.unwrapped.goal_site.pose.p)
            if p is not None and goal is not None:
                distance = float(np.linalg.norm(p - goal))
        rows.append(dict(success_once=once, success_end=final_success, grasp=grasped_once,
                         length=steps, reward=reward_sum, final_distance=distance,
                         latency_ms=1000 * np.mean(inference) if inference else None))
        if record_video and frames and not video_saved[final_success]:
            (out / "videos").mkdir(exist_ok=True)
            name = "success" if final_success else "failure"
            try:
                imageio.mimsave(out / "videos" / f"{name}.mp4", frames, fps=20)
                video_saved[final_success] = True
            except Exception as exc:
                print("Video encoding unavailable:", exc)
                record_video = False
        print(f"{('random' if random_policy else 'policy')} episode {episode+1}/{episodes}: success={final_success} length={steps}", flush=True)
        if episode == 0 and all(p is not None for p in gripper_path + object_path):
            paths = [np.stack(gripper_path), np.stack(object_path)]
    env.close()
    if paths:
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        for line, label in zip(paths, ("gripper", "cube")):
            ax.plot(*line.T, label=label)
        ax.legend()
        (out / "plots").mkdir(exist_ok=True)
        fig.savefig(out / "plots" / "trajectories_3d.png", dpi=160)
        plt.close(fig)
    def avg(key):
        valid = [r[key] for r in rows if r[key] is not None]
        return float(np.mean(valid)) if valid else None
    result = {key: avg(key) for key in rows[0]}
    print(json.dumps(result, indent=2))
    with (out / ("random_metrics.csv" if random_policy else "metrics.csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return result


def plot_data_efficiency(results, path):
    counts = sorted({int(r["Num_Demos"]) for r in results})
    groups = [[float(r["Success_Rate"]) for r in results
               if int(r["Num_Demos"]) == n] for n in counts]
    means = [float(np.mean(group)) for group in groups]
    spreads = [float(np.std(group)) for group in groups]
    fig, ax = plt.subplots()
    ax.errorbar(counts, means, yerr=spreads, fmt="o-", capsize=4)
    ax.set(xlabel="training demonstrations", ylabel="task success rate",
           xticks=counts, ylim=(0, max(0.03, 1.2 * max(m + s for m, s in zip(means, spreads)))))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("train", "eval", "experiment", "smoke-test"), required=True)
    parser.add_argument("--num-demos", type=int, default=50)
    parser.add_argument("--demo-counts", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--record-video", action="store_true")
    args = parser.parse_args()
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.mode == "train":
        train(args)
    elif args.mode == "eval":
        if not args.checkpoint:
            parser.error("--checkpoint is required for eval")
        eval_out = args.checkpoint.resolve().parent.parent if args.checkpoint.parent.name == "checkpoints" else OUT
        policy = evaluate(args.checkpoint, args.eval_episodes, args.record_video, out=eval_out)
        random_baseline = evaluate(args.checkpoint, args.eval_episodes, False, True,
                                   out=eval_out / "random_baseline")
        fig, ax = plt.subplots()
        labels = ["policy", "random"]
        x = np.arange(len(labels))
        ax.bar(x - 0.18, [policy["success_once"], random_baseline["success_once"]],
               width=0.36, label="success once")
        ax.bar(x + 0.18, [policy["success_end"], random_baseline["success_end"]],
               width=0.36, label="success at end")
        ax.set(xticks=x, xticklabels=labels, ylabel="success rate", ylim=(0, 1))
        ax.legend()
        (eval_out / "plots").mkdir(exist_ok=True)
        fig.savefig(eval_out / "plots" / "success_rates.png", dpi=160)
        plt.close(fig)
    elif args.mode == "smoke-test":
        ck, *_ = train(args, num_demos=10, epochs=1, output=OUT / "smoke")
        evaluate(ck, episodes=2, out=OUT / "smoke")
    else:
        results = []
        for n in args.demo_counts:
            for seed in args.seeds:
                target = OUT / f"demos_{n}_seed_{seed}"
                try:
                    ck, samples, val, elapsed = train(args, num_demos=n, seed=seed, output=target)
                except ValueError as exc:
                    print("Skipping:", exc)
                    continue
                metrics = evaluate(ck, args.eval_episodes, out=target)
                results.append(dict(Num_Demos=n, Seed=seed, Num_Samples=samples, Val_MSE=val,
                                    Success_Rate=metrics["success_end"], Training_Time=elapsed,
                                    Inference_Latency=metrics["latency_ms"]))
        if results:
            OUT.mkdir(exist_ok=True)
            with (OUT / "experiment_results.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(results)
            summary = []
            for n in sorted({r["Num_Demos"] for r in results}):
                group = [r for r in results if r["Num_Demos"] == n]
                record = {"Num_Demos": n, "Runs": len(group)}
                for field in ("Num_Samples", "Val_MSE", "Success_Rate", "Training_Time", "Inference_Latency"):
                    values = [r[field] for r in group if r[field] is not None]
                    record[field + "_mean"] = float(np.mean(values)) if values else None
                    record[field + "_std"] = float(np.std(values)) if values else None
                summary.append(record)
            with (OUT / "experiment_summary.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(summary)
            print("Data efficiency summary:", json.dumps(summary, indent=2))
            plot_data_efficiency(results, OUT / "plots" / "data_efficiency.png")


if __name__ == "__main__":
    main()
