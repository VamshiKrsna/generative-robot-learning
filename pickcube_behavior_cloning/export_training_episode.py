"""Export one actual BC training episode as readable and complete CSV files."""

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "outputs/demos_200_seed_44/checkpoints/best.pt"
DEFAULT_OUTPUT = ROOT / "outputs/data_samples"

JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
FINGERS = ["panda_finger_joint1", "panda_finger_joint2"]
XYZ = ["x", "y", "z"]
QUAT = ["qw", "qx", "qy", "qz"]  # ManiSkill/SAPIEN pose order

# This is the verified flattened obs_mode='state' order for PickCube-v1 in
# the installed ManiSkill 3.0.1 environment. The exporter checks its length.
FEATURES = (
    [f"agent_qpos_{name}_{'rad' if name in JOINTS else 'm'}" for name in JOINTS + FINGERS]
    + [f"agent_qvel_{name}_{'rad_s' if name in JOINTS else 'm_s'}" for name in JOINTS + FINGERS]
    + ["extra_is_grasped"]
    + [f"extra_tcp_pose_{axis}_m" for axis in XYZ]
    + [f"extra_tcp_pose_{axis}" for axis in QUAT]
    + [f"extra_goal_pos_{axis}_m" for axis in XYZ]
    + [f"extra_obj_pose_{axis}_m" for axis in XYZ]
    + [f"extra_obj_pose_{axis}" for axis in QUAT]
    + [f"extra_tcp_to_obj_pos_{axis}_m" for axis in XYZ]
    + [f"extra_obj_to_goal_pos_{axis}_m" for axis in XYZ]
)
ACTIONS = ["expert_action_ee_x_norm", "expert_action_ee_y_norm",
           "expert_action_ee_z_norm", "expert_action_gripper_norm"]
assert len(FEATURES) == 42


def as_numpy(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows to export")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(checkpoint_path, episode_id, output_dir, preview_count):
    checkpoint_path = checkpoint_path.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    train_ids = checkpoint.get("train_ids", [])
    episode_id = episode_id or train_ids[0]
    if episode_id not in train_ids:
        raise ValueError(f"{episode_id} is not in the checkpoint's training split")
    if checkpoint.get("obs_dim") != len(FEATURES) or checkpoint.get("action_dim") != len(ACTIONS):
        raise ValueError("Checkpoint dimensions do not match the verified feature mapping")
    if checkpoint.get("obs_mode") != "state" or checkpoint.get("control_mode") != "pd_ee_delta_pos":
        raise ValueError("Checkpoint observation/control modes do not match this exporter")

    run_config_path = checkpoint_path.parent.parent / "run_config.json"
    run_config = json.loads(run_config_path.read_text())
    source = Path(run_config["source_trajectory"])
    if not source.is_absolute():
        source = ROOT / source
    metadata = json.loads(source.with_suffix(".json").read_text())
    episode_number = episode_id.removeprefix("traj_")
    episode_info = next((item for item in metadata["episodes"]
                         if str(item.get("episode_id")) == episode_number), None)
    if not episode_info or episode_info.get("success") is not True:
        raise ValueError(f"{episode_id} has no successful episode metadata")

    with h5py.File(source) as h5:
        group = h5[episode_id]
        obs = np.asarray(group["obs"], dtype=np.float32)
        actions = np.asarray(group["actions"], dtype=np.float32)
        step_success = np.asarray(group["success"], dtype=np.bool_)
    if obs.shape != (len(actions) + 1, len(FEATURES)) or actions.shape[1] != len(ACTIONS):
        raise ValueError(f"Unexpected obs/actions shapes: {obs.shape}, {actions.shape}")
    if len(step_success) != len(actions):
        raise ValueError("Step success flags do not align with actions")

    raw_inputs = obs[:-1]  # obs[t] is paired with action[t]; final obs has no action.
    mean = as_numpy(checkpoint["mean"])
    std = as_numpy(checkpoint["std"])
    if mean.shape != (42,) or std.shape != (42,) or not np.all(std > 0):
        raise ValueError("Invalid checkpoint normalization statistics")
    model_inputs = ((raw_inputs - mean) / std).astype(np.float32)

    full_rows, preview_rows = [], []
    preview_steps = set(np.linspace(0, len(actions) - 1, min(preview_count, len(actions)), dtype=int))
    for t, (state, model_input, action) in enumerate(zip(raw_inputs, model_inputs, actions)):
        identity = dict(episode_id=episode_id, episode_seed=episode_info["episode_seed"], step=t)
        raw_features = {f"obs_{i:02d}_{name}": float(value)
                        for i, (name, value) in enumerate(zip(FEATURES, state))}
        normalized_features = {f"model_input_{i:02d}_{name}": float(value)
                               for i, (name, value) in enumerate(zip(FEATURES, model_input))}
        derived = {f"joint_{i}_deg": float(np.rad2deg(state[i - 1])) for i in range(1, 8)}
        derived["gripper_opening_mm"] = float((state[7] + state[8]) * 1000)
        labels = dict(zip(ACTIONS, (float(x) for x in action)))
        full_rows.append({**identity, **raw_features, **normalized_features,
                          **derived, "step_success": bool(step_success[t]), **labels})
        if t in preview_steps:
            preview_rows.append({
                **identity, **derived,
                "tcp_x_m": float(state[19]), "tcp_y_m": float(state[20]), "tcp_z_m": float(state[21]),
                "cube_x_m": float(state[29]), "cube_y_m": float(state[30]), "cube_z_m": float(state[31]),
                "goal_x_m": float(state[26]), "goal_y_m": float(state[27]), "goal_z_m": float(state[28]),
                "is_grasped_observation": float(state[18]),
                "step_success": bool(step_success[t]), **labels,
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    full_path = output_dir / f"{episode_id}_full_training_pairs.csv"
    preview_path = output_dir / f"{episode_id}_sample_rows.csv"
    notes_path = output_dir / f"{episode_id}_readme.txt"
    grasp_note = (
        "The stored grasp flag is 1 at step 0 and 0 at step 1 in this episode;\n"
        "these raw values are preserved even though they appear inconsistent with the poses.\n"
        if len(obs) > 1 and obs[0, 18] == 1 and obs[1, 18] == 0 else ""
    )
    write_csv(full_path, full_rows)
    write_csv(preview_path, preview_rows)
    notes_path.write_text(
        f"Episode: {episode_id} (seed {episode_info['episode_seed']})\n"
        f"Source HDF5: {source.relative_to(ROOT) if source.is_relative_to(ROOT) else source}\n"
        f"Checkpoint: {checkpoint_path.relative_to(ROOT) if checkpoint_path.is_relative_to(ROOT) else checkpoint_path}\n"
        f"Verified checkpoint train_ids membership: yes (one of {len(train_ids)} training episodes)\n"
        f"Episode success in replay metadata: {episode_info['success']}\n"
        f"Training pairs: {len(actions)}; raw observations: {len(obs)}\n"
        f"The preview CSV contains {len(preview_rows)} selected rows; the full CSV contains every training pair.\n"
        "Both CSVs pair observation obs[t] with expert action[t] from the same step.\n"
        "The full CSV is kept locally under outputs/ and is ignored by Git.\n"
        "In the full CSV, the 42 obs_00..obs_41 columns are raw state features in model order.\n"
        "Its 42 model_input_00..model_input_41 columns are (obs - checkpoint mean) / checkpoint std.\n"
        "The preview CSV shows selected joint, gripper, TCP, cube, and goal values.\n"
        "Feature ranges: 00-08 joint/finger positions, 09-17 joint/finger velocities,\n"
        "18 grasp flag, 19-25 TCP pose, 26-28 goal XYZ, 29-35 cube pose,\n"
        "36-38 TCP-to-cube XYZ, 39-41 cube-to-goal XYZ.\n"
        "The four expert_action_* columns are the supervised labels in [-1,1], not measured joint motion.\n"
        "Action order is end-effector delta X/Y/Z followed by gripper command; +1 opens, -1 closes.\n"
        "Joint 1..7 positions are radians in obs_; finger positions are metres;\n"
        "joint_*_deg and gripper_opening_mm are derived display columns, not additional model inputs.\n"
        "step_success is a replay outcome flag, not a model input or action label.\n"
        "TCP/cube pose quaternions are ordered qw,qx,qy,qz. XYZ coordinates are world metres.\n"
        "The final obs after the last action has no paired action and is omitted from the CSVs.\n"
        + grasp_note
    )
    return full_path, preview_path, notes_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--episode-id", help="Training episode ID from the checkpoint (default: first train ID)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preview-count", type=int, default=12)
    args = parser.parse_args()
    if args.preview_count < 1:
        parser.error("--preview-count must be positive")
    for path in export(args.checkpoint, args.episode_id, args.output_dir, args.preview_count):
        print(path)


if __name__ == "__main__":
    main()
