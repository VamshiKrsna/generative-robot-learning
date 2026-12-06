Episode: traj_911 (seed 913)
Source HDF5: data/demos/PickCube-v1/motionplanning/trajectory.state.pd_ee_delta_pos.physx_cpu.h5
Checkpoint: outputs/demos_200_seed_44/checkpoints/best.pt
Verified checkpoint train_ids membership: yes (one of 200 training episodes)
Episode success in replay metadata: True
Training pairs: 77; raw observations: 78
The preview CSV contains 12 selected rows; the full CSV contains every training pair.
Both CSVs pair observation obs[t] with expert action[t] from the same step.
The full CSV is kept locally under outputs/ and is ignored by Git.
In the full CSV, the 42 obs_00..obs_41 columns are raw state features in model order.
Its 42 model_input_00..model_input_41 columns are (obs - checkpoint mean) / checkpoint std.
The preview CSV shows selected joint, gripper, TCP, cube, and goal values.
Feature ranges: 00-08 joint/finger positions, 09-17 joint/finger velocities,
18 grasp flag, 19-25 TCP pose, 26-28 goal XYZ, 29-35 cube pose,
36-38 TCP-to-cube XYZ, 39-41 cube-to-goal XYZ.
The four expert_action_* columns are the supervised labels in [-1,1], not measured joint motion.
Action order is end-effector delta X/Y/Z followed by gripper command; +1 opens, -1 closes.
Joint 1..7 positions are radians in obs_; finger positions are metres;
joint_*_deg and gripper_opening_mm are derived display columns, not additional model inputs.
step_success is a replay outcome flag, not a model input or action label.
TCP/cube pose quaternions are ordered qw,qx,qy,qz. XYZ coordinates are world metres.
The final obs after the last action has no paired action and is omitted from the CSVs.
The stored grasp flag is 1 at step 0 and 0 at step 1 in this episode;
these raw values are preserved even though they appear inconsistent with the poses.
