# Panda Lab — Franka Panda viewer

This directory has two browser pages:

- `/` or `/index.html` is a manual Three.js Franka preview. Drag the joints or gripper fingers and inspect the pose readouts. It needs no model or simulator.
- `/policy.html` draws live ManiSkill PickCube motion on the same Three.js robot. Rotate or zoom the view, choose a seed and target, then run, pause, step, or reset the policy. ManiSkill supplies the physics and task state; the page does not play a video.

The Three.js 0.161.0 module and its MIT license are in `vendor/`. The manual robot is a kinematic preview. The policy uses 42 state values to predict four actions; it does not use camera images.

## Manual page after a fresh clone

From the cloned repository:

```bash
cd generative-robot-learning/franka_sim
python -m http.server 8765 --bind 127.0.0.1
```

Open `http://127.0.0.1:8765/`. This static server needs only Python. The policy page requires the server below.

## Live policy page

Install the dependencies from [PickCube behavior cloning](../pickcube_behavior_cloning/README.md), then start this server from `franka_sim/`:

```bash
python policy_server.py --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765/policy.html`. The model checkpoint is intentionally excluded from Git. To enable the live policy after a fresh clone, download and replay the demonstrations, then train the 200-demo seed-44 run as described in the PickCube README. The checkpoint belongs at `../pickcube_behavior_cloning/outputs/demos_200_seed_44/checkpoints/best.pt`. Without a checkpoint, the server still serves the manual page and the policy page explains that no model is installed.

The viewer labels the retained model **Behavior Cloning · 2/100 success**. Its measured success was 2/100 evaluation episodes. Custom goal coordinates are accepted for `x,y = [-0.25,0.25] m` and `z = [0.02,0.45] m`; these bounds do not guarantee reachability or policy success. The demonstrations covered approximately `x,y = [-0.1,0.1] m` and `z = [0.02,0.32] m`.

## Access from another machine

On a login node reachable on the local network, run the policy server with `--host 0.0.0.0` and open `http://<login-node-ip>:8765/policy.html` on the other machine. This uses the login node; it needs no display or Slurm job. Run it inside `tmux` if it should remain available after disconnecting.

If direct access is unavailable, keep `--host 127.0.0.1` and forward the port with VS Code Remote-SSH or from the other machine:

```bash
ssh -N -L 8765:127.0.0.1:8765 <user>@<login-host>
```

Then open `http://127.0.0.1:8765/policy.html` locally. The same ManiSkill `PickCube-v1` environment remains available for future models using matching observation and action modes; new policy architectures need their own model loader.
