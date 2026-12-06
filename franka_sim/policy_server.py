"""Serve live PickCube state and BC checkpoints to the Three.js policy viewer.

Run this on the login node. ManiSkill computes the physics and policy actions;
the browser renders the robot and cube from the resulting poses.
"""

import argparse
import json
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "pickcube_behavior_cloning"
sys.path.insert(0, str(PROJECT))

from dataset import CONTROL, OBS_MODE, create_env, vector  # noqa: E402
from model import BehaviorCloningMLP  # noqa: E402


def scalar(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return float(np.asarray(value).reshape(-1)[0])


def point(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return [round(float(x), 4) for x in np.asarray(value).reshape(-1)[:3]]


def pose_data(pose):
    quaternion = pose.q.detach().cpu().numpy() if isinstance(pose.q, torch.Tensor) else np.asarray(pose.q)
    return {"p": point(pose.p), "q": [round(float(x), 5) for x in quaternion.reshape(-1)[:4]]}


def available_checkpoints():
    outputs = PROJECT / "outputs"
    found = {}
    for checkpoint in sorted(outputs.glob("demos_*_seed_*/checkpoints/best.pt")):
        run = checkpoint.parents[1].name
        demos, seed = run.removeprefix("demos_").split("_seed_")
        label = f"{demos} demos · seed {seed}"
        if run == "demos_200_seed_44":
            label = "Behavior Cloning · 2/100 success"
        found[run] = (label, checkpoint)
    return {key: value for key, value in found.items() if value[1].is_file()}


class Simulation:
    def __init__(self):
        self.lock = threading.RLock()
        self.checkpoints = available_checkpoints()
        if not self.checkpoints:
            raise FileNotFoundError(f"No policy checkpoints found in {PROJECT / 'outputs'}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.checkpoint_id = "demos_200_seed_44" if "demos_200_seed_44" in self.checkpoints else next(iter(self.checkpoints))
        self.model = None
        self.ck = None
        self.env = create_env(render_mode=None, max_episode_steps=120)
        self.running = False
        self.done = False
        self.success = False
        self.grasped = False
        self.steps = 0
        self.seed = 42
        self.error = None
        self.obs = None
        self._load_model(self.checkpoint_id)
        self.reset(self.seed, self.checkpoint_id, None)
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    def _load_model(self, checkpoint_id):
        if checkpoint_id not in self.checkpoints:
            raise ValueError("Unknown checkpoint")
        ck = torch.load(self.checkpoints[checkpoint_id][1], map_location="cpu", weights_only=False)
        if ck.get("obs_mode") != OBS_MODE or ck.get("control_mode") != CONTROL:
            raise ValueError("Checkpoint observation or control mode differs from this environment")
        model = BehaviorCloningMLP(ck["obs_dim"], ck["action_dim"], ck["hidden_dim"], ck["bounded"])
        model.load_state_dict(ck["model"])
        self.model = model.to(self.device).eval()
        self.ck = ck
        self.checkpoint_id = checkpoint_id

    @staticmethod
    def validate_goal(goal):
        if not isinstance(goal, dict):
            raise ValueError("Goal must have x, y and z coordinates")
        try:
            x, y, z = (float(goal[name]) for name in ("x", "y", "z"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Goal must have numeric x, y and z coordinates") from exc
        if not all(np.isfinite((x, y, z))):
            raise ValueError("Goal coordinates must be finite")
        if not (-0.25 <= x <= 0.25 and -0.25 <= y <= 0.25 and 0.02 <= z <= 0.45):
            raise ValueError("Goal must be within x,y = ±0.25 m and z = 0.02–0.45 m")
        return (x, y, z)

    def _set_goal(self, goal):
        from mani_skill.utils.structs.pose import Pose

        xyz = torch.tensor([goal], dtype=torch.float32, device=self.env.unwrapped.device)
        self.env.unwrapped.goal_site.set_pose(Pose.create_from_pq(xyz))
        # The target is part of the 42-value state; refresh it immediately.
        self.obs = self.env.unwrapped.get_obs()

    def reset(self, seed, checkpoint_id, goal):
        try:
            seed = int(seed)
        except (TypeError, ValueError) as exc:
            raise ValueError("Seed must be an integer") from exc
        if not 0 <= seed < 2**31:
            raise ValueError("Seed must be between 0 and 2^31-1")
        if goal is not None:
            goal = self.validate_goal(goal)
        with self.lock:
            self.running = False
            if checkpoint_id != self.checkpoint_id:
                self._load_model(checkpoint_id)
            self.seed = seed
            # Rebuild the PhysX scene so repeated runs of a seed start from the
            # same physics state, including after a custom target was used.
            self.obs, _ = self.env.reset(seed=seed, options={"reconfigure": True})
            if goal is not None:
                self._set_goal(goal)
            self.steps = 0
            self.done = False
            self.success = False
            self.grasped = False
            self.error = None
            return self.status()

    def set_goal(self, goal):
        goal = self.validate_goal(goal)
        with self.lock:
            self._set_goal(goal)
            return self.status()

    def step(self):
        with self.lock:
            if self.done:
                raise ValueError("Episode ended; reset to try another target or seed")
            state = (vector(self.obs) - self.ck["mean"]) / self.ck["std"]
            with torch.inference_mode():
                action = self.model(torch.from_numpy(state).float().to(self.device)).cpu().numpy()
            self.obs, _, terminated, truncated, info = self.env.step(action)
            self.steps += 1
            self.success = bool(scalar(info["success"]))
            self.grasped = self.grasped or bool(scalar(info["is_grasped"]))
            self.done = bool(scalar(terminated) or scalar(truncated))
            if self.done:
                self.running = False
            return self.status()

    def set_running(self, running):
        with self.lock:
            if running and self.done:
                raise ValueError("Episode ended; reset before starting again")
            self.running = bool(running)
            return self.status()

    def status(self):
        with self.lock:
            task = self.env.unwrapped
            cube = point(task.cube.pose.p)
            goal = point(task.goal_site.pose.p)
            tcp = point(task.agent.tcp_pose.p)
            qpos = task.agent.robot.get_qpos().detach().cpu().numpy().reshape(-1)
            wanted = {f"panda_link{i}" for i in range(8)} | {"panda_hand", "panda_leftfinger", "panda_rightfinger"}
            links = {link.name: pose_data(link.pose) for link in task.agent.robot.get_links() if link.name in wanted}
            distance = round(float(np.linalg.norm(np.subtract(cube, goal))), 4)
            return {
                "running": self.running, "done": self.done, "success": self.success,
                "grasped_once": self.grasped, "steps": self.steps,
                "max_steps": 120, "seed": self.seed,
                "checkpoint": self.checkpoint_id, "cube": cube, "goal": goal,
                "tcp": tcp, "distance": distance,
                "qpos": [round(float(x), 5) for x in qpos[:9]],
                "links": links, "cube_pose": pose_data(task.cube.pose),
                "outside_training_range": abs(goal[0]) > 0.1 or abs(goal[1]) > 0.1 or not 0.02 <= goal[2] <= 0.32,
                "error": self.error,
            }

    def _loop(self):
        while True:
            with self.lock:
                running = self.running
            if not running:
                time.sleep(0.05)
                continue
            started = time.monotonic()
            try:
                self.step()
            except Exception as exc:
                with self.lock:
                    self.running = False
                    self.error = str(exc)
                print("Simulation error:", exc, flush=True)
            time.sleep(max(0, 1 / 12 - (time.monotonic() - started)))


class Handler(SimpleHTTPRequestHandler):
    simulation = None
    policy_unavailable = "No policy checkpoint installed. Train the PickCube model to enable the policy viewer."

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(HERE), **kwargs)

    def log_message(self, format, *args):
        if not self.path.startswith("/api/"):
            super().log_message(format, *args)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, max-age=0")
        super().end_headers()

    def send_data(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, value, status=200):
        self.send_data(json.dumps(value).encode(), "application/json; charset=utf-8", status)

    def do_GET(self):
        parsed = urlsplit(self.path)
        path = parsed.path
        if path == "/api/status":
            if self.simulation is None:
                return self.send_json({"error": self.policy_unavailable}, 503)
            return self.send_json(self.simulation.status())
        if path == "/api/checkpoints":
            checkpoints = self.simulation.checkpoints if self.simulation is not None else {}
            return self.send_json([{"id": key, "label": label} for key, (label, _) in checkpoints.items()])
        if path == "/policy.html" and parsed.query != "v=orbit4":
            self.send_response(302)
            self.send_header("Location", "/policy.html?v=orbit4")
            self.end_headers()
            return
        # Static pages and modules must be refreshed after a viewer update.
        for header in ("If-Modified-Since", "If-None-Match"):
            if header in self.headers:
                del self.headers[header]
        return super().do_GET()

    def do_POST(self):
        path = urlsplit(self.path).path
        if self.simulation is None and path.startswith("/api/"):
            return self.send_json({"error": self.policy_unavailable}, 503)
        size = int(self.headers.get("Content-Length", "0"))
        if size > 4096:
            return self.send_json({"error": "Request too large"}, 413)
        try:
            data = json.loads(self.rfile.read(size) or b"{}")
            if path == "/api/reset":
                result = self.simulation.reset(data.get("seed", 42), data.get("checkpoint", self.simulation.checkpoint_id), data.get("goal"))
            elif path == "/api/goal":
                result = self.simulation.set_goal(data.get("goal"))
            elif path == "/api/start":
                result = self.simulation.set_running(True)
            elif path == "/api/pause":
                result = self.simulation.set_running(False)
            elif path == "/api/step":
                self.simulation.set_running(False)
                result = self.simulation.step()
            else:
                return self.send_json({"error": "Unknown API route"}, 404)
            return self.send_json(result)
        except (ValueError, json.JSONDecodeError) as exc:
            return self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            print("Request error:", exc, flush=True)
            return self.send_json({"error": str(exc)}, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    Handler.simulation = Simulation() if available_checkpoints() else None
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    if Handler.simulation is None:
        print("Manual Franka viewer ready; no policy checkpoint is installed.", flush=True)
    else:
        print(f"PickCube policy viewer ready at http://{args.host}:{args.port}/policy.html", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if Handler.simulation is not None:
            Handler.simulation.env.close()


if __name__ == "__main__":
    main()
