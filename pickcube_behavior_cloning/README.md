# PickCube behaviour cloning

`dataset.py` acquires and checks expert trajectories; `model.py` defines the
MLP; `trainer.py` trains and evaluates it in the simulator;
`export_training_episode.py` exports readable state/action examples.
Generated data and checkpoints live below this directory and are ignored by
Git. The small `results/behavior_cloning/` snapshot contains the retained
200-demo run's measurements, plots, and split IDs.

## Environment

```bash
git clone https://github.com/VamshiKrsna/generative-robot-learning.git
cd generative-robot-learning/pickcube_behavior_cloning
conda create -n pickcube-bc python=3.11 -y
conda activate pickcube-bc
python -m pip install -r requirements.txt
python dataset.py --inspect-env
python model.py
```

The input dimension comes from the installed ManiSkill environment, not from
the example batch in `model.py`. The trainer checks replayed data against the
environment before fitting.

This project was tested with Python 3.11 and the versions in
`requirements.txt`. On the original DGX, the existing `rsch` environment
already has these packages; use it instead of creating a second environment
there. PyTorch must have a build compatible with the GPU and CUDA driver on
the host. The original environment passed a model sanity test, one-epoch
smoke training, closed-loop evaluation, and headless video rendering.

## Demonstrations

```bash
python dataset.py --download
python dataset.py --prepare
python dataset.py --inspect-data
```

The downloaded and replayed HDF5 files stay in the local `data/` folder;
they are not included in Git. The source download is required to retrain the
model or export full training episodes after a fresh clone.

Replay runs CPU physics with two processes. Its metadata is used to reject
unsuccessful converted trajectories. Training and validation split whole
trajectories; all experiment sizes draw from one fixed shuffled training pool.
The installed task's default episode limit is 50 steps, but 996/1000 replayed
expert demonstrations are longer than 50 steps (maximum 103). Closed-loop
evaluation therefore uses a 120-step limit, recorded in new checkpoints and
run configuration. Observation and action modes remain identical to replay.

## Slurm

Run these from the project directory with the conda environment active. These
commands use this cluster's `student` account and matching QoS. They
request four CPUs, 16 GB RAM and one A100. On this cluster SAPIEN needs a GPU
allocation during replay even though physics uses `physx_cpu`.

```bash
PY="$(command -v python)"
sbatch -A student --qos longq -p longq --gres=gpu:a100:1 -c 4 --mem=16G -t 04:00:00 \
  --job-name=pickcube-data --output=pickcube-data-%j.log \
  --wrap="cd $PWD && $PY dataset.py --inspect-env && $PY dataset.py --download && $PY dataset.py --prepare && $PY dataset.py --inspect-data"

# After the data job succeeds:
sbatch -A student --qos shortq -p shortq --gres=gpu:a100:1 -c 4 --mem=16G -t 00:10:00 \
  --job-name=pickcube-smoke --output=pickcube-smoke-%j.log \
  --wrap="cd $PWD && $PY trainer.py --mode smoke-test"

# After the smoke test succeeds; reproduce the retained run:
sbatch -A student --qos longq -p longq --gres=gpu:a100:1 -c 4 --mem=16G -t 04:00:00 \
  --job-name=pickcube-200 --output=pickcube-200-%j.log \
  --wrap="cd $PWD && $PY trainer.py --mode experiment --demo-counts 200 --seeds 44"

sbatch -A student --qos longq -p longq --gres=gpu:a100:1 -c 4 --mem=16G -t 04:00:00 \
  --job-name=pickcube-eval --output=pickcube-eval-%j.log \
  --wrap="cd $PWD && $PY trainer.py --mode eval --checkpoint outputs/demos_200_seed_44/checkpoints/best.pt --eval-episodes 100"
```

Add `--record-video` to the evaluation command to save the first successful
and unsuccessful rendered rollouts that occur. A success video can only be
saved if a policy succeeds. The retained model and its metrics live in
`outputs/demos_200_seed_44/`. Evaluation writes new metrics and videos there,
with the random baseline in its own subdirectory. The evaluation seeds are
`100000` through `100099` for a 100-episode run, with a 120-step horizon and
`PickCube-v1`/`state`/`pd_ee_delta_pos`/`physx_cpu` configuration.
`outputs/` and its checkpoint are local artifacts, so a fresh clone must run
the training command above before it can evaluate the model or use the live
Franka viewer. The measured results are preserved in `results/behavior_cloning/`.

## Verified results

The official bundle yielded 1000/1000 successful replayed trajectories with
42-state/4-action pairs. The MLP has 77,828 parameters. The retained model
used 200 training demonstrations (15,574 state/action pairs), with 200 separate
validation demonstrations. Its lowest validation MSE was 0.00073036 at epoch
70 of a 100-epoch run. It succeeded in 2/100 closed-loop evaluation episodes
with a 120-step horizon. Low action-prediction error did not translate into
reliable task success. `results/behavior_cloning/` contains per-episode
evaluation results, the exact train/validation episode IDs, three plots, and
a small example CSV from one training episode. The full example CSV remains
local under `outputs/data_samples/`.

The data flow is: official motion-planning HDF5 and JSON -> ManiSkill replay
in `state` observations and `pd_ee_delta_pos` actions -> successful trajectory
filter -> aligned `(obs[t], action[t])` pairs -> training-only normalization ->
MLP -> closed-loop simulator rollouts. Validation actions are used for loss
and plots only; evaluation uses the current simulator observation.
