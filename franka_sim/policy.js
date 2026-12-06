import {createPolicyScene} from './policy_scene.js?v=orbit4';

const $ = id => document.getElementById(id);
const checkpoint = $('checkpoint');
const seed = $('seed');
const xInput = $('goalX');
const yInput = $('goalY');
const zInput = $('goalZ');
const heightInput = $('goalHeight');
const robotScene = createPolicyScene($('policyViewport'), {
  onPlace: placeInScene,
  onHeightPreview: height => {
    zInput.value = height.toFixed(3);
    heightInput.value = height;
    $('goalHeightValue').textContent = `${height.toFixed(3)} m`;
    updateRangeWarning();
  },
  onMessage: message
});
let connected = false;
let polling = false;
let lastGoalKey = null;
let lastEpisodeKey = null;

function message(text) {
  const box = $('message');
  box.textContent = text;
  box.classList.add('show');
  clearTimeout(message.timer);
  message.timer = setTimeout(() => box.classList.remove('show'), 4500);
}

async function request(path, data) {
  const options = data === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
  };
  const response = await fetch(path, options);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || `HTTP ${response.status}`);
  return value;
}

function enteredGoal() {
  if ([xInput, yInput, zInput].some(input => input.value.trim() === '')) {
    throw new Error('Enter X, Y and Z coordinates.');
  }
  const goal = {x: Number(xInput.value), y: Number(yInput.value), z: Number(zInput.value)};
  if (!Object.values(goal).every(Number.isFinite)) throw new Error('Enter valid X, Y and Z coordinates.');
  return goal;
}

function updateRangeWarning() {
  const x = Number(xInput.value), y = Number(yInput.value), z = Number(zInput.value);
  $('rangeWarning').hidden = !(Math.abs(x) > .1 || Math.abs(y) > .1 || z > .32 || z < .02);
}

function syncGoal(goal) {
  xInput.value = goal[0].toFixed(3);
  yInput.value = goal[1].toFixed(3);
  zInput.value = goal[2].toFixed(3);
  heightInput.value = goal[2];
  $('goalHeightValue').textContent = `${goal[2].toFixed(3)} m`;
  updateRangeWarning();
}

function update(status, syncInputs = false) {
  robotScene.update(status);
  $('framePlaceholder').style.display = 'none';
  const episodeKey = `${status.seed}:${status.checkpoint}`;
  const goalKey = status.goal.join(',');
  if (!syncInputs && lastGoalKey !== null && goalKey !== lastGoalKey) robotScene.clearPreview();
  if (syncInputs || episodeKey !== lastEpisodeKey) {
    seed.value = status.seed;
    checkpoint.value = status.checkpoint;
  }
  if (syncInputs || goalKey !== lastGoalKey) {
    syncGoal(status.goal);
  }
  lastEpisodeKey = episodeKey;
  lastGoalKey = goalKey;
  $('stepStat').textContent = `${status.steps} / ${status.max_steps}`;
  $('graspStat').textContent = status.grasped_once ? 'YES' : 'NO';
  $('distanceStat').textContent = `${status.distance.toFixed(3)} m`;
  $('successStat').textContent = status.success ? 'YES' : 'NO';
  $('successStat').classList.toggle('yes', status.success);
  $('graspStat').classList.toggle('yes', status.grasped_once);
  $('runState').textContent = status.error ? `ERROR: ${status.error}` : status.success ? 'TARGET REACHED' : status.done ? 'EPISODE ENDED' : status.running ? 'POLICY RUNNING' : 'PAUSED';
  $('frameLabel').textContent = `STEP ${status.steps} · SEED ${status.seed}`;
  $('playButton').disabled = status.running || status.done;
  $('stepButton').disabled = status.running || status.done;
  $('pauseButton').disabled = !status.running;
}

async function safe(action) {
  try { await action(); } catch (error) { message(error.message); }
}

async function reset(withCustomGoal) {
  const data = {seed: Number(seed.value), checkpoint: checkpoint.value};
  if (withCustomGoal) data.goal = enteredGoal();
  const status = await request('/api/reset', data);
  robotScene.snap();
  robotScene.clearPreview();
  update(status, true);
}

async function placeInScene(goal) {
  update(await request('/api/goal', {goal}), true);
}

async function applyGoal() {
  const goal = enteredGoal();
  update(await request('/api/goal', {goal}), true);
  robotScene.clearPreview();
}

[xInput, yInput].forEach(input => input.addEventListener('input', updateRangeWarning));
zInput.addEventListener('input', () => {
  updateRangeWarning();
  const height = Number(zInput.value);
  if (zInput.value.trim() !== '' && Number.isFinite(height)) {
    heightInput.value = height;
    $('goalHeightValue').textContent = `${height.toFixed(3)} m`;
    robotScene.previewHeight(height);
  }
});
heightInput.addEventListener('input', () => {
  const height = Number(heightInput.value);
  zInput.value = height.toFixed(3);
  $('goalHeightValue').textContent = `${height.toFixed(3)} m`;
  robotScene.previewHeight(height);
  updateRangeWarning();
});
heightInput.addEventListener('change', () => safe(async () => {
  try { await applyGoal(); } finally { robotScene.clearPreview(); }
}));
$('resetViewButton').addEventListener('click', () => robotScene.resetView());
$('playButton').addEventListener('click', () => safe(async () => update(await request('/api/start', {}))));
$('pauseButton').addEventListener('click', () => safe(async () => update(await request('/api/pause', {}))));
$('stepButton').addEventListener('click', () => safe(async () => update(await request('/api/step', {}))));
$('applyGoalButton').addEventListener('click', () => safe(applyGoal));
$('resetButton').addEventListener('click', () => safe(() => reset(true)));
$('seedGoalButton').addEventListener('click', () => safe(() => reset(false)));

async function poll() {
  if (polling) return;
  polling = true;
  try {
    update(await request('/api/status'), !connected);
    connected = true;
  } catch (error) {
    if (connected) message(`Connection lost: ${error.message}`);
    connected = false;
    $('runState').textContent = 'DISCONNECTED';
  } finally { polling = false; }
}

async function initialize() {
  try {
    const [checkpoints, status] = await Promise.all([request('/api/checkpoints'), request('/api/status')]);
    for (const option of checkpoints) {
      const el = document.createElement('option');
      el.value = option.id;
      el.textContent = option.label;
      checkpoint.appendChild(el);
    }
    update(status, true);
    connected = true;
  } catch (error) {
    if (error.message.startsWith('No policy checkpoint installed')) {
      $('runState').textContent = 'NO POLICY INSTALLED';
      $('framePlaceholder').textContent = error.message;
      for (const id of ['playButton', 'stepButton', 'pauseButton', 'resetButton', 'seedGoalButton', 'applyGoalButton']) {
        $(id).disabled = true;
      }
      return;
    }
    message(`Cannot reach the policy server: ${error.message}`);
    $('runState').textContent = 'SERVER UNAVAILABLE';
  }
  setInterval(poll, 125);
}

initialize();
