# Panda Lab — Franka Panda Simulator

A small, mouse-controlled 3D kinematic preview of a Franka Panda arm. It runs as a static browser app and has no build step.

## Run

Open `index.html` in a modern browser, or serve this directory over HTTP (for example, `python -m http.server 8000`) and visit `http://localhost:8000`.

Three.js is loaded from jsDelivr, so an internet connection is needed when opening the app.

## Controls

- Drag a joint left or right on the robot to rotate it.
- Drag either gripper finger sideways to change its opening; click a finger to toggle open or closed.
- Select **Reset pose** to return to the starting configuration.

The camera stays fixed. The on-screen panel only reports joint angles and tool position; it does not control the robot. Joint limits and the kinematic chain are defined in `app.js`, making that file the main extension point for adding training tasks later.
