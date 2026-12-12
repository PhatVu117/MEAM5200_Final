# MEAM 5200 Final Project – Pick and Place (Team 15)

Franka Panda pick-and-place for the MEAM 5200 final challenge, in simulation (Gazebo) and on the lab robot.

## Strategy

1. **Static blocks first** (guaranteed points). The 3 static cubes go on a cube tower. The static rectangle lies flat on a second stack next to it.
2. **Turntable cubes next.** Each one is stacked on top of the rectangle.
3. **A decision loop** picks the next job (static block, turntable block, or watching the turntable) based on the time left.

## Files

| File | What it does |
|---|---|
| `final_rect_simple.py` | Main program: strategy, decision loop, grasp and place planning |
| `pnp.py` | Robot interface: arm moves, gripper, camera, block geometry |
| `kin.py` | Forward and inverse kinematics (used by the other files) |
| `height_test.py` | Measures the platform height offset on the real robot before a match |
| `warm.py` | Optional: pre-compiles the IK code once per computer so the match starts faster |

Put all files in `meam520_ws/src/meam520_labs/labs/final/`.

Robot commands used: `safe_move_to_position`, `safe_move_to_touch`, `open_gripper`, `close_gripper`. Everything else only reads the robot state.

## Requirements

- The course ROS workspace (`meam520_labs`) with `core.interfaces`
- Python 3 with `numpy` and `numba`

## How to run

Start the simulation or the robot with your team colour first:

```bash
roslaunch meam520_labs final.launch team:=blue    # or team:=red
```

### Simulation

```bash
python final_rect_simple.py
```

The turntable stage is always on in simulation.

### Real robot

1. Pre-compile the IK code (optional, once per computer):
   ```bash
   python warm.py
   ```
2. Measure the platform height. Set up the blocks, keep the goal platform empty, then run:
   ```bash
   FINGER=0.0091 python height_test.py
   ```
   Write down the `Z_OFFSET` it prints, then put the tapped cube back.
3. Run a static-only match first:
   ```bash
   Z_OFFSET=<value> python final_rect_simple.py
   ```
4. Run the full match (static and turntable):
   ```bash
   Z_OFFSET=<value> FULL=1 python final_rect_simple.py
   ```

Every program waits for ENTER before it starts, as the handout requires.

## Settings (environment variables)

| Setting | Default | Meaning |
|---|---|---|
| `FULL` | `0` | Real robot: `FULL=1` also does the turntable |
| `MATCH` | `300` | Match length in seconds (`MATCH=180` for 3 minutes) |
| `Z_OFFSET` | `0` | Platform height correction in metres, from `height_test.py` |
| `CAM_DX` | `0` | Shifts static grasps toward the camera side of the hand (m), if the fingers grip cubes off-centre |
| `XC` | `0` | Turntable: close the fingers when the block has moved this far (m) past the grasp point |
| `DYN_TILTS` | `0,0.35` | Hand tilts (rad) allowed for turntable grasps (0° and 20°) |
| `TOWER_X`, `TOWER_Y`, `RECT_X`, `RECT_Y` | | Stack positions, written for the blue team and mirrored for red |

Example:

```bash
Z_OFFSET=0.010 CAM_DX=0.005 FULL=1 MATCH=180 python final_rect_simple.py
```

## Logs

Everything printed is also saved to `logs/final_<team>_<date>.log`. Send that file along when you report a problem.

## Known issue

On the real robot, after `close_gripper()` closes on a block, the gripper sometimes does not respond to `open_gripper()`. The log shows `close_gripper() called` and whether and when it returned. Keep a hand on the stop button during hardware runs.
