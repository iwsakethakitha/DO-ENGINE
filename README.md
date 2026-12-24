# DO Engine

A pure-Python, single-file, cross-embodiment robot control engine. Type a goal, and DO turns it into limited motor commands for a humanoid, a 6-DoF arm and a differential-drive rover.

```
camera -> DOVisionPerception -> DOCognitiveVLA -> DOEmbodimentAdapter -> DOHardwareTransport
          face/motion, xyz      picks a skill     trajectories + limits   UDP + serial
```

**Scope.** DO is a modular vision + LLM + kinematics stack, not a trained end-to-end VLA policy like GR00T or π0. The LLM only chooses a skill and its speed, amplitude and duration. It never writes joint values.

## Install

Python 3.9+. Copy `do_engine.py` into your project. The core uses only the standard library.

```bash
pip install "opencv-python<5" pyserial   # optional: camera and serial
```

OpenCV 5 moved the Haar face detector out of the main package. With it, DO falls back to motion detection only.

## Quick start

```bash
python do_engine.py --goal "wave hello"                  # dry-run, sends nothing
python do_engine.py --simulate-target --goal "follow me" # no camera needed
python do_engine.py --offline --duration 10              # never call the network
### 3-Robot Live Visual Demo (`visualizer.py`)
Run the warehouse pick-and-place and obstacle avoidance demo with zero external dependencies:
1. Terminal 1: `python visualizer.py`
2. Terminal 2: `python do_engine.py --demo`

```

While it runs, type a goal and press Enter. `estop`, `reset` and `quit` are also commands. Use a terminal at least 80×22.

### Groq planner

```bash
export GROQ_API_KEY=...                    # Windows PowerShell: $env:GROQ_API_KEY="..."
export DO_GROQ_MODEL=openai/gpt-oss-120b   # optional, this is the default
```

Groq shut down `llama-3.3-70b-versatile` for free and developer tiers on August 16, 2026. If your enterprise contract still serves it, set `DO_GROQ_MODEL=llama-3.3-70b-versatile`.

Without a key, or if a request fails, a deterministic keyword planner takes over. Stop and negation phrases ("stop", "don't", "freeze") are always handled locally. The offline planner is English only, and unknown goals mean `stop`.

## SDK

```python
from do_engine import DOEngine

with DOEngine(robots=["arm_6dof"]) as engine:
    engine.set_goal("reach out slowly", block=True)
    engine.run(duration_s=5)          # or call engine.step() at 20 Hz yourself
```

On real hardware, load encoder angles **before** the first command:

```python
from do_engine import DOEngine, DOHardwareTransport

transport = DOHardwareTransport(dry_run=False, udp_host="192.168.1.50")
engine = DOEngine(robots=["arm_6dof"], transport=transport)
engine.adapter.sync_state("arm_6dof", read_my_encoders())  # your driver, radians
with engine:
    engine.set_goal("wave", block=True)
    engine.run(duration_s=5)
```

## Skills

| Skill | Humanoid | 6-DoF arm | Rover |
|---|---|---|---|
| walk / walk_back | open-loop gait | holds home | drives |
| wave | right arm | wrist motion | yaw wiggle |
| dance | full body | base and wrist | spins |
| jump | crouch-extend | holds home | stays still |
| reach | right arm, targets beyond 1 m | planar IK with 0.45 m standoff | approaches to 1 m |
| follow | walks if target is ahead | tracks with standoff | turns and keeps 1 m |
| balance | static crouch | holds home | stays still |
| stop | holds pose | holds pose | ramps wheels to zero |
| pick_and_place | approaches & signals load | 4-stage warehouse box sorting | drives & halts at standoff |


Motions expire after their duration (5 s by default, at most 30 s).

## Wire protocol

`--live` enables transmission, to UDP `127.0.0.1:9090` by default. Serial is used only if you pass `--serial-port` (921600 baud).

```bash
python do_engine.py --live --robots wheeled_rover --serial-port /dev/ttyUSB0
python do_engine.py --live --robots arm_6dof --assume-home
```

**UDP:** one JSON datagram per robot per tick.

```json
{"v":1,"seq":42,"robot":"wheeled_rover","estop":false,"ttl_ms":200,
 "motors":[{"joint":"left_wheel","angle_rad":1.2,"velocity_rad_s":3.0,"torque_nm":0.15}]}
```

**Serial:** one ASCII line per robot, with a CRC-16/CCITT-FALSE over the bytes between `$` and `*`.

```
$DO,seq,robot,estop,ttl_ms,n,angle1,vel1,torque1,...,angleN,velN,torqueN*CRC\n
```

Joint order is the order in `do_engine.MODELS`. `torque_nm` is a rough feed-forward estimate without gravity compensation. Do not use it as your only torque command.

## Safety: read before connecting motors

DO is **not** a certified safety system.

- Fit a hardware E-stop. The `estop` command is software only.
- Firmware **must** stop the motors when no valid packet arrives within `ttl_ms`, and must enforce its own position, velocity and torque limits.
- The humanoid motions have **no balance feedback**. Run them only on a supported or tethered robot.
- Real-Time Obstacle Avoidance (`DOObstacleGuard`):** Dynamically detects obstacles within `0.60m`, steering rovers/humanoids around hazards or clamping arm velocity safely.

- Replace the joint limits, link lengths, zero offsets and sign conventions in `MODELS` and `DOEmbodimentAdapter` with your robot's values. The defaults are generic and not a calibrated UR5 or Kuka model.
- Monocular depth assumes a 15 cm face width, so it is approximate. A face in a photo or on a screen also counts.
- With `GROQ_API_KEY` set, your goal text and target coordinates are sent to Groq. Camera images are not.

## Before production use

Test against your simulator or a bench rig, add encoder feedback in the loop, and authenticate or isolate the UDP network. Python is not real-time, so keep servo loops on the robot controller. Add a license file before publishing.
