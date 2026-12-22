# DO Engine — Universal Robotics Control Brain

A pure-Python, cross-embodiment Vision-Language-Action (VLA) control engine. DO enables robotics manufacturers and warehouse operators to control **6-DoF robotic arms, mobile rovers, and humanoids** using natural language and monocular 3D vision through a single unified SDK.

## The Problem & Market Opportunity
Over 2,300+ companies worldwide manufacture robot hardware (arms, AMRs, humanoids), yet most lack the AI software team to build a universal, safe control brain. Currently, warehouses must program each robot type separately. **DO acts as the "Android for Robotics"**—providing a hardware-agnostic brain with built-in industrial safety (CRC-16 Serial, UDP Watchdog TTL, Software E-Stop).

## Business Model (Open-Core)
- **DO Core SDK (Apache-2.0 Open-Source):** Free for developers and hardware manufacturers to integrate and test (`from do_engine import DOEngine`).
- **DO Enterprise Cloud (Commercial SaaS):** Monthly per-robot subscription for warehouse fleet orchestration, LiDAR/depth obstacle avoidance, and multi-robot swarm learning.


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
- There is no collision or obstacle avoidance. The arm standoff limits the reach target, not every point on the path.
- Replace the joint limits, link lengths, zero offsets and sign conventions in `MODELS` and `DOEmbodimentAdapter` with your robot's values. The defaults are generic and not a calibrated UR5 or Kuka model.
- Monocular depth assumes a 15 cm face width, so it is approximate. A face in a photo or on a screen also counts.
- With `GROQ_API_KEY` set, your goal text and target coordinates are sent to Groq. Camera images are not.
### Visual Simulator (3-Robot Live Preview)

No external libraries (`pygame` or `matplotlib`) are required—`visualizer.py` uses Python's built-in `tkinter` UI to render the humanoid, 6-DoF arm, and rover in real time via UDP (`127.0.0.1:9090`).

1. Open a terminal and start the visual simulator:
   ```bash
   python visualizer.py 
   
   python do_engine.py --live --assume-home --simulate-target --goal "dance"

## Before production use

Test against your simulator or a bench rig, add encoder feedback in the loop, and authenticate or isolate the UDP network. Python is not real-time, so keep servo loops on the robot controller.
