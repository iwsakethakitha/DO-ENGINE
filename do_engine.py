#!/usr/bin/env python3
"""DO 2.0 (Warehouse & Safety Edition): cross-embodiment robot control engine.

    from do_engine import DOEngine
    with DOEngine() as engine:                  # dry-run: nothing is transmitted
        engine.set_goal("wave hello", block=True)
        packets = engine.step()

Pipeline: camera -> perception -> planner (LLM picks a bounded skill) ->
deterministic trajectory generator + safety limits -> UDP / serial.

The LLM never writes joint values. This is not a trained end-to-end VLA policy,
and it is not a certified safety system: real robots need a hardware E-stop,
a low-level controller with its own limits, and (bipeds) a balance controller.

Core engine needs only the standard library. OpenCV and pyserial are optional.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

__version__ = "2.0.0"
__all__ = [
    "DOEngine", "DOVisionPerception", "DOCognitiveVLA", "DOEmbodimentAdapter",
    "DOHardwareTransport", "DOObstacleGuard", "Perception", "Action", "MotorCommand", "SKILLS",
]

SKILLS = ("walk", "walk_back", "wave", "dance", "jump", "reach", "follow",
          "balance", "pick_and_place", "stop")
ROBOTS = ("humanoid", "arm_6dof", "wheeled_rover")
AVOIDING = "OBSTACLE_AVOIDANCE_ACTIVE"
LOAD_READY = "LOAD_TRANSFER_READY"
_LOG = logging.getLogger("do_engine")


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _finite(value, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


@dataclass(frozen=True)
class Perception:
    """Target in the robot base frame: x forward, y left, z up (metres)."""
    target: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    detected: bool = False
    kind: str = "none"              # face | motion | none
    depth_reliable: bool = False    # True only when derived from a face size
    source: str = "fallback"        # camera | simulated | fallback
    timestamp: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class Action:
    skill: str = "stop"
    speed: float = 0.5              # 0.1 .. 1.0
    amplitude: float = 0.5          # 0.1 .. 1.0
    duration_s: float = 5.0         # motion expires into "stop"
    reasoning: str = "idle"
    source: str = "offline"         # offline | groq | safety

    @staticmethod
    def validated(data: dict, source: str) -> "Action":
        """Build an Action from untrusted data; unknown skills become stop."""
        skill = str(data.get("skill", "stop")).strip().lower()
        if skill not in SKILLS:
            skill = "stop"
        duration = _clamp(_finite(data.get("duration_s"), 5.0), 0.5, 30.0)
        if skill == "pick_and_place":
            duration = max(duration, 20.0)  # a full cycle needs time
        return Action(
            skill=skill,
            speed=_clamp(_finite(data.get("speed"), 0.5), 0.1, 1.0),
            amplitude=_clamp(_finite(data.get("amplitude"), 0.5), 0.1, 1.0),
            duration_s=duration,
            reasoning=" ".join(str(data.get("reasoning", "")).split())[:160],
            source=source,
        )


@dataclass(frozen=True)
class MotorCommand:
    joint: str
    angle_rad: float
    velocity_rad_s: float
    torque_nm: float    # feed-forward estimate, not a measurement


# ---------------------------------------------------------------------------
# 1. Perception
# ---------------------------------------------------------------------------
class DOVisionPerception:
    """Webcam face/motion detection with monocular 3D estimation.

    Depth uses a pinhole model and an assumed face width, so treat it as
    approximate. Motion-only targets get a placeholder depth and are flagged
    depth_reliable=False. Without a camera, no target is invented unless
    simulate=True.
    """
    FACE_WIDTH_M = 0.15
    MOTION_DEPTH_M = 1.5
    STALE_AFTER_S = 0.5

    def __init__(self, camera_index: int = 0, hfov_deg: float = 62.0,
                 camera_height_m: float = 0.5, simulate: bool = False,
                 enable_camera: bool = True) -> None:
        self.camera_index = camera_index
        self.hfov = math.radians(hfov_deg)
        self.camera_height_m = camera_height_m
        self.simulate = simulate
        self.enable_camera = enable_camera and not simulate
        self.status = "not started"
        self._latest = Perception()
        self._lock = threading.Lock()
        self._running = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap = None
        self._cv2 = None
        self._cascade = None
        self._previous_gray = None
        self._start = time.monotonic()

    def start(self) -> None:
        if self.simulate:
            self.status = "simulated target"
            return
        if not self.enable_camera:
            self.status = "camera disabled"
            return
        if self._thread and self._thread.is_alive():
            return
        try:
            import cv2
        except ImportError:
            self.status = "OpenCV not installed"
            return
        self._cv2 = cv2
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            self.status = f"camera {self.camera_index} unavailable"
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._cap = cap
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            path = os.path.join(cv2.data.haarcascades,
                                "haarcascade_frontalface_default.xml")
            cascade = cv2.CascadeClassifier(path)
            self._cascade = None if cascade.empty() else cascade
        self.status = ("camera: face+motion" if self._cascade is not None
                       else "camera: motion only")
        self._running.set()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def project(self, u: float, v: float, width: int, height: int,
                depth: float) -> Tuple[float, float, float]:
        """Pixel + forward depth -> robot-frame [x, y, z]."""
        focal = (width / 2.0) / math.tan(self.hfov / 2.0)
        y = -(u - width / 2.0) * depth / focal
        z = self.camera_height_m - (v - height / 2.0) * depth / focal
        return (round(depth, 3), round(y, 3), round(z, 3))

    def process_frame(self, frame) -> Perception:
        """Detect the largest face, else the largest moving region."""
        if self._cv2 is None:
            import cv2
            self._cv2 = cv2
        cv2 = self._cv2
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (21, 21), 0)
        previous, self._previous_gray = self._previous_gray, blurred

        if self._cascade is not None:
            faces = self._cascade.detectMultiScale(
                cv2.equalizeHist(gray), 1.15, 5, minSize=(48, 48))
            if len(faces):
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                focal = (width / 2.0) / math.tan(self.hfov / 2.0)
                depth = _clamp(focal * self.FACE_WIDTH_M / float(w), 0.2, 5.0)
                point = self.project(x + w / 2.0, y + h / 2.0,
                                     width, height, depth)
                return Perception(point, True, "face", True, "camera")

        if previous is not None and previous.shape == blurred.shape:
            diff = cv2.absdiff(previous, blurred)
            mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)[1]
            mask = cv2.dilate(mask, None, iterations=2)
            contours = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)[-2]
            if contours:
                largest = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest) > 0.01 * width * height:
                    x, y, w, h = cv2.boundingRect(largest)
                    point = self.project(x + w / 2.0, y + h / 2.0, width,
                                         height, self.MOTION_DEPTH_M)
                    return Perception(point, True, "motion", False, "camera")
        return Perception(source="camera")

    def _capture_loop(self) -> None:
        failures = 0
        while self._running.is_set():
            try:
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    raise RuntimeError("frame read failed")
                result = self.process_frame(frame)
                failures = 0
                with self._lock:
                    self._latest = result
            except Exception as exc:  # camera faults must not kill control
                failures += 1
                if failures >= 30:
                    self.status = f"camera lost: {exc}"
                    break
                time.sleep(0.05)

    def read(self) -> Perception:
        now = time.monotonic()
        if self.simulate:
            t = now - self._start
            point = (round(1.6 + 0.5 * math.sin(0.4 * t), 3),
                     round(0.6 * math.sin(0.7 * t), 3),
                     round(0.45 + 0.1 * math.sin(0.9 * t), 3))
            return Perception(point, True, "face", True, "simulated", now)
        with self._lock:
            latest = self._latest
        if now - latest.timestamp > self.STALE_AFTER_S:
            return Perception(timestamp=now)
        return latest

    def close(self) -> None:
        self._running.clear()
        if self._thread:
            self._thread.join(timeout=2.0)
        # Releasing while read() is blocked can crash some camera backends.
        if self._cap is not None and not (self._thread and self._thread.is_alive()):
            self._cap.release()
            self._cap = None


# ---------------------------------------------------------------------------
# 2. Cognition
# ---------------------------------------------------------------------------
class DOCognitiveVLA:
    """Maps a natural-language goal + perception to a validated Action."""
    URL = "https://api.groq.com/openai/v1/chat/completions"
    DEFAULT_MODEL = "openai/gpt-oss-120b"

    STOP_PATTERN = re.compile(
        r"\b(stop|halt|freeze|abort|e-?stop|don['’]?t|do not|never|cancel|"
        r"stay still|wait)\b", re.I)
    PATTERNS = (
        ("pick_and_place", r"\b(pick(\s+\w+){0,3}?\s+(and|&)\s+place|"
                           r"pick[- ]?up|pick_and_place|palleti[sz]e)\b"),
        ("walk_back", r"\b((walk|go|move|step|drive)\s+back(wards?)?|backwards?|"
                      r"reverse|retreat|back up)\b"),
        ("follow", r"\b(follow|track|chase|come (to|here|with))\b"),
        ("reach", r"\b(reach|grab|touch|point (at|to)|extend)\b"),
        ("wave", r"\b(wave|greet|hello|hi)\b"),
        ("dance", r"\b(dance|boogie|groove)\b"),
        ("jump", r"\b(jump|hop|leap)\b"),
        ("balance", r"\b(balance|stand|stabili[sz]e)\b"),
        ("walk", r"\b(walk|go|move|forward|advance|drive|march)\b"),
    )

    def __init__(self, api_key: Optional[str] = None,
                 model: Optional[str] = None, timeout_s: float = 8.0,
                 offline: bool = False) -> None:
        key = api_key or os.environ.get("GROQ_API_KEY", "")
        self.api_key = "" if offline else key.strip()
        self.model = model or os.environ.get("DO_GROQ_MODEL", self.DEFAULT_MODEL)
        self.timeout_s = timeout_s
        self.last_error = ""

    def is_stop(self, goal: str) -> bool:
        return not goal.strip() or bool(self.STOP_PATTERN.search(goal))

    def plan_offline(self, goal: str) -> Action:
        """Deterministic keyword planner. Unknown goals resolve to stop."""
        if self.is_stop(goal):
            return Action(reasoning="Stop or negation requested.")
        skill = next((name for name, pattern in self.PATTERNS
                      if re.search(pattern, goal, re.I)), "stop")
        speed = 0.5
        if re.search(r"\b(slow|slowly|gently|careful|carefully)\b", goal, re.I):
            speed = 0.25
        elif re.search(r"\b(fast|quick|quickly|run)\b", goal, re.I):
            speed = 0.85
        seconds = re.search(r"(\d+(?:\.\d+)?)\s*(s|sec|secs|seconds?)\b",
                            goal, re.I)
        duration = float(seconds.group(1)) if seconds else (
            {"follow": 15.0, "pick_and_place": 30.0}.get(skill, 5.0))
        reason = (f"Keyword match: {skill}." if skill != "stop"
                  else "Goal not understood; holding still.")
        return Action.validated(
            {"skill": skill, "speed": speed, "duration_s": duration,
             "reasoning": reason}, "offline")

    def _call_groq(self, goal: str, perception: Perception) -> Action:
        system = (
            "You select ONE robot skill. Reply with a JSON object only: "
            '{"skill": one of ' + json.dumps(SKILLS) + ', "speed": 0.1-1.0, '
            '"amplitude": 0.1-1.0, "duration_s": 0.5-30, '
            '"reasoning": "one short sentence"}. '
            "If the request is unclear, unsafe, or could hurt someone, "
            "choose stop. Frame: x forward, y left, z up, metres.")
        observation = {k: v for k, v in asdict(perception).items()
                       if k != "timestamp"}
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(
                    {"goal": goal[:500], "perception": observation})},
            ],
            "temperature": 0,
            "max_completion_tokens": 1024,
            "response_format": {"type": "json_object"},
        }
        if "gpt-oss" in self.model:
            body["reasoning_effort"] = "low"
        request = urllib.request.Request(
            self.URL, data=json.dumps(body).encode(), method="POST",
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json",
                     "User-Agent": f"do-engine/{__version__}"})
        with urllib.request.urlopen(request, timeout=self.timeout_s) as reply:
            payload = json.load(reply)
        data = json.loads(payload["choices"][0]["message"]["content"])
        if not isinstance(data, dict) or data.get("skill") not in SKILLS:
            raise ValueError("model reply did not contain a valid skill")
        return Action.validated(data, "groq")

    def plan(self, goal: str, perception: Perception) -> Action:
        # Stop requests never wait on the network.
        if self.is_stop(goal) or not self.api_key:
            return self.plan_offline(goal)
        try:
            action = self._call_groq(goal, perception)
            self.last_error = ""
            return action
        except urllib.error.HTTPError as exc:
            self.last_error = f"Groq HTTP {exc.code}"
        except Exception as exc:
            self.last_error = f"Groq {type(exc).__name__}"
        return self.plan_offline(goal)


# ---------------------------------------------------------------------------
# Safety layer
# ---------------------------------------------------------------------------
Circle = Tuple[float, float, float]     # x, y, radius (metres)


class DOObstacleGuard:
    """Obstacle bookkeeping for the avoidance layer. NOT a certified safety device.

    Two kinds of input:
      * update(robot, circles): live detections from YOUR depth sensor or
        lidar, in that robot's frame. Call at 2 Hz or faster. Once a robot has
        been fed, a stale or invalid feed counts as blocked.
      * add_static() / simulate: simulated obstacles in the world frame.
    The webcam pipeline adds only faces with a size-based depth estimate (see
    person_near). It cannot see boxes, shelves, forklifts or a turned-away person.
    """
    RANGE_M = 0.60
    STALE_S = 0.5
    HALF_WIDTH_M = 0.30          # robot half width plus margin

    def __init__(self, simulate: bool = False) -> None:
        self.simulate = simulate
        self._static: List[Circle] = []
        self._feeds: Dict[str, Tuple[float, Optional[List[Circle]]]] = {}
        self._start = time.monotonic()

    def restart(self) -> None:
        self._start = time.monotonic()

    @staticmethod
    def _circle(values: Sequence[float]) -> Circle:
        x, y, r = (float(v) for v in values)
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= r < math.inf):
            raise ValueError("obstacle needs finite x, y and radius >= 0")
        return (x, y, r)

    def add_static(self, x: float, y: float, radius: float = 0.15) -> None:
        self._static.append(self._circle((x, y, radius)))

    def update(self, robot: str, circles: Sequence[Sequence[float]]) -> None:
        try:
            clean: Optional[List[Circle]] = [self._circle(c) for c in circles]
        except (TypeError, ValueError):
            clean = None        # bad data: fail safe
        self._feeds[robot] = (time.monotonic(), clean)

    def world(self) -> List[Circle]:
        circles = list(self._static)
        if self.simulate:       # crosses the rover's lane from side to side
            t = time.monotonic() - self._start
            circles.append((1.4, round(0.7 * math.cos(0.45 * t), 3), 0.18))
        return circles

    def observe(self, robot: str, pose: Sequence[float]) -> Tuple[List[Circle], bool]:
        """Return (obstacles in the robot frame, sensor_fault)."""
        px, py, heading = pose
        c, s = math.cos(heading), math.sin(heading)
        seen = [(c * (x - px) + s * (y - py), -s * (x - px) + c * (y - py), r)
                for x, y, r in self.world()]
        fault = False
        if robot in self._feeds:
            stamp, circles = self._feeds[robot]
            fault = circles is None or time.monotonic() - stamp > self.STALE_S
            seen += circles or []
        return seen, fault

    def world_view(self, robot: str, pose: Sequence[float]) -> List[List[float]]:
        """Everything this robot knows about, in world coordinates (for display)."""
        px, py, heading = pose
        c, s = math.cos(heading), math.sin(heading)
        return [[round(px + c * x - s * y, 3), round(py + s * x + c * y, 3), r]
                for x, y, r in self.observe(robot, pose)[0]]

    def near(self, circle: Circle) -> bool:
        return math.hypot(circle[0], circle[1]) - circle[2] <= self.RANGE_M

    def blocker(self, seen: Sequence[Circle], direction: float = 1.0) -> Optional[Circle]:
        """Nearest obstacle in range that lies in the travel corridor."""
        hits = [o for o in seen if self.near(o) and o[0] * direction > 0
                and abs(o[1]) < o[2] + self.HALF_WIDTH_M]
        return min(hits, key=lambda o: math.hypot(o[0], o[1]) - o[2], default=None)

    def person_near(self, p: Perception) -> bool:
        return (p.detected and p.depth_reliable
                and math.hypot(p.target[0], p.target[1]) <= self.RANGE_M)


# ---------------------------------------------------------------------------
# 3. Embodiment adapter
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Joint:
    name: str
    lower: float
    upper: float
    max_velocity: float
    max_torque: float
    home: float = 0.0
    inertia: float = 0.05
    damping: float = 0.5


def _humanoid_joints() -> List[Joint]:
    joints: List[Joint] = []
    for side in ("l", "r"):
        roll = (-0.2, 2.0) if side == "l" else (-2.0, 0.2)
        joints += [
            Joint(f"{side}_shoulder_pitch", -2.8, 2.8, 3.0, 40.0),
            Joint(f"{side}_shoulder_roll", roll[0], roll[1], 3.0, 40.0),
            Joint(f"{side}_elbow", 0.0, 2.3, 3.5, 30.0),
            Joint(f"{side}_hip_pitch", -1.2, 1.2, 3.0, 90.0, inertia=0.4),
            Joint(f"{side}_knee", 0.0, 2.2, 4.0, 120.0, inertia=0.25),
            Joint(f"{side}_ankle_pitch", -0.8, 0.8, 3.0, 50.0),
        ]
    return joints


ARM_HOME = (0.0, -1.57, 1.57, -1.57, -1.57, 0.0)

MODELS: Dict[str, List[Joint]] = {
    "humanoid": _humanoid_joints(),
    "arm_6dof": [
        Joint("shoulder_pan", -3.14, 3.14, 1.5, 150.0, ARM_HOME[0], 0.5),
        Joint("shoulder_lift", -3.0, 0.0, 1.5, 150.0, ARM_HOME[1], 0.5),
        Joint("elbow", -2.8, 2.8, 2.0, 150.0, ARM_HOME[2], 0.3),
        Joint("wrist_1", -3.14, 3.14, 2.5, 28.0, ARM_HOME[3]),
        Joint("wrist_2", -3.14, 3.14, 2.5, 28.0, ARM_HOME[4]),
        Joint("wrist_3", -3.14, 3.14, 2.5, 28.0, ARM_HOME[5]),
    ],
    "wheeled_rover": [
        Joint("left_wheel", -math.inf, math.inf, 8.0, 10.0),
        Joint("right_wheel", -math.inf, math.inf, 8.0, 10.0),
    ],
}


class DOEmbodimentAdapter:
    """Turns an Action into limited joint commands for each morphology.

    Humanoid gaits are open-loop references with no balance feedback. Arm IK is
    a simplified two-link planar solution; calibrate link lengths, zeros and
    signs to your hardware and use vendor IK where accuracy matters.
    """
    WHEEL_RADIUS_M = 0.10
    TRACK_WIDTH_M = 0.50
    WHEEL_ACCEL = 12.0          # rad/s^2
    UPPER_ARM_M = 0.425
    FOREARM_M = 0.392
    SHOULDER_HEIGHT_M = 0.089
    STANDOFF_M = 0.45           # arm never targets closer than this to a person
    FOLLOW_DISTANCE_M = 1.0
    TOOL_LENGTH_M = 0.10        # wrist to gripper tip, tool pointing down
    CLEARANCE_M = 0.18          # hover height above pick and place points
    LOAD_STANDOFF_M = 0.45      # mobile robots stop this far from the box centre
    HUMANOID_SPEED_M_S = 0.25   # assumed walking speed at speed=1.0
    # (stage, point, height offset, gripper on arrival, dwell seconds)
    CYCLE = (("1/4 approach", "pick", CLEARANCE_M, "open", 0.0),
             ("2/4 lower+grasp", "pick", 0.0, "closed", 0.6),
             ("3/4 lift", "pick", CLEARANCE_M, "closed", 0.0),
             ("4/4 place", "place", CLEARANCE_M, "closed", 0.0),
             ("4/4 place", "place", 0.0, "open", 0.6),
             ("4/4 place", "place", CLEARANCE_M, "open", 0.0),
             ("return home", "home", 0.0, "open", 0.0))

    def __init__(self, robots: Sequence[str] = ROBOTS) -> None:
        unknown = set(robots) - set(MODELS)
        if unknown:
            raise ValueError(f"unknown robot(s): {sorted(unknown)}")
        self.robots = tuple(robots)
        self.angles: Dict[str, List[float]] = {}
        self.velocities: Dict[str, List[float]] = {}
        # Box coordinates are configured, never taken from the camera: the
        # pick IK has no standoff and must not be aimed at a detected face.
        self.set_workcell()
        self.reset()

    def reset(self) -> None:
        for robot in self.robots:
            self.angles[robot] = [j.home for j in MODELS[robot]]
            self.velocities[robot] = [0.0] * len(MODELS[robot])
        self.gripper = "open"
        self.reset_scene()

    def reset_scene(self) -> None:
        """Put mobile robots back at the origin and the box back at pick.

        This changes bookkeeping only. It is meant for simulation and for
        re-zeroing after you physically reset the cell.
        """
        self.pose = {r: [0.0, 0.0, 0.0] for r in self.robots}   # x, y, heading
        self.gripper = "open"
        self.box = self.pick_point
        self.new_task()

    def new_task(self) -> None:
        self.stage_index = 0 if self.gripper == "open" else 2  # never drop a held box
        if self.gripper == "open":
            self.box = self.pick_point
        self.stage = ""
        self._move = None               # (start angles, elapsed, duration)
        self._dwell = 0.0
        self._arrived = set()
        self._avoid: Dict[str, float] = {}      # robot -> turn direction
        self.flags = {r: [] for r in self.robots}
        self.yaw_offset = {r: 0.0 for r in self.robots}

    def set_pose(self, robot: str, x: float, y: float, heading: float) -> None:
        """Feed measured odometry. Without it, pose is dead-reckoned and drifts."""
        values = [float(x), float(y), float(heading)]
        if not all(map(math.isfinite, values)):
            raise ValueError("pose must be finite")
        self.pose[robot] = values

    def set_workcell(self, pick=(0.45, 0.32, 0.10), place=(0.45, -0.32, 0.10),
                     box_xy=(2.8, 0.0)) -> None:
        """pick/place: arm frame (x, y, z). box_xy: mobile robots' world frame."""
        for point in (pick, place):
            for lift in (0.0, self.CLEARANCE_M):
                if self.point_ik((point[0], point[1], point[2] + lift)) is None:
                    raise ValueError(f"arm cannot reach {tuple(point)} (+{lift} m)")
        self.pick_point, self.place_point = tuple(pick), tuple(place)
        self.box_xy = (float(box_xy[0]), float(box_xy[1]))
        self.box = self.pick_point

    def point_ik(self, point: Sequence[float]) -> Optional[List[float]]:
        """Planar IK that puts a downward tool tip on point, or None."""
        x, y, z = point
        radius = math.hypot(x, y)
        height = z + self.TOOL_LENGTH_M - self.SHOULDER_HEIGHT_M
        l1, l2 = self.UPPER_ARM_M, self.FOREARM_M
        cos_elbow = (radius ** 2 + height ** 2 - l1 ** 2 - l2 ** 2) / (2 * l1 * l2)
        if not (radius >= 0.2 and -0.94 <= cos_elbow <= 0.98):
            return None
        elbow = math.acos(cos_elbow)
        lift = -(math.atan2(height, radius) + math.atan2(
            l2 * math.sin(elbow), l1 + l2 * math.cos(elbow)))
        q = [math.atan2(y, x), lift, elbow, -math.pi / 2 - lift - elbow,
             -math.pi / 2, 0.0]
        ok = all(j.lower <= v <= j.upper for j, v in zip(MODELS["arm_6dof"], q))
        return q if ok else None

    def _pick_cycle(self, speed: float, dt: float) -> List[float]:
        """Next arm angles. Progress is frozen whenever this is not called."""
        current = self.angles["arm_6dof"]
        if self.stage_index >= len(self.CYCLE):
            self.stage = "complete"
            return list(current)
        label, where, lift, gripper, dwell = self.CYCLE[self.stage_index]
        self.stage = label
        if where == "home":
            goal = list(ARM_HOME)
        else:
            x, y, z = self.pick_point if where == "pick" else self.place_point
            goal = self.point_ik((x, y, z + lift))
        if self._move is None:
            # Smoothstep peaks at 1.5x the mean speed: size time to stay legal.
            scale = 0.3 + 0.7 * speed
            seconds = max([0.4] + [1.6 * abs(g - q) / (j.max_velocity * scale)
                                   for g, q, j in zip(goal, current, MODELS["arm_6dof"])])
            self._move = (list(current), 0.0, seconds)
        start, elapsed, seconds = self._move
        elapsed += dt
        self._move = (start, elapsed, seconds)
        u = min(1.0, elapsed / seconds)
        ease = u * u * (3 - 2 * u)
        q = [a + (b - a) * ease for a, b in zip(start, goal)]
        if u >= 1.0 and max(abs(g - c) for g, c in zip(goal, current)) < 0.02:
            if gripper != self.gripper:
                self.gripper = gripper
                if gripper == "open":
                    self.box = self.place_point
                self._dwell = 0.0
            self._dwell += dt
            if self._dwell >= dwell:
                self.stage_index += 1
                self._move, self._dwell = None, 0.0
        return q

    def _box_bearing(self, robot: str) -> Tuple[float, float]:
        x, y, heading = self.pose[robot]
        dx, dy = self.box_xy[0] - x, self.box_xy[1] - y
        angle = math.atan2(dy, dx) - heading
        return math.hypot(dx, dy), math.atan2(math.sin(angle), math.cos(angle))

    def _at_box(self, robot: str) -> bool:
        if self._box_bearing(robot)[0] <= self.LOAD_STANDOFF_M + 0.02:
            self._arrived.add(robot)        # latched, so no jitter at the edge
        return robot in self._arrived

    def _rover_guarded(self, a: Action, p: Perception, t: float,
                       guard: Optional[DOObstacleGuard]) -> Tuple[float, float, bool]:
        """Return (left, right, hard_stop) wheel targets."""
        robot = "wheeled_rover"
        radius, half = self.WHEEL_RADIUS_M, self.TRACK_WIDTH_M / 2
        if a.skill == "pick_and_place":
            v = yaw = 0.0
            if self._at_box(robot):
                self.flags[robot].append(LOAD_READY)
            else:
                distance, bearing = self._box_bearing(robot)
                yaw = _clamp(1.8 * bearing, -1.5, 1.5)
                if abs(bearing) < 0.8:
                    v = min(0.6 * a.speed,
                            0.8 * (distance - self.LOAD_STANDOFF_M) + 0.03)
        else:
            left, right = self._rover_wheels(a, p, t)
            v, yaw = (left + right) * radius / 2, (right - left) * radius / (2 * half)
        hard = False
        if guard and a.skill in ("walk", "walk_back", "follow", "reach",
                                 "pick_and_place"):
            seen, fault = guard.observe(robot, self.pose[robot])
            direction = -1.0 if a.skill == "walk_back" else 1.0
            # "moving" means the skill still wants to travel somewhere.
            moving = abs(v) > 1e-3 or (a.skill == "pick_and_place"
                                       and robot not in self._arrived)
            blocker = guard.blocker(seen, direction) if moving else None
            if fault or guard.person_near(p):
                v, yaw, hard = 0.0, 0.0, True
                self.flags[robot].append(AVOIDING)
            elif blocker and direction < 0:     # never steer blind in reverse
                v, yaw, hard = 0.0, 0.0, True
                self.flags[robot].append(AVOIDING)
            elif blocker:
                side = self._avoid.setdefault(robot, -1.0 if blocker[1] > 0 else 1.0)
                clearance = math.hypot(blocker[0], blocker[1]) - blocker[2]
                hard = clearance < 0.25
                v, yaw = (0.0 if hard else 0.12), 1.3 * side
                self.flags[robot].append(AVOIDING)
            elif (robot in self._avoid and moving
                  and any(guard.near(o) and o[0] > 0 for o in seen)):
                v, yaw = 0.6 * a.speed, 0.0     # drive past before turning back
                self.flags[robot].append(AVOIDING)
            else:
                self._avoid.pop(robot, None)
                if a.skill == "walk":           # return to the original heading
                    yaw = _clamp(-1.5 * self.pose[robot][2], -1.0, 1.0)
        self.yaw_offset[robot] = self._avoid.get(robot, 0.0) * 1.3
        return (v - yaw * half) / radius, (v + yaw * half) / radius, hard

    def _humanoid_guarded(self, a: Action, p: Perception, t: float,
                          guard: Optional[DOObstacleGuard]) -> Tuple[Dict[str, float], float]:
        """Return (joint targets, estimated forward speed in m/s).

        This model has no hip-yaw joint and no balance loop, so it cannot turn.
        When blocked it stops in a crouch and only SUGGESTS a yaw offset.
        """
        robot = "humanoid"
        gait, direction = a.skill, 0.0
        if a.skill == "pick_and_place":
            gait = "balance"
            if self._at_box(robot):
                self.flags[robot].append(LOAD_READY)
            elif abs(self._box_bearing(robot)[1]) < 0.35:
                gait, direction = "walk", 1.0
        elif a.skill in ("walk", "walk_back"):
            direction = 1.0 if a.skill == "walk" else -1.0
        elif a.skill == "follow":
            x, y, _ = p.target
            if (p.detected and p.depth_reliable and abs(y) < 0.4 * x
                    and x > self.FOLLOW_DISTANCE_M):
                direction = 1.0
        self.yaw_offset[robot] = 0.0
        if guard:
            seen, fault = guard.observe(robot, self.pose[robot])
            blocker = (guard.blocker(seen, direction or 1.0)
                       if direction or a.skill == "reach" else None)
            if fault or blocker or guard.person_near(p):
                self.flags[robot].append(AVOIDING)
                if blocker:
                    self.yaw_offset[robot] = -0.6 if blocker[1] > 0 else 0.6
                gait, direction = "balance", 0.0
        targets = self._humanoid_targets(replace(a, skill=gait), p, t)
        return targets, direction * self.HUMANOID_SPEED_M_S * a.speed

    def sync_state(self, robot: str, angles: Sequence[float]) -> None:
        """Load measured encoder angles BEFORE commanding real hardware."""
        joints = MODELS[robot]
        values = [float(a) for a in angles]
        if len(values) != len(joints) or not all(map(math.isfinite, values)):
            raise ValueError(f"{robot} needs {len(joints)} finite angles")
        self.angles[robot] = values
        self.velocities[robot] = [0.0] * len(joints)

    def _humanoid_targets(self, a: Action, p: Perception, t: float) -> Dict[str, float]:
        amp, w = a.amplitude, 2 * math.pi * (0.5 + 0.7 * a.speed)
        q = {j.name: j.home for j in MODELS["humanoid"]}
        skill = a.skill
        if skill == "follow":
            x, y, _ = p.target
            ahead = (p.detected and p.depth_reliable and abs(y) < 0.4 * x
                     and x > self.FOLLOW_DISTANCE_M)
            skill = "walk" if ahead else "balance"
        if skill in ("walk", "walk_back"):
            direction = 1.0 if skill == "walk" else -1.0
            for side, offset in (("l", 0.0), ("r", math.pi)):
                phase = w * t + offset
                hip = -direction * 0.5 * amp * math.sin(phase)
                knee = 0.15 + 0.8 * amp * max(0.0, math.cos(phase))
                q[f"{side}_hip_pitch"] = hip
                q[f"{side}_knee"] = knee
                q[f"{side}_ankle_pitch"] = -(hip + knee) * 0.5
                q[f"{side}_shoulder_pitch"] = -0.6 * hip
                q[f"{side}_elbow"] = 0.3
        elif skill == "wave":
            q["r_shoulder_roll"] = -1.6
            q["r_elbow"] = 1.2 + 0.6 * amp * math.sin(2 * w * t)
        elif skill == "dance":
            s = math.sin(w * t)
            for side, sign in (("l", 1.0), ("r", -1.0)):
                bend = 0.4 * amp * (1 - math.cos(2 * w * t)) / 2
                q[f"{side}_knee"] = bend
                q[f"{side}_hip_pitch"] = q[f"{side}_ankle_pitch"] = -bend / 2
                q[f"{side}_shoulder_roll"] = sign * (0.8 + 0.5 * amp * sign * s)
                q[f"{side}_elbow"] = 1.0 + 0.5 * sign * s
        elif skill in ("jump", "balance"):
            depth = 0.15
            if skill == "jump":  # crouch, extend, recover
                phase = (t % 1.6) / 1.6
                depth = 1.3 * amp if phase < 0.45 else (0.05 if phase < 0.65 else 0.4)
            for side in ("l", "r"):
                q[f"{side}_knee"] = depth
                q[f"{side}_hip_pitch"] = q[f"{side}_ankle_pitch"] = -depth / 2
        elif (skill == "reach" and p.detected and p.depth_reliable
              and p.target[0] > 1.0):  # never swing an arm at a nearby person
            x, y, z = p.target
            q["r_shoulder_pitch"] = -_clamp(math.atan2(z, max(x, 0.1)) + 1.0, 0.3, 1.8)
            q["r_shoulder_roll"] = _clamp(math.atan2(y, max(x, 0.1)), -0.8, 0.0)
            q["r_elbow"] = 0.7
        return q

    def arm_ik(self, target: Tuple[float, float, float]) -> Optional[List[float]]:
        """Joint angles that approach target while keeping STANDOFF_M clear."""
        x, y, z = target
        distance = math.hypot(x, y)
        radius = min(distance - self.STANDOFF_M, 0.70)
        if radius < 0.15:
            return None
        height = _clamp(z, 0.10, 0.70) - self.SHOULDER_HEIGHT_M
        l1, l2 = self.UPPER_ARM_M, self.FOREARM_M
        cos_elbow = (radius ** 2 + height ** 2 - l1 ** 2 - l2 ** 2) / (2 * l1 * l2)
        elbow = math.acos(_clamp(cos_elbow, -0.94, 0.98))
        elevation = math.atan2(height, radius) + math.atan2(
            l2 * math.sin(elbow), l1 + l2 * math.cos(elbow))
        lift = -elevation
        return [math.atan2(y, x), lift, elbow, -math.pi / 2 - lift - elbow,
                -math.pi / 2, 0.0]

    def _arm_targets(self, a: Action, p: Perception, t: float) -> Dict[str, float]:
        q = list(ARM_HOME)
        w, amp = 2 * math.pi * (0.2 + 0.5 * a.speed), a.amplitude
        if a.skill in ("reach", "follow") and p.detected and p.depth_reliable:
            q = self.arm_ik(p.target) or q
        elif a.skill == "follow" and p.detected:  # bearing only
            q[0] = math.atan2(p.target[1], p.target[0])
        elif a.skill == "wave":
            q[3] = -1.57 + 0.3 * math.sin(w * t)
            q[4] = -1.57 + 0.8 * amp * math.sin(2 * w * t)
        elif a.skill == "dance":
            q[0] = 0.6 * amp * math.sin(w * t)
            q[3] = -1.57 + 0.5 * amp * math.sin(2 * w * t)
            q[5] = 1.5 * amp * math.sin(w * t)
        # walk, walk_back and jump have no meaning for a fixed-base arm.
        return {j.name: value for j, value in zip(MODELS["arm_6dof"], q)}

    def _rover_wheels(self, a: Action, p: Perception, t: float) -> Tuple[float, float]:
        v = yaw = 0.0
        w = 2 * math.pi * (0.3 + 0.5 * a.speed)
        if a.skill == "walk":
            v = 0.6 * a.speed
        elif a.skill == "walk_back":
            v = -0.4 * a.speed
        elif a.skill == "wave":
            yaw = 1.2 * a.amplitude * math.sin(2 * w * t)
        elif a.skill == "dance":
            yaw = 2.0 * a.amplitude * math.sin(w * t)
        elif a.skill in ("follow", "reach") and p.detected:
            x, y, _ = p.target
            bearing = math.atan2(y, x)
            yaw = _clamp(1.5 * bearing, -1.5, 1.5) * a.speed
            if p.depth_reliable and abs(bearing) < 0.5:
                goal = self.FOLLOW_DISTANCE_M
                v = _clamp(0.6 * (math.hypot(x, y) - goal), 0.0, 0.6 * a.speed)
        half = yaw * self.TRACK_WIDTH_M / 2
        return ((v - half) / self.WHEEL_RADIUS_M, (v + half) / self.WHEEL_RADIUS_M)

    def step(self, action: Action, perception: Perception, t: float,
             dt: float, guard: Optional[DOObstacleGuard] = None
             ) -> Dict[str, List[MotorCommand]]:
        dt = _clamp(dt, 0.001, 0.1)
        output: Dict[str, List[MotorCommand]] = {}
        for robot in self.robots:
            joints = MODELS[robot]
            wheels = robot == "wheeled_rover"
            self.flags[robot] = []
            hold, hard, walk_speed = action.skill == "stop", False, 0.0
            wanted: Sequence[float] = self.angles[robot]
            if wheels:
                left, right, hard = self._rover_guarded(action, perception, t, guard)
                wanted = (left, right)
            elif hold:
                pass
            elif robot == "humanoid":
                table, walk_speed = self._humanoid_guarded(action, perception, t, guard)
                wanted = [table[j.name] for j in joints]
            else:       # arm: any obstacle inside range freezes it, in any direction
                seen, fault = guard.observe(robot, self.pose[robot]) if guard else ([], False)
                if guard and (fault or guard.person_near(perception)
                              or any(guard.near(o) for o in seen)):
                    self.flags[robot].append(AVOIDING)
                    hold, self._move = True, None   # replan smoothly on resume
                elif action.skill == "pick_and_place":
                    wanted = self._pick_cycle(action.speed, dt)
                else:
                    table = self._arm_targets(action, perception, t)
                    wanted = [table[j.name] for j in joints]
            commands = []
            for i, joint in enumerate(joints):
                old_q, old_v = self.angles[robot][i], self.velocities[robot][i]
                if wheels:
                    limit = self.WHEEL_ACCEL * dt
                    target = _clamp(wanted[i], -joint.max_velocity, joint.max_velocity)
                    velocity = old_v + _clamp(target - old_v, -limit, limit)
                    if hard and target * old_v >= 0 and abs(target) < abs(old_v):
                        velocity = target       # obstacle close: skip the ramp
                    angle = old_q + velocity * dt
                elif hold:
                    angle, velocity = old_q, 0.0
                else:
                    goal = _clamp(wanted[i], joint.lower, joint.upper)
                    cap = joint.max_velocity * (0.3 + 0.7 * action.speed) * dt
                    angle = old_q + _clamp(goal - old_q, -cap, cap)
                    velocity = (angle - old_q) / dt
                torque = (joint.inertia * (velocity - old_v) / dt
                          + joint.damping * velocity)
                torque = _clamp(torque, -joint.max_torque, joint.max_torque)
                self.angles[robot][i] = angle
                self.velocities[robot][i] = velocity
                commands.append(MotorCommand(
                    joint.name, round(angle, 4), round(velocity, 4), round(torque, 3)))
            output[robot] = commands
            # Dead-reckon the mobile base from what was actually commanded.
            forward, turn = walk_speed, 0.0
            if wheels:
                vl, vr = (self.velocities[robot][k] * self.WHEEL_RADIUS_M for k in (0, 1))
                forward, turn = (vl + vr) / 2, (vr - vl) / self.TRACK_WIDTH_M
            pose = self.pose[robot]
            pose[2] += turn * dt
            pose[0] += forward * math.cos(pose[2]) * dt
            pose[1] += forward * math.sin(pose[2]) * dt
        return output

    def scene(self, robot: str) -> dict:
        """Task and safety state that travels with each UDP datagram."""
        data = {"flags": list(self.flags[robot]), "pose": [round(v, 3) for v in self.pose[robot]],
                "yaw_offset": round(self.yaw_offset[robot], 3)}
        if robot == "arm_6dof":
            data.update(stage=self.stage, gripper=self.gripper, box=list(self.box),
                        pick=list(self.pick_point), place=list(self.place_point))
        else:
            data["box_xy"] = list(self.box_xy)
        return data


# ---------------------------------------------------------------------------
# 4. Transport and terminal UI
# ---------------------------------------------------------------------------
class DOHardwareTransport:
    """UDP JSON datagrams and CRC-framed ASCII serial. Dry-run by default.

    Every packet carries ttl_ms. Firmware MUST stop motors if no valid packet
    arrives within that time: software cannot protect against its own crash.
    """
    TTL_MS = 200

    def __init__(self, dry_run: bool = True, udp_host: str = "127.0.0.1",
                 udp_port: int = 9090, serial_port: Optional[str] = None,
                 baudrate: int = 921600) -> None:
        self.dry_run = dry_run
        self.address = (udp_host, udp_port)
        self.serial_port = serial_port
        self.baudrate = baudrate
        self.sequence = 0
        self.sent = 0
        self.errors = 0
        self.last_error = ""
        self._socket: Optional[socket.socket] = None
        self._serial = None

    def open(self) -> None:
        if self.dry_run or self._socket:
            return
        if self.serial_port:  # fail loudly: the user asked for this link
            try:
                import serial
            except ImportError as exc:
                raise RuntimeError("install pyserial to use a serial port") from exc
            self._serial = serial.Serial(self.serial_port, self.baudrate,
                                         timeout=0, write_timeout=0.02)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setblocking(False)

    @staticmethod
    def crc16(data: bytes) -> int:
        """CRC-16/CCITT-FALSE."""
        crc = 0xFFFF
        for byte in data:
            crc ^= byte << 8
            for _ in range(8):
                crc = ((crc << 1) ^ 0x1021 if crc & 0x8000 else crc << 1) & 0xFFFF
        return crc

    def encode_udp(self, robot: str, commands: List[MotorCommand],
                   estop: bool, scene: Optional[dict] = None) -> bytes:
        packet = {
            "v": 1, "seq": self.sequence, "robot": robot, "estop": estop,
            "ttl_ms": self.TTL_MS, "motors": [asdict(c) for c in commands],
        }
        if scene is not None:
            packet["scene"] = scene
        return json.dumps(packet, separators=(",", ":"), allow_nan=False).encode()

    def encode_serial(self, robot: str, commands: List[MotorCommand],
                      estop: bool) -> bytes:
        fields = ["DO", str(self.sequence), robot, str(int(estop)),
                  str(self.TTL_MS), str(len(commands))]
        for c in commands:
            fields += [f"{c.angle_rad:.4f}", f"{c.velocity_rad_s:.3f}",
                       f"{c.torque_nm:.2f}"]
        body = ",".join(fields).encode("ascii")
        return b"$" + body + b"*" + f"{self.crc16(body):04X}".encode() + b"\n"

    def send(self, packets: Dict[str, List[MotorCommand]],
             estop: bool = False,
             scenes: Optional[Dict[str, dict]] = None) -> None:
        self.sequence += 1
        for robot, commands in packets.items():
            datagram = self.encode_udp(robot, commands, estop,
                                       (scenes or {}).get(robot))
            frame = self.encode_serial(robot, commands, estop)
            if self.dry_run or not self._socket:
                continue
            try:
                self._socket.sendto(datagram, self.address)
                self.sent += 1
            except OSError as exc:
                self.errors += 1
                self.last_error = f"UDP: {exc}"
            if self._serial:
                try:
                    self._serial.write(frame)
                except Exception as exc:  # SerialException or timeout
                    self.errors += 1
                    self.last_error = f"serial: {exc}"

    def close(self) -> None:
        if self._serial:
            try:
                self._serial.flush()
            except Exception as exc:
                self.last_error = f"serial: {exc}"
            self._serial.close()
            self._serial = None
        if self._socket:
            self._socket.close()
            self._socket = None


class DODashboard:
    """Flicker-free ANSI dashboard; plain 1 Hz status lines when not a TTY."""
    HEIGHT = 21

    def __init__(self) -> None:
        self.tty = sys.stdout.isatty()
        self._last_plain = 0.0
        if self.tty:
            if os.name == "nt":
                os.system("")  # enables ANSI processing in Windows consoles
            sys.stdout.write("\033[2J")
            self.prompt()

    def prompt(self) -> None:
        if self.tty:
            sys.stdout.write(f"\033[{self.HEIGHT + 1};1H\033[Jgoal> ")
            sys.stdout.flush()

    def render(self, engine: "DOEngine") -> None:
        p, a, tx = engine.perception, engine.action, engine.transport
        mode = "DRY-RUN" if tx.dry_run else "LIVE"
        estop = "  ** E-STOP **" if engine.estopped else ""
        adapter = engine.adapter
        flags = " ".join(f"{r[:3]}:{f}" for r, fs in adapter.flags.items() for f in fs)
        if not self.tty:
            if time.monotonic() - self._last_plain >= 1.0:
                self._last_plain = time.monotonic()
                print(f"[{mode}] skill={a.skill} via={a.source} target={p.target} "
                      f"seen={p.kind} seq={tx.sequence} stage={adapter.stage or '-'} "
                      f"{flags}{estop}", flush=True)
            return
        lines = [
            f"DO Engine {__version__} [{mode}] {engine.measured_hz:4.1f} Hz{estop}",
            f"vision : {engine.vision.status}",
            f"target : {p.kind:<6} xyz={p.target} depth_ok={p.depth_reliable}",
            f"goal   : {engine.goal}",
            f"action : {a.skill} speed={a.speed:.2f} via={a.source}"
            f"{' (planning...)' if engine.planning else ''}",
            f"reason : {a.reasoning}",
            f"link   : seq={tx.sequence} sent={tx.sent} errors={tx.errors} "
            f"{engine.fault or engine.brain.last_error or tx.last_error}",
        ]
        lines.append(f"safety : {flags or 'clear'}  arm: {adapter.stage or '-'} "
                     f"gripper={adapter.gripper}")
        cells = []
        for robot, commands in engine.last_packets.items():
            for c in commands:
                cells.append(f"{robot[:3]} {c.joint[:14]:<14}{c.angle_rad:+7.2f}"
                             f"{c.velocity_rad_s:+6.1f}{c.torque_nm:+6.1f}")
        lines.append("joint: angle rad / velocity rad/s / torque Nm")
        half = (len(cells) + 1) // 2
        for i in range(half):
            right = cells[i + half] if i + half < len(cells) else ""
            lines.append(f"{cells[i]:<39}{right}")
        lines.append("commands: <goal> | estop | reset | quit")
        lines = (lines + [""] * self.HEIGHT)[:self.HEIGHT]
        frame = "".join(f"\033[{n};1H{line[:80]}\033[K"
                        for n, line in enumerate(lines, 1))
        sys.stdout.write("\0337" + frame + "\0338")
        sys.stdout.flush()


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class DOEngine:
    """Thread-safe facade: perceive -> plan (async) -> adapt -> transmit."""

    def __init__(self, dry_run: bool = True, robots: Sequence[str] = ROBOTS,
                 rate_hz: float = 20.0,
                 vision: Optional[DOVisionPerception] = None,
                 brain: Optional[DOCognitiveVLA] = None,
                 transport: Optional[DOHardwareTransport] = None,
                 guard: Optional[DOObstacleGuard] = None) -> None:
        if not 10.0 <= rate_hz <= 200.0:
            raise ValueError("rate_hz must be between 10 and 200")
        self.rate_hz = rate_hz
        self.vision = vision or DOVisionPerception()
        self.brain = brain or DOCognitiveVLA()
        self.adapter = DOEmbodimentAdapter(robots)
        # An explicit transport keeps its own dry_run setting.
        self.transport = transport or DOHardwareTransport(dry_run=dry_run)
        self.guard = guard or DOObstacleGuard()
        self.events: deque = deque(maxlen=50)   # safety / task signal log
        self._active_flags: set = set()
        self.goal = ""
        self.action = Action()
        self.perception = Perception()
        self.last_packets: Dict[str, List[MotorCommand]] = {}
        self.estopped = False
        self.planning = False
        self.fault = ""
        self.measured_hz = 0.0
        self._lock = threading.RLock()
        self._generation = 0
        self._action_started = time.monotonic()
        self._last_step: Optional[float] = None
        self._started = False

    def start(self) -> "DOEngine":
        if not self._started:
            self.transport.open()
            self.vision.start()
            self._started = True
        return self

    def __enter__(self) -> "DOEngine":
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _apply(self, action: Action, generation: int) -> None:
        with self._lock:
            if generation != self._generation or self.estopped:
                return  # a newer goal or E-stop supersedes this plan
            self.adapter.new_task()
            self.action = action
            self._action_started = time.monotonic()
            self.planning = False

    def reset_scene(self) -> None:
        with self._lock:
            self.adapter.reset_scene()
            self.guard.restart()

    def _log_flags(self) -> None:
        active = {(r, f) for r, fs in self.adapter.flags.items() for f in fs}
        for robot, flag in sorted(active - self._active_flags):
            self.events.append((time.time(), robot, flag))
            _LOG.info("%s %s", robot, flag)
        self._active_flags = active

    def set_goal(self, goal: str, block: bool = False) -> None:
        """Plan a new goal. The previous motion stops while planning."""
        with self._lock:
            if self.estopped:
                return
            self._generation += 1
            generation = self._generation
            text = self.goal = goal.strip()
            self.action = Action(reasoning="Planning.", source="safety")
            self.planning = True

        def work() -> None:
            self._apply(self.brain.plan(text, self.vision.read()), generation)

        if block or self.brain.is_stop(text):
            work()
        else:
            threading.Thread(target=work, daemon=True).start()

    def estop(self, reason: str = "operator E-stop") -> None:
        """Latched software stop; sends a stop packet immediately."""
        with self._lock:
            self.estopped = True
            self.planning = False
            self._generation += 1
            self.action = Action(reasoning=reason, source="safety")
            self.step()

    def reset_estop(self) -> None:
        with self._lock:
            self.estopped = False
            self.action = Action(reasoning="E-stop cleared.", source="safety")

    def step(self) -> Dict[str, List[MotorCommand]]:
        """One control tick. Call at rate_hz, or use run()."""
        with self._lock:
            now = time.monotonic()
            dt = 1.0 / self.rate_hz if self._last_step is None else now - self._last_step
            self._last_step = now
            self.perception = self.vision.read()
            elapsed = now - self._action_started
            if self.action.skill != "stop" and elapsed > self.action.duration_s:
                self.action = replace(self.action, skill="stop",
                                      reasoning="Skill duration elapsed.")
            # A stop takes effect at once, including on wheel ramps if E-stopped.
            if self.estopped:
                for velocities in self.adapter.velocities.values():
                    velocities[:] = [0.0] * len(velocities)
            packets = self.adapter.step(self.action, self.perception, elapsed, dt,
                                        self.guard)
            self._log_flags()
            if self.estopped:
                packets = {r: [replace(c, velocity_rad_s=0.0, torque_nm=0.0)
                               for c in cmds] for r, cmds in packets.items()}
            self.last_packets = packets
            self.transport.send(packets, self.estopped,
                                {r: dict(self.adapter.scene(r), obstacles=self.guard.world_view(
                                    r, self.adapter.pose[r])) for r in packets})
            return packets

    def run(self, duration_s: Optional[float] = None,
            dashboard: Optional[DODashboard] = None,
            stop_event: Optional[threading.Event] = None) -> None:
        """Fixed-rate control loop. Any internal error latches the E-stop."""
        self.start()
        period = 1.0 / self.rate_hz
        begin = deadline = previous = time.monotonic()
        stop_event = stop_event or threading.Event()
        try:
            while not stop_event.is_set():
                now = time.monotonic()
                if duration_s is not None and now - begin >= duration_s:
                    break
                if now > previous:
                    self.measured_hz = 0.9 * self.measured_hz + 0.1 / (now - previous) \
                        if self.measured_hz else self.rate_hz
                previous = now
                self.step()
                if dashboard:
                    dashboard.render(self)
                deadline += period
                delay = deadline - time.monotonic()
                if delay < 0:
                    deadline = time.monotonic()  # overrun: do not burst
                else:
                    stop_event.wait(delay)
        except Exception as exc:
            self.fault = f"control fault: {exc}"
            try:
                self.estop(self.fault)
            except Exception:
                pass  # receivers stop on ttl_ms expiry; report the first error
            raise

    def close(self) -> None:
        if not self._started:
            return
        try:
            for _ in range(3):  # UDP may drop, so repeat the stop
                self.estop("shutdown")
                time.sleep(0.02)
        finally:
            self.vision.close()
            self.transport.close()
            self._started = False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DO cross-embodiment robot engine")
    parser.add_argument("--goal", default="", help="initial natural-language goal")
    parser.add_argument("--duration", type=float, help="exit after N seconds")
    parser.add_argument("--robots", nargs="+", choices=ROBOTS, default=list(ROBOTS))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--no-camera", action="store_true")
    parser.add_argument("--simulate-target", action="store_true",
                        help="synthetic moving face (dry-run only)")
    parser.add_argument("--offline", action="store_true", help="never call Groq")
    parser.add_argument("--live", action="store_true", help="actually transmit")
    parser.add_argument("--assume-home", action="store_true",
                        help="confirm jointed robots are physically at home pose")
    parser.add_argument("--udp-host", default="127.0.0.1")
    parser.add_argument("--udp-port", type=int, default=9090)
    parser.add_argument("--serial-port", help="e.g. /dev/ttyUSB0 or COM3")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--demo", action="store_true",
                        help="looping warehouse demo, sent to the local visualizer only")
    parser.add_argument("--simulate-obstacle", action="store_true",
                        help="moving virtual obstacle (dry-run or --demo)")
    parser.add_argument("--obstacle-at", nargs=2, type=float, metavar=("X", "Y"),
                        help="static virtual obstacle (dry-run or --demo)")
    args = parser.parse_args(argv)
    if args.demo:
        if args.live or args.serial_port or args.udp_host != "127.0.0.1":
            parser.error("--demo only talks to 127.0.0.1; drop --live, "
                         "--serial-port and --udp-host")
        args.simulate_obstacle = args.no_camera = True
        args.goal = args.goal or "pick and place"
    if args.live and (args.simulate_obstacle or args.obstacle_at):
        parser.error("virtual obstacles cannot drive live hardware")
    if args.live and args.simulate_target:
        parser.error("--simulate-target cannot drive live hardware")
    if args.live and not args.assume_home and set(args.robots) - {"wheeled_rover"}:
        parser.error("--live has no encoder feedback: move jointed robots to home "
                     "and pass --assume-home, or use the SDK with sync_state()")

    guard = DOObstacleGuard(simulate=args.simulate_obstacle)
    if args.obstacle_at:
        guard.add_static(*args.obstacle_at)
    engine = DOEngine(
        guard=guard,
        robots=args.robots,
        vision=DOVisionPerception(args.camera, simulate=args.simulate_target,
                                  enable_camera=not args.no_camera),
        brain=DOCognitiveVLA(offline=args.offline),
        transport=DOHardwareTransport(
            not (args.live or args.demo), args.udp_host, args.udp_port, args.serial_port, args.baud),
    )
    stop = threading.Event()
    try:
        engine.start()
        dashboard = DODashboard()
        if args.goal:
            engine.set_goal(args.goal)

        def loop_demo() -> None:        # restart the cycle after it finishes
            while not stop.wait(28.0):
                if not engine.estopped and engine.goal and not engine.brain.is_stop(engine.goal):
                    engine.reset_scene()
                    engine.set_goal(engine.goal)

        if args.demo:
            threading.Thread(target=loop_demo, daemon=True).start()

        def read_commands() -> None:
            for line in sys.stdin:
                command = line.strip()
                if command.lower() in ("quit", "exit"):
                    stop.set()
                    return
                if command.lower() == "estop":
                    engine.estop()
                elif command.lower() == "reset":
                    engine.reset_estop()
                elif command:
                    engine.set_goal(command)
                dashboard.prompt()

        if sys.stdin and sys.stdin.isatty():
            threading.Thread(target=read_commands, daemon=True).start()
        engine.run(args.duration, dashboard, stop)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"\nfatal: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.close()
    print("\nDO Engine stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
