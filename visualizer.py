
import tkinter as tk
import socket
import json
import math


# ============================================================
# DO ROBOTICS VISUALIZER
# Pure Python | Tkinter | UDP | 2D / 2.5D
# ============================================================

APP_NAME = "DO ROBOTICS VISUALIZER"
UDP_HOST = "127.0.0.1"
UDP_PORT = 9090

WIDTH = 1440
HEIGHT = 820

BG = "#080D17"
PANEL = "#101827"
PANEL_ALT = "#131F30"
BORDER = "#26364B"
TEXT = "#E6EDF7"
MUTED = "#8293AA"
CYAN = "#35D5F2"
BLUE = "#428BFF"
GREEN = "#35D49A"
ORANGE = "#FFB454"
RED = "#FF455A"
PURPLE = "#B48AFF"


def clamp(value, low, high):
    return max(low, min(high, value))


def number(value, default=0.0):
    try:
        result = float(value)
        if math.isfinite(result):
            return result
    except (ValueError, TypeError, OverflowError):
        pass
    return default


def angle_radians(value, unit="rad"):
    value = number(value)

    if str(unit).lower() in ("deg", "degree", "degrees"):
        return math.radians(value)

    return value


def point(x, y, length, angle):
    return (
        x + math.cos(angle) * length,
        y + math.sin(angle) * length
    )


# ============================================================
# UDP RECEIVER
# Non-blocking: tkinter event loop remains responsive.
# ============================================================

class UDPReceiver:
    def __init__(self, host, port):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setblocking(False)
        self.socket.bind((host, port))
        self.received = 0
        self.errors = 0

    def receive(self):
        """Newest packet of EACH robot: the engine sends one datagram per robot."""
        latest = {}
        for _ in range(500):    # bounded so a flood cannot freeze the window
            try:
                data, _address = self.socket.recvfrom(65535)
                packet = json.loads(data.decode("utf-8"))
                latest[str(packet["robot"])] = packet
                self.received += 1
            except BlockingIOError:
                break
            except (ValueError, KeyError, TypeError):
                self.errors += 1
            except OSError:
                self.errors += 1
                break
        return latest

    def close(self):
        self.socket.close()


# ============================================================
# PACKET PARSER
# Supports nested motor/joint dictionaries.
# ============================================================

class MotorState:
    """Latest joint angles, wheel speeds and scene data from DO 2.x packets."""

    def __init__(self):
        self.values = {}
        self.scenes = {}
        self.seq = 0
        self.estop = False
        self.left_wheel = 0.0
        self.right_wheel = 0.0

    def update(self, packet):
        self.seq = packet.get("seq", self.seq)
        self.estop = bool(packet.get("estop", False))
        for motor in packet.get("motors", []):
            if not isinstance(motor, dict):
                continue
            name = motor.get("joint")
            if name in ("left_wheel", "right_wheel"):
                setattr(self, name, number(motor.get("velocity_rad_s")))
            elif name:
                self.values[name] = number(motor.get("angle_rad"))
        scene = packet.get("scene")
        if isinstance(scene, dict):
            self.scenes[packet.get("robot")] = scene

    def flags(self, robot):
        return self.scenes.get(robot, {}).get("flags", [])

    def alerts(self):
        return sorted({f for s in self.scenes.values() for f in s.get("flags", [])})


# ============================================================
# BASE CANVAS
# ============================================================

class RobotCanvas(tk.Canvas):

    def __init__(self, parent, title, subtitle):

        super().__init__(
            parent,
            bg=PANEL,
            highlightthickness=0,
            bd=0
        )

        self.title = title
        self.subtitle = subtitle

        self.bind("<Configure>", self.on_resize)

    def on_resize(self, event):
        self.draw()

    def draw_header(self):

        self.delete("all")

        width = self.winfo_width()

        self.create_text(
            20, 25,
            text=self.title,
            fill=TEXT,
            anchor="w",
            font=("Segoe UI", 14, "bold")
        )

        self.create_text(
            20, 50,
            text=self.subtitle,
            fill=MUTED,
            anchor="w",
            font=("Segoe UI", 9)
        )

        self.create_line(
            15, 72, width - 15, 72,
            fill=BORDER
        )

    def line(self, x1, y1, x2, y2,
             color=CYAN, width=5):

        self.create_line(
            x1, y1, x2, y2,
            fill=color,
            width=width,
            capstyle=tk.ROUND,
            joinstyle=tk.ROUND
        )

    def joint(self, x, y, radius=7, color=CYAN):

        self.create_oval(
            x-radius, y-radius,
            x+radius, y+radius,
            fill=color,
            outline=TEXT,
            width=1
        )

    def draw(self):
        pass


# ============================================================
# HUMANOID ROBOT
# 12-DOF ARTICULATED MODEL
# ============================================================

class HumanoidCanvas(RobotCanvas):

    def __init__(self, parent, state):

        super().__init__(
            parent,
            "01 / HUMANOID",
            "12-DOF ARTICULATED ROBOT"
        )

        self.state = state

    def draw(self):

        self.draw_header()

        w = self.winfo_width()
        h = self.winfo_height()

        cx = w / 2
        cy = h * 0.31

        s = min(w / 400, h / 520, 1.0)

        head_r = 19 * s

        # Head.

        self.create_oval(
            cx-head_r,
            cy-head_r,
            cx+head_r,
            cy+head_r,
            outline=CYAN,
            width=3
        )

        # Neck.

        neck_y = cy + 25*s

        self.line(
            cx, cy+head_r,
            cx, neck_y,
            MUTED, 5*s
        )

        # Torso.

        shoulder_y = neck_y + 12*s
        hip_y = shoulder_y + 125*s

        self.create_polygon(
            cx-35*s, shoulder_y,
            cx+35*s, shoulder_y,
            cx+26*s, hip_y,
            cx-26*s, hip_y,
            fill=PANEL_ALT,
            outline=CYAN,
            width=2
        )

        # Torso center.

        self.line(
            cx, shoulder_y+8*s,
            cx, hip_y-5*s,
            BORDER, 2
        )

        # Arms.

        for side, prefix, sign in (
            ("LEFT", "l", -1),
            ("RIGHT", "r", 1)
        ):

            shoulder_pitch = self.state.values.get(
                prefix + "_shoulder_pitch", 0
            )

            shoulder_roll = self.state.values.get(
                prefix + "_shoulder_roll", 0
            )

            elbow = self.state.values.get(
                prefix + "_elbow", 0
            )

            sx = cx + sign*35*s
            sy = shoulder_y + 8*s

            # Arm direction.

            upper_angle = (
                math.pi/2
                + shoulder_pitch
                + sign*shoulder_roll
            )

            ex, ey = point(
                sx, sy,
                65*s,
                upper_angle
            )

            forearm_angle = (
                upper_angle + elbow
            )

            hx, hy = point(
                ex, ey,
                58*s,
                forearm_angle
            )

            self.line(sx, sy, ex, ey, BLUE, 10*s)
            self.line(ex, ey, hx, hy, CYAN, 8*s)

            self.joint(sx, sy, 7*s)
            self.joint(ex, ey, 6*s, ORANGE)
            self.joint(hx, hy, 5*s, GREEN)

            self.create_text(
                hx, hy+16*s,
                text=side,
                fill=MUTED,
                font=("Segoe UI", 7)
            )

        # Legs.

        for prefix, sign in (("l", -1), ("r", 1)):

            hip = self.state.values.get(
                prefix + "_hip_pitch", 0
            )

            knee = self.state.values.get(
                prefix + "_knee", 0
            )

            ankle = self.state.values.get(
                prefix + "_ankle_pitch", 0
            )

            lx = cx + sign*16*s

            hip_angle = math.pi/2 + hip

            kx, ky = point(
                lx, hip_y,
                88*s,
                hip_angle
            )

            knee_angle = hip_angle + knee

            ax, ay = point(
                kx, ky,
                83*s,
                knee_angle
            )

            foot_angle = knee_angle + ankle

            fx, fy = point(
                ax, ay,
                29*s,
                foot_angle
            )

            self.line(lx, hip_y, kx, ky, BLUE, 13*s)
            self.line(kx, ky, ax, ay, CYAN, 11*s)
            self.line(ax, ay, fx, fy, GREEN, 9*s)

            self.joint(lx, hip_y, 7*s)
            self.joint(kx, ky, 6*s, ORANGE)
            self.joint(ax, ay, 5*s, GREEN)

        flags = self.state.flags("humanoid")
        if flags:
            self.create_text(cx, h - 100 * s, text="\n".join(flags),
                             fill=RED if "OBSTACLE_AVOIDANCE_ACTIVE" in flags else GREEN,
                             font=("Consolas", 10, "bold"))
        # Ground.
        self.create_line(
            cx-135*s,
            h-75*s,
            cx+135*s,
            h-75*s,
            fill=BORDER,
            width=2
        )

        self.create_text(
            cx, h-48*s,
            text="HUMANOID KINEMATIC VIEW",
            fill=MUTED,
            font=("Segoe UI", 8)
        )


# ============================================================
# 6-DOF ROBOTIC ARM
# ============================================================

class ArmCanvas(RobotCanvas):
    """3/4 view of the arm in metres, using the engine's planar kinematics."""
    UPPER, FORE, SHOULDER, TOOL, BOX = 0.425, 0.392, 0.089, 0.10, 0.09
    HOME = {"shoulder_pan": 0.0, "shoulder_lift": -1.57, "elbow": 1.57,
            "wrist_1": -1.57}

    def __init__(self, parent, state):
        super().__init__(parent, "02 / ROBOTIC ARM", "6-DOF WAREHOUSE PICK AND PLACE")
        self.state = state

    def draw(self):
        self.draw_header()
        w, h = self.winfo_width(), self.winfo_height()
        scale = max(60.0, min(w / 1.35, (h - 190) / 0.95))
        cx, ground = w * 0.45, h - 125

        def screen(x, y, z):
            return (cx + scale * (0.3 * x - y), ground - scale * (z + 0.35 * x))

        scene = self.state.scenes.get("arm_6dof", {})
        q = {n: self.state.values.get(n, v) for n, v in self.HOME.items()}
        pan = q["shoulder_pan"]
        upper = -q["shoulder_lift"]
        fore = upper - q["elbow"]
        tool = -(q["shoulder_lift"] + q["elbow"] + q["wrist_1"])
        tool = -abs(tool)       # wrist_1 keeps the gripper pointing down

        def at(radius, z):
            return screen(radius * math.cos(pan), radius * math.sin(pan), z)

        r1 = self.UPPER * math.cos(upper)
        z1 = self.SHOULDER + self.UPPER * math.sin(upper)
        r2 = r1 + self.FORE * math.cos(fore)
        z2 = z1 + self.FORE * math.sin(fore)
        r3 = r2 + self.TOOL * math.cos(tool)
        z3 = z2 + self.TOOL * math.sin(tool)

        # Floor markers for the pick and drop zones.
        for key, label, color in (("pick", "PICK", GREEN), ("place", "DROP ZONE", ORANGE)):
            if key in scene:
                x, y, _ = scene[key]
                u, v = screen(x, y, 0.0)
                self.create_oval(u - 32, v - 12, u + 32, v + 12, outline=color,
                                 dash=(5, 3), width=2)
                self.create_text(u, v + 24, text=label, fill=color,
                                 font=("Segoe UI", 8, "bold"))

        points = [screen(0, 0, 0), at(0, self.SHOULDER), at(r1, z1), at(r2, z2), at(r3, z3)]
        bu, bv = points[0]
        self.create_oval(bu - 36, bv - 12, bu + 36, bv + 12, fill="#25364D",
                         outline=CYAN, width=2)
        for i, (color, width) in enumerate(((MUTED, 18), (BLUE, 15), (CYAN, 11), (GREEN, 7))):
            self.line(*points[i], *points[i + 1], color, width)
        for p, radius, color in zip(points[1:4], (11, 9, 7), (PURPLE, ORANGE, ORANGE)):
            self.joint(*p, radius, color)

        holding = scene.get("gripper") == "closed"
        tu, tv = points[-1]
        if "box" in scene:      # the box rides the gripper while it is closed
            if holding:
                u, v = tu, tv + scale * self.BOX / 2
            else:
                x, y, z = scene["box"]
                u, v = screen(x, y, z - self.BOX / 2)
            half = scale * self.BOX / 2
            self.create_rectangle(u - half, v - half, u + half, v + half,
                                  fill=GREEN, outline=TEXT, width=2)
        gap = 7 if holding else 14
        for side in (-1, 1):
            self.line(tu + side * gap, tv - 8, tu + side * gap, tv + 10, TEXT, 4)

        held = bool(self.state.flags("arm_6dof"))
        self.create_text(20, h - 65, anchor="w", font=("Consolas", 10, "bold"),
                         fill=RED if held else CYAN,
                         text="HOLD: OBSTACLE IN RANGE" if held
                         else f"STAGE: {scene.get('stage') or '-'}")
        self.create_text(20, h - 40, anchor="w", font=("Consolas", 9), fill=MUTED,
                         text=f"GRIPPER: {scene.get('gripper', '-').upper()}   "
                              f"PAN {math.degrees(pan):+.0f}°")


# ============================================================
# WHEELED ROVER
# DIFFERENTIAL DRIVE TOP-DOWN SIMULATION
# ============================================================

class RoverCanvas(RobotCanvas):
    """Top-down world view drawn from the engine's pose and obstacle data."""

    def __init__(self, parent, state):
        super().__init__(parent, "03 / WHEELED ROVER", "TOP-DOWN / OBSTACLE AVOIDANCE")
        self.state = state
        self.trail = []

    def draw(self):
        self.draw_header()
        w, h = self.winfo_width(), self.winfo_height()
        scene = self.state.scenes.get("wheeled_rover", {})
        x, y, heading = scene.get("pose", [0.0, 0.0, 0.0])
        scale = max(40.0, min((h - 210) / 3.3, w / 2.6))

        def screen(wx, wy):         # forward is up, left is left
            return (w / 2 - wy * scale, h - 110 - wx * scale)

        for i in range(-6, 7):
            u = w / 2 + i * 0.5 * scale
            self.create_line(u, 73, u, h - 80, fill="#1A293B")
        for i in range(0, 9):
            v = screen(i * 0.5, 0)[1]
            if v > 73:
                self.create_line(0, v, w, v, fill="#1A293B")

        if "box_xy" in scene:
            u, v = screen(*scene["box_xy"])
            ring = 0.45 * scale
            self.create_oval(u - ring, v - ring, u + ring, v + ring,
                             outline=GREEN, dash=(3, 5))
            self.create_rectangle(u - 14, v - 14, u + 14, v + 14, fill=GREEN,
                                  outline=TEXT, width=2)
            self.create_text(u, v - 24, text="TARGET BOX", fill=GREEN,
                             font=("Segoe UI", 8, "bold"))

        # A jump back to the origin means the demo restarted.
        if self.trail and math.hypot(x - self.trail[-1][0], y - self.trail[-1][1]) > 0.5:
            self.trail = []
        if not self.trail or math.hypot(x - self.trail[-1][0], y - self.trail[-1][1]) > 0.02:
            self.trail = (self.trail + [(x, y)])[-400:]
        if len(self.trail) > 1:
            self.create_line(*[c for p in self.trail for c in screen(*p)],
                             fill=BLUE, width=2)

        active = "OBSTACLE_AVOIDANCE_ACTIVE" in self.state.flags("wheeled_rover")
        for ox, oy, radius in scene.get("obstacles", []):
            u, v = screen(ox, oy)
            size = radius * scale
            self.create_oval(u - size, v - size, u + size, v + size,
                             fill=RED if active else ORANGE, outline=TEXT, width=2)

        px, py = screen(x, y)
        ring = 0.60 * scale
        self.create_oval(px - ring, py - ring, px + ring, py + ring,
                         outline=RED if active else BORDER, dash=(4, 4))

        def body(forward, left):
            return screen(x + forward * math.cos(heading) - left * math.sin(heading),
                          y + forward * math.sin(heading) + left * math.cos(heading))

        corners = [body(a, b) for a, b in
                   ((-0.2, -0.17), (0.2, -0.17), (0.2, 0.17), (-0.2, 0.17))]
        self.create_polygon([c for p in corners for c in p], fill="#1C3853",
                            outline=CYAN, width=3)
        for side in (-0.21, 0.21):
            self.line(*body(-0.12, side), *body(0.12, side), MUTED, 6)
        self.create_line(px, py, *body(0.24, 0), fill=GREEN, width=4, arrow=tk.LAST)

        if active:
            status, color = "OBSTACLE_AVOIDANCE_ACTIVE", RED
        elif "LOAD_TRANSFER_READY" in self.state.flags("wheeled_rover"):
            status, color = "LOAD_TRANSFER_READY", GREEN
        else:
            status, color = "PATH CLEAR", CYAN
        self.create_text(20, h - 65, text=status, fill=color, anchor="w",
                         font=("Consolas", 10, "bold"))
        self.create_text(20, h - 40, anchor="w", font=("Consolas", 9), fill=MUTED,
                         text=f"HEADING {math.degrees(heading):+.0f}°   "
                              f"L {self.state.left_wheel:.1f}  R {self.state.right_wheel:.1f} rad/s")


# ============================================================
# MAIN APPLICATION
# ============================================================

class DOVisualizer:

    def __init__(self, root):

        self.root = root

        self.root.title(APP_NAME)

        self.root.geometry(
            f"{WIDTH}x{HEIGHT}"
        )

        self.root.minsize(1000, 650)

        self.root.configure(bg=BG)

        self.receiver = None

        self.state = MotorState()

        self.running = True

        self.connected = False

        self.packet_age = 0

        self.last_sequence = 0

        self.build_interface()

        self.connect_udp()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.shutdown
        )

        self.root.after(16, self.update_loop)

    # --------------------------------------------------------
    # INTERFACE
    # --------------------------------------------------------

    def build_interface(self):

        # Main header.

        header = tk.Frame(
            self.root,
            bg=BG,
            height=90
        )

        header.pack(
            fill="x",
            padx=20,
            pady=(12, 5)
        )

        tk.Label(
            header,
            text="DO",
            bg=BG,
            fg=CYAN,
            font=("Segoe UI", 29, "bold")
        ).pack(side="left")

        tk.Label(
            header,
            text="ROBOTICS VISUALIZER",
            bg=BG,
            fg=TEXT,
            font=("Segoe UI", 17, "bold")
        ).pack(side="left", padx=12)

        self.connection_label = tk.Label(
            header,
            text="● CONNECTING",
            bg=BG,
            fg=ORANGE,
            font=("Segoe UI", 10, "bold")
        )

        self.connection_label.pack(
            side="right",
            padx=12
        )

        # Status bar.

        status = tk.Frame(
            self.root,
            bg=PANEL_ALT,
            height=48
        )

        status.pack(
            fill="x",
            padx=20,
            pady=5
        )

        self.seq_label = self.make_status(
            status,
            "SEQ",
            "0"
        )

        self.safety_label = self.make_status(status, "SAFETY", "WAITING")

        self.packet_label = self.make_status(
            status,
            "PACKETS",
            "0"
        )

        self.error_label = self.make_status(
            status,
            "ERRORS",
            "0"
        )

        # E-stop banner.

        self.estop_frame = tk.Frame(
            self.root,
            bg=RED,
            height=42
        )

        self.estop_label = tk.Label(
            self.estop_frame,
            text="⚠ EMERGENCY STOP ACTIVE",
            bg=RED,
            fg="white",
            font=("Segoe UI", 12, "bold")
        )

        self.estop_label.pack(
            expand=True
        )

        # Robot panels.

        self.panels = panels = tk.Frame(
            self.root,
            bg=BG
        )

        panels.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=12
        )

        panels.grid_columnconfigure(
            0, weight=1
        )

        panels.grid_columnconfigure(
            1, weight=1
        )

        panels.grid_columnconfigure(
            2, weight=1
        )

        panels.grid_rowconfigure(
            0, weight=1
        )

        self.humanoid = HumanoidCanvas(
            panels,
            self.state
        )

        self.arm = ArmCanvas(
            panels,
            self.state
        )

        self.rover = RoverCanvas(
            panels,
            self.state
        )

        self.humanoid.grid(
            row=0, column=0,
            sticky="nsew",
            padx=(0, 6)
        )

        self.arm.grid(
            row=0, column=1,
            sticky="nsew",
            padx=6
        )

        self.rover.grid(
            row=0, column=2,
            sticky="nsew",
            padx=(6, 0)
        )

        # Bottom instructions.

        footer = tk.Frame(
            self.root,
            bg=PANEL_ALT
        )

        footer.pack(
            fill="x",
            padx=20,
            pady=(0, 15)
        )

        tk.Label(
            footer,
            text=(
                "RUN: py do_engine.py --demo"
            ),
            bg=PANEL_ALT,
            fg=GREEN,
            font=("Consolas", 10, "bold")
        ).pack(
            side="left",
            padx=15,
            pady=12
        )

        tk.Label(
            footer,
            text="UDP 127.0.0.1:9090",
            bg=PANEL_ALT,
            fg=MUTED,
            font=("Consolas", 9)
        ).pack(
            side="right",
            padx=15
        )

    def make_status(self, parent, name, value):

        frame = tk.Frame(
            parent,
            bg=PANEL_ALT
        )

        frame.pack(
            side="left",
            padx=20,
            pady=7
        )

        tk.Label(
            frame,
            text=name,
            bg=PANEL_ALT,
            fg=MUTED,
            font=("Segoe UI", 8, "bold")
        ).pack(side="left")

        label = tk.Label(
            frame,
            text=value,
            bg=PANEL_ALT,
            fg=CYAN,
            font=("Consolas", 10, "bold")
        )

        label.pack(
            side="left",
            padx=8
        )

        return label

    # --------------------------------------------------------
    # UDP CONNECTION
    # --------------------------------------------------------

    def connect_udp(self):

        try:

            self.receiver = UDPReceiver(
                UDP_HOST,
                UDP_PORT
            )

            self.connection_label.config(
                text="● UDP LISTENING",
                fg=GREEN
            )

        except OSError as error:

            self.receiver = None

            self.connection_label.config(
                text="● UDP ERROR",
                fg=RED
            )

            print(
                "UDP connection error:",
                error
            )

    # --------------------------------------------------------
    # LIVE UPDATE
    # --------------------------------------------------------

    def update_loop(self):
        if not self.running:
            return
        try:
            packets = self.receiver.receive() if self.receiver else {}
            for packet in packets.values():
                try:
                    self.state.update(packet)
                except (ValueError, TypeError, AttributeError):
                    self.receiver.errors += 1
            self.packet_age = 0 if packets else self.packet_age + 1
            if self.receiver:
                live = self.receiver.received and self.packet_age <= 60
                self.connection_label.config(
                    text="● LIVE DATA" if live else "● WAITING FOR DATA",
                    fg=GREEN if live else ORANGE)
                self.packet_label.config(text=str(self.receiver.received))
                self.error_label.config(text=str(self.receiver.errors))
            self.seq_label.config(text=str(self.state.seq))
            alerts = self.state.alerts()
            self.safety_label.config(
                text="  ".join(alerts) or ("CLEAR" if self.state.scenes else "WAITING"),
                fg=RED if "OBSTACLE_AVOIDANCE_ACTIVE" in alerts else GREEN)
            if self.state.estop:
                if not self.estop_frame.winfo_ismapped():
                    self.estop_frame.pack(fill="x", padx=20, pady=5, before=self.panels)
            elif self.estop_frame.winfo_ismapped():
                self.estop_frame.pack_forget()
            for canvas in (self.humanoid, self.arm, self.rover):
                canvas.draw()
        except (tk.TclError, ValueError, TypeError, KeyError) as error:
            print("Visualizer update error:", error)
        self.root.after(33, self.update_loop)

    # --------------------------------------------------------
    # CLEAN SHUTDOWN
    # --------------------------------------------------------

    def shutdown(self):

        self.running = False

        if self.receiver:

            self.receiver.close()

        self.root.destroy()


# ============================================================
# ENTRY POINT
# ============================================================

def main():

    root = tk.Tk()

    app = DOVisualizer(root)

    root.mainloop()


if __name__ == "__main__":
    main()
