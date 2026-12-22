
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
        self.socket = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM
        )

        self.socket.setblocking(False)

        self.socket.bind((host, port))

        self.last_packet = None
        self.seq = 0
        self.received = 0
        self.errors = 0

    def receive(self):

        latest = None

        while True:
            try:
                data, address = self.socket.recvfrom(65535)

                packet = json.loads(
                    data.decode("utf-8")
                )

                if not isinstance(packet, dict):
                    self.errors += 1
                    continue

                latest = packet
                self.received += 1

            except BlockingIOError:
                break

            except (ValueError, UnicodeDecodeError):
                self.errors += 1
                continue

            except OSError:
                self.errors += 1
                break

        if latest is not None:
            self.last_packet = latest
            self.seq = latest.get("seq", self.received)

        return latest

    def close(self):
        self.socket.close()


# ============================================================
# PACKET PARSER
# Supports nested motor/joint dictionaries.
# ============================================================

class MotorState:

    HUMANOID_NAMES = [
        "l_shoulder_pitch",
        "r_shoulder_pitch",
        "l_shoulder_roll",
        "r_shoulder_roll",
        "l_elbow",
        "r_elbow",
        "l_hip_pitch",
        "r_hip_pitch",
        "l_knee",
        "r_knee",
        "l_ankle_pitch",
        "r_ankle_pitch"
    ]

    ARM_NAMES = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow",
        "wrist"
    ]

    def __init__(self):

        self.values = {}

        self.seq = 0
        self.status = "WAITING"
        self.estop = False

        self.left_wheel = 0.0
        self.right_wheel = 0.0

        self.unit = "rad"

    def flatten(self, data):

        result = {}

        if not isinstance(data, dict):
            return result

        def walk(obj):

            if not isinstance(obj, dict):
                return

            for key, value in obj.items():

                if isinstance(value, dict):
                    walk(value)

                elif isinstance(value, (int, float)):
                    result[str(key)] = value

        walk(data)

        return result

    def update(self, packet):

        if not packet:
            return

        self.seq = packet.get("seq", self.seq)

        self.unit = packet.get(
            "angle_unit",
            packet.get("units", "rad")
        )

        self.estop = bool(
            packet.get(
                "estop",
                packet.get("e_stop", False)
            )
        )

        self.status = str(
            packet.get(
                "status",
                packet.get("robot_status", "ACTIVE")
            )
        ).upper()

        data = {}

        # Collect possible packet layouts.

        for key in (
            "motors",
            "joints",
            "angles",
            "motor_state",
            "joint_states",
            "state"
        ):

            nested = packet.get(key)

            if isinstance(nested, dict):
                data.update(self.flatten(nested))

        data.update(self.flatten(packet))

        # Extract humanoid and robotic arm angles.

        for name in self.HUMANOID_NAMES + self.ARM_NAMES:

            if name in data:
                self.values[name] = angle_radians(
                    data[name],
                    self.unit
                )

        # Rover wheel velocities.

        if "left_wheel" in data:
            self.left_wheel = number(
                data["left_wheel"]
            )

        if "right_wheel" in data:
            self.right_wheel = number(
                data["right_wheel"]
            )

        # Alternative wheel naming.

        if "left_wheel_velocity" in data:
            self.left_wheel = number(
                data["left_wheel_velocity"]
            )

        if "right_wheel_velocity" in data:
            self.right_wheel = number(
                data["right_wheel_velocity"]
            )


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

    def __init__(self, parent, state):

        super().__init__(
            parent,
            "02 / ROBOTIC ARM",
            "6-DOF MULTI-LINK KINEMATICS"
        )

        self.state = state

    def draw(self):

        self.draw_header()

        w = self.winfo_width()
        h = self.winfo_height()

        cx = w/2
        ground = h*0.77

        scale = min(w/400, h/500, 1.0)

        # Ground.

        self.create_line(
            25, ground,
            w-25, ground,
            fill=BORDER,
            width=2
        )

        # Base.

        self.create_oval(
            cx-43*scale,
            ground-18*scale,
            cx+43*scale,
            ground+12*scale,
            fill="#25364D",
            outline=CYAN,
            width=2
        )

        pan = self.state.values.get(
            "shoulder_pan", 0
        )

        lift = self.state.values.get(
            "shoulder_lift", 0
        )

        elbow = self.state.values.get(
            "elbow", 0
        )

        wrist = self.state.values.get(
            "wrist", 0
        )

        # Projection: pan gives a 2.5D perspective shift.

        pan_x = math.sin(pan)*35*scale

        bx = cx + pan_x
        by = ground - 17*scale

        angle1 = -math.pi/2 + lift

        x1, y1 = point(
            bx, by,
            112*scale,
            angle1
        )

        angle2 = angle1 + elbow

        x2, y2 = point(
            x1, y1,
            95*scale,
            angle2
        )

        angle3 = angle2 + wrist

        x3, y3 = point(
            x2, y2,
            65*scale,
            angle3
        )

        # Arm links.

        self.line(bx, by, x1, y1, BLUE, 17*scale)
        self.line(x1, y1, x2, y2, CYAN, 13*scale)
        self.line(x2, y2, x3, y3, GREEN, 9*scale)

        # Joint details.

        self.joint(bx, by, 12*scale, PURPLE)
        self.joint(x1, y1, 10*scale, ORANGE)
        self.joint(x2, y2, 9*scale, ORANGE)
        self.joint(x3, y3, 7*scale, GREEN)

        # End effector.

        claw_angle = angle3

        for sign in (-1, 1):

            ex, ey = point(
                x3, y3,
                22*scale,
                claw_angle + sign*0.45
            )

            self.line(
                x3, y3,
                ex, ey,
                TEXT,
                4*scale
            )

        # Labels.

        labels = [
            ("PAN", pan),
            ("LIFT", lift),
            ("ELBOW", elbow),
            ("WRIST", wrist)
        ]

        y = h-65

        for i, (name, value) in enumerate(labels):

            x = 30 + i*85

            self.create_text(
                x, y,
                text=name,
                fill=MUTED,
                anchor="w",
                font=("Segoe UI", 8)
            )

            self.create_text(
                x, y+17,
                text=f"{math.degrees(value):.1f}°",
                fill=CYAN,
                anchor="w",
                font=("Consolas", 9, "bold")
            )


# ============================================================
# WHEELED ROVER
# DIFFERENTIAL DRIVE TOP-DOWN SIMULATION
# ============================================================

class RoverCanvas(RobotCanvas):

    def __init__(self, parent, state):

        super().__init__(
            parent,
            "03 / WHEELED ROVER",
            "DIFFERENTIAL DRIVE / TOP-DOWN"
        )

        self.state = state

        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0

        self.last_left = 0.0
        self.last_right = 0.0

    def draw(self):

        self.draw_header()

        w = self.winfo_width()
        h = self.winfo_height()

        cx = w/2
        cy = h/2 + 30

        # Grid.

        grid = 35

        for x in range(0, w, grid):

            self.create_line(
                x, 73, x, h,
                fill="#1A293B"
            )

        for y in range(73, h, grid):

            self.create_line(
                0, y, w, y,
                fill="#1A293B"
            )

        # Simulated rover position.

        px = cx + self.x
        py = cy + self.y

        # Keep rover inside canvas.

        px = clamp(px, 45, w-45)
        py = clamp(py, 105, h-55)

        size = 32

        # Rotation.

        angle = self.heading

        def rotate(dx, dy):

            return (
                px + dx*math.cos(angle) - dy*math.sin(angle),
                py + dx*math.sin(angle) + dy*math.cos(angle)
            )

        corners = [
            rotate(-size, -size*0.65),
            rotate(size, -size*0.65),
            rotate(size, size*0.65),
            rotate(-size, size*0.65)
        ]

        flat = []

        for x, y in corners:
            flat.extend([x, y])

        # Rover body.

        self.create_polygon(
            flat,
            fill="#1C3853",
            outline=CYAN,
            width=3
        )

        # Wheels.

        for side in (-1, 1):

            for offset in (-18, 18):

                wx, wy = rotate(
                    offset,
                    side*size*0.65
                )

                self.create_oval(
                    wx-9, wy-5,
                    wx+9, wy+5,
                    fill="#080D17",
                    outline=MUTED,
                    width=2
                )

        # Direction indicator.

        front_x, front_y = rotate(25, 0)

        self.create_line(
            px, py,
            front_x, front_y,
            fill=GREEN,
            width=5,
            arrow=tk.LAST
        )

        # Heading and velocity.

        self.create_text(
            20, h-65,
            text=f"HEADING: {math.degrees(angle)%360:.1f}°",
            fill=CYAN,
            anchor="w",
            font=("Consolas", 10)
        )

        self.create_text(
            20, h-43,
            text=f"L: {self.last_left:.2f}  R: {self.last_right:.2f}",
            fill=MUTED,
            anchor="w",
            font=("Consolas", 9)
        )

    def integrate(self, dt):

        left = self.state.left_wheel
        right = self.state.right_wheel

        self.last_left = left
        self.last_right = right

        # Differential drive.
        #
        # These are normalized visualization units.
        # The visualizer does not control the physical rover.

        linear = (left + right)*0.5
        angular = (right - left)*0.8

        speed_scale = 55

        self.heading += angular*dt

        self.x += (
            math.cos(self.heading)
            * linear
            * speed_scale
            * dt
        )

        self.y += (
            math.sin(self.heading)
            * linear
            * speed_scale
            * dt
        )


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

        self.robot_label = self.make_status(
            status,
            "ROBOT",
            "WAITING"
        )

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

        panels = tk.Frame(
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
                "RUN: py do_engine.py --live "
                "--assume-home --simulate-target"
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

            packet = None

            if self.receiver:

                packet = self.receiver.receive()

            if packet is not None:

                self.state.update(packet)

                self.connected = True

                self.packet_age = 0

                self.connection_label.config(
                    text="● LIVE DATA",
                    fg=GREEN
                )

            else:

                self.packet_age += 1

                if self.packet_age > 60:

                    self.connected = False

                    self.connection_label.config(
                        text="● WAITING FOR DATA",
                        fg=ORANGE
                    )

            # Update status.

            self.seq_label.config(
                text=str(self.state.seq)
            )

            self.robot_label.config(
                text=self.state.status
            )

            self.packet_label.config(
                text=str(
                    self.receiver.received
                    if self.receiver else 0
                )
            )

            self.error_label.config(
                text=str(
                    self.receiver.errors
                    if self.receiver else 0
                )
            )

            # E-stop warning.

            if self.state.estop:

                if not self.estop_frame.winfo_ismapped():

                    self.estop_frame.pack(
                        fill="x",
                        padx=20,
                        pady=5,
                        before=self.root.winfo_children()[2]
                    )

            else:

                if self.estop_frame.winfo_ismapped():
                    self.estop_frame.pack_forget()

            # Rover simulation timestep.

            self.rover.integrate(0.016)

            # Render.

            self.humanoid.draw()
            self.arm.draw()
            self.rover.draw()

        except (tk.TclError, ValueError, TypeError) as error:

            print(
                "Visualizer update error:",
                error
            )

        self.root.after(
            16,
            self.update_loop
        )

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
