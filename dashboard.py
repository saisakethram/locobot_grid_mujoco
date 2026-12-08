#!/usr/bin/env python3
"""LocomotionBot dashboard: camera, rail jog, four live 3D views, joint dials, gripper and a terminal.

    python dashboard.py            then open http://localhost:8090 (it opens by itself)
    python dashboard.py --port 8091 --no-browser
    python dashboard.py --bot 192.168.1.61     if the name `locobot` does not resolve

The Camera panel shows the REAL bot camera when camera_view.py is running on the bot
(python3 ~/locobot/tools/camera_view.py, stream at http://<bot>:8081/stream), and the
simulated camera otherwise; the Bot / Sim buttons above it switch between them.

By default it drives the SIMULATED bot on the single rail (model_rail.xml), with physics running.
    python dashboard.py --real            drives the REAL bot through locobotd (realbot.py; `help` lists its commands)
    python dashboard.py --real --watch    shows the real bot live, refuses anything that would move it
Everything the page does goes through command() and state(), which SimBot and RealBot both have.

The page (dashboard.html) sends plain text commands, the same ones you can type in its terminal:
    f <mm> / r <mm>     move forward / reverse along the rail by that much, at the speed slider's speed
    jog f|r <m/s>       move while a button is held (the page repeats it; it stops by itself if not)
    stop                stop the rail
    speed <mm/s>        rail speed for f / r / jog
    j1..j5 <deg>        move an arm joint (J1 base, J2 shoulder, J3 elbow, J4 wrist roll, J5 wrist pitch)
    grip <0-100>        gripper opening in percent (0 closed, 100 open)
    gripf               grip with force detection: close until the jaws feel something, then hold
    release             open the gripper fully
    park                arm hanging straight, gripper open
    reset               put everything back as at the start (bot mid-rail, cube on its stand)
    status              print where everything is
    help

Angles are in degrees. All are the model joint angles: 0 = arm hanging straight; J1 0 = arm's plane along the rail
(servo count ~530), + = anticlockwise from above (toward W).
In the simulation a 30 mm test cube sits on a stand under the claw, so gripf has something to find.
"""
import argparse, io, json, math, os, threading, time, urllib.request, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np
import mujoco
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
# (label, name, actuator, joint, zero): the dial shows degrees(joint angle - zero)
JOINTS = [("J1", "base", "a1", "j1_yaw", 0.0),
          ("J2", "shoulder", "a2", "j2_shoulder", 0.0),
          ("J3", "elbow", "a3", "j3_elbow", 0.0),
          ("J4", "wrist roll", "a4", "j4_wrist_roll", 0.0),
          ("J5", "wrist pitch", "a5", "j5_wrist_pitch", 0.0)]
CLAW_OPEN = 0.542             # claw joint fully open = real gripper at 940 (38 mm); jaw gap = 2 + 70 sin(claw) mm
MAX_SPEED = 0.13              # m/s, the drive actuator's limit
JOINT_SLEW = math.radians(90) # rad/s: how fast a joint target moves, roughly a real servo
GRIP_CLOSE_RATE = 0.5         # rad/s while closing in gripf
GRIP_DETECT_N = 1.0           # newtons on each jaw pad = "something is there"
GRIP_SQUEEZE = 0.03           # rad past first touch to hold with (about 15 N at the pads)
JOG_TIMEOUT = 0.4             # s: a jog stops unless it is repeated within this
CUBE_HOME = [0.51, 0.0, 0.2452]


def prepare_model(spec):
    """Compile a model for the dashboard: darker grid floor, frame legs/rods in geom group 3 (hidden in the end view)."""
    # darker floor with a 10 cm grid: the plain light floor washes out the camera and top views
    spec.add_texture(name="dash_grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=256, height=256,
                     rgb1=[0.36, 0.37, 0.39], rgb2=[0.31, 0.32, 0.34])
    mat = spec.add_material(name="dash_grid", texrepeat=[15, 15], reflectance=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "dash_grid"
    floor = spec.geom("floor")
    floor.material, floor.rgba = "dash_grid", [1, 1, 1, 1]
    m = spec.compile()
    # the frame's legs and tie rods (world, no contact, not the rail channels)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0 and m.geom_contype[g] == 0 and (
                m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER or np.allclose(m.geom_rgba[g][:3], [0.33, 0.35, 0.38])):
            m.geom_group[g] = 3
    return m


class SimBot:
    """The simulated bot. All access goes through command() and state(); step() runs the physics."""

    def __init__(self, model_path):
        spec = mujoco.MjSpec.from_file(model_path)
        m0 = mujoco.MjModel.from_xml_path(model_path)
        self.has_items = any(m0.body(i).name.startswith("item_") for i in range(m0.nbody))   # model_rack.xml
        if not self.has_items:
            self._add_test_cube(spec)
        self._finish(spec)

    def _add_test_cube(self, spec):
        # a narrow stand (so the jaws pass either side of it) with a 30 mm cube on top, under the claw
        stand = spec.worldbody.add_geom()
        stand.name, stand.type = "test_stand", mujoco.mjtGeom.mjGEOM_BOX
        stand.size, stand.pos, stand.rgba = [0.008, 0.008, 0.115], [0.51, 0, 0.115], [0.55, 0.42, 0.3, 1]
        body = spec.worldbody.add_body()
        body.name, body.pos = "test_cube", CUBE_HOME
        body.add_freejoint()
        cube = body.add_geom()
        cube.name, cube.type = "test_cube", mujoco.mjtGeom.mjGEOM_BOX
        cube.size, cube.mass, cube.rgba = [0.015] * 3, 0.03, [0.85, 0.2, 0.2, 1]
        key = spec.keys[0]
        key.qpos = list(key.qpos) + CUBE_HOME + [1, 0, 0, 0]

    def _finish(self, spec):
        self.model = m = prepare_model(spec)
        self.data = mujoco.MjData(m)
        self.lock = threading.Lock()

        self.act = {a: m.actuator(a).id for a in ["drive_x", "claw"] + [j[2] for j in JOINTS]}
        self.qadr = {n: m.jnt_qposadr[m.joint(n).id] for n in ["bot_x", "claw_r"] + [j[3] for j in JOINTS]}
        self.ctrlrange = {a: tuple(m.actuator_ctrlrange[i]) for a, i in self.act.items()}
        self.rail_range = tuple(m.jnt_range[m.joint("bot_x").id])
        self.rail_home = 0.51
        # the jaw pads, and every geom of the claw itself (pad touching claw is not "something")
        self.pads = [m.geom("pad_r").id, m.geom("pad_l").id]
        grip_body = m.body("gripper").id
        def under_gripper(b):
            while b > 0:
                if b == grip_body:
                    return True
                b = m.body_parentid[b]
            return False
        self.claw_geoms = {g for g in range(m.ngeom) if under_gripper(m.geom_bodyid[g])}

        self.log_lines, self.log_seq = [], 0
        self.speed = 0.06
        self.reset(log=False)
        self.log("Simulation ready: bot mid-rail, arm at park, gripper open, %s. Type `help`." % (
            "rack with bottles (model_rack.xml)" if self.has_items else "test cube under the claw"))

    # ---------------- state ----------------
    def reset(self, log=True):
        with self.lock:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
            self.data.ctrl[self.act["claw"]] = CLAW_OPEN
            for n, ratio in (("claw_r", 1), ("jaw_r", -1), ("link2_r", 1), ("claw_l", 1), ("jaw_l", -1), ("link2_l", 1)):
                self.data.qpos[self.model.jnt_qposadr[self.model.joint(n).id]] = ratio * CLAW_OPEN
            mujoco.mj_forward(self.model, self.data)
            self.target = {j[2]: float(self.data.ctrl[self.act[j[2]]]) for j in JOINTS}
            self.claw_target = CLAW_OPEN
            self.drive = 0.0              # m/s now
            self.jog_until = 0.0
            self.move_to = None           # rail target (m, joint coordinate) for f / r
            self.gripf = None             # "closing" while a force grip runs
            self.detected = False
            self.force, self.force_pair = 0.0, [0.0, 0.0]
        if log:
            self.log("Reset: everything back to the start.")

    def log(self, text):
        for line in str(text).splitlines() or [""]:
            self.log_seq += 1
            self.log_lines.append((self.log_seq, line))
        del self.log_lines[:-300]

    def pad_force(self):
        """Normal force (N) on each jaw pad from anything that is not part of the claw."""
        m, d = self.model, self.data
        f, c6 = [0.0, 0.0], np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            for k, pid in enumerate(self.pads):
                if pid in (con.geom1, con.geom2):
                    other = con.geom2 if con.geom1 == pid else con.geom1
                    if other not in self.claw_geoms:
                        mujoco.mj_contactForce(m, d, i, c6)
                        f[k] += abs(c6[0])
        return f

    def state(self, since=0):
        with self.lock:
            d = self.data
            joints = []
            for label, name, act, jnt, zero in JOINTS:
                lo, hi = self.ctrlrange[act]
                joints.append({"label": label, "name": name,
                               "deg": math.degrees(d.qpos[self.qadr[jnt]] - zero),
                               "target": math.degrees(self.target[act] - zero),
                               "min": math.degrees(lo - zero), "max": math.degrees(hi - zero)})
            x = float(d.qpos[self.qadr["bot_x"]])
            s = {"mode": "simulation", "camera_url": getattr(self, "camera_url", ""),
                 "x_mm": x * 1000, "rail_mm": [r * 1000 for r in self.rail_range],
                 "moving": abs(float(d.qvel[self.model.jnt_dofadr[self.model.joint("bot_x").id]])) > 0.002,
                 "speed_mm_s": self.speed * 1000,
                 "joints": joints,
                 "grip_pct": 100 * float(d.qpos[self.qadr["claw_r"]]) / CLAW_OPEN,
                 "grip_target_pct": 100 * self.claw_target / CLAW_OPEN,
                 "force_n": self.force, "detected": self.detected, "gripping": self.gripf is not None}
        s["log"] = [{"n": n, "t": t} for n, t in self.log_lines if n > since]
        return s

    # ---------------- physics ----------------
    def step(self, dt):
        """Advance the simulation by dt seconds of control (several physics steps)."""
        m, d = self.model, self.data
        with self.lock:
            now = time.time()
            # rail: a held jog, a move by distance, or stop
            if self.move_to is not None:
                err = self.move_to - d.qpos[self.qadr["bot_x"]]
                if abs(err) < 0.0005:
                    self.move_to, self.drive = None, 0.0
                    self._log_locked("Arrived at %+.0f mm." % (d.qpos[self.qadr["bot_x"]] * 1000))
                else:
                    self.drive = math.copysign(max(0.004, min(self.speed, 3 * abs(err))), err)
            elif now > self.jog_until:
                self.drive = 0.0
            d.ctrl[self.act["drive_x"]] = self.drive
            # arm joints: move each servo target toward the dial at a servo-like speed
            for act, tgt in self.target.items():
                cur = d.ctrl[self.act[act]]
                step = max(-JOINT_SLEW * dt, min(JOINT_SLEW * dt, tgt - cur))
                d.ctrl[self.act[act]] = cur + step
            # gripper: force grip closes step by step until the pads feel the object
            if self.gripf == "closing":
                if min(self.force_pair) >= GRIP_DETECT_N:
                    self.claw_target = max(0.0, float(d.qpos[self.qadr["claw_r"]]) - GRIP_SQUEEZE)
                    self.gripf, self.detected = None, True
                    self._log_locked("Grip: object detected at %.0f%% open, holding." % (100 * self.claw_target / CLAW_OPEN))
                elif self.claw_target <= 0.0 and d.qpos[self.qadr["claw_r"]] < 0.02:
                    self.gripf, self.detected = None, False
                    self._log_locked("Grip: closed fully, nothing detected.")
                else:
                    self.claw_target = max(0.0, self.claw_target - GRIP_CLOSE_RATE * dt)
            d.ctrl[self.act["claw"]] = self.claw_target
            for _ in range(max(1, int(round(dt / m.opt.timestep)))):
                mujoco.mj_step(m, d)
            self.force_pair = self.pad_force()
            self.force = sum(self.force_pair) / 2
            if self.detected and min(self.force_pair) < 0.2 and self.gripf is None:
                self.detected = False
                self._log_locked("Grip: lost contact.")

    def _log_locked(self, text):
        self.log(text)

    # ---------------- commands ----------------
    def command(self, line, echo=True):
        if echo:
            self.log("> " + line)
        try:
            out = self._command(line.strip())
        except (ValueError, IndexError):
            out = "Could not read that. Type `help`."
        if out and echo:
            self.log(out)
        return out or ""

    def _command(self, line):
        w = line.split()
        if not w:
            return ""
        c = w[0].lower()
        if c == "help":
            return __doc__.split("The page (dashboard.html)")[1].split("\n\n")[0].split("\n", 1)[1]
        if c in ("f", "r"):
            mm = float(w[1])
            with self.lock:
                x = self.data.qpos[self.qadr["bot_x"]] + (1 if c == "f" else -1) * mm / 1000
                lo, hi = self.rail_range
                self.move_to = max(lo, min(hi, x))
            return "Moving %s %.0f mm%s." % ("forward" if c == "f" else "in reverse", mm,
                                              " (stopping at the end of the rail)" if not lo <= x <= hi else "")
        if c == "jog":
            v = min(MAX_SPEED, abs(float(w[2])))
            with self.lock:
                self.move_to = None
                self.drive = v if w[1] == "f" else -v
                self.jog_until = time.time() + JOG_TIMEOUT
            return ""
        if c in ("stop", "estop"):
            with self.lock:
                self.move_to, self.drive, self.jog_until = None, 0.0, 0.0
                if c == "estop":                      # the arm holds where it is
                    for label, name, act, jnt, zero in JOINTS:
                        self.target[act] = float(self.data.qpos[self.qadr[jnt]])
                    self.gripf = None
            return "Rail stopped." if c == "stop" else "STOP: rail stopped, arm holding where it is."
        if c == "speed":
            self.speed = max(0.005, min(MAX_SPEED, float(w[1]) / 1000))
            return "Rail speed %.0f mm/s." % (self.speed * 1000)
        if len(c) == 2 and c[0] == "j" and c[1] in "12345":
            label, name, act, jnt, zero = JOINTS[int(c[1]) - 1]
            lo, hi = self.ctrlrange[act]
            want = math.radians(float(w[1])) + zero
            got = max(lo, min(hi, want))
            with self.lock:
                self.target[act] = got
            note = "" if got == want else " (limit; asked for %.1f)" % float(w[1])
            return "%s %s -> %.1f deg%s." % (label, name, math.degrees(got - zero), note)
        if c == "grip":
            pct = max(0.0, min(100.0, float(w[1])))
            with self.lock:
                self.gripf, self.detected = None, False
                self.claw_target = CLAW_OPEN * pct / 100
            return "Gripper -> %.0f%% open (%.0f mm between the jaws)." % (pct, 2 + 70 * math.sin(CLAW_OPEN * pct / 100))
        if c == "gripf":
            with self.lock:
                self.gripf, self.detected = "closing", False
            return "Grip with force detection: closing..."
        if c == "release":
            return self._command("grip 100")
        if c == "park":
            with self.lock:
                for label, name, act, jnt, zero in JOINTS:
                    self.target[act] = float(self.model.key_ctrl[0][self.act[act]])   # the model's park pose
                self.gripf, self.detected, self.claw_target = None, False, CLAW_OPEN
            return "Arm to park, gripper open."
        if c in ("rail", "arm", "disarm", "clear", "hold", "limp", "zero"):
            return "`%s` is for the real bot (python dashboard.py --real)." % c
        if c == "reset":
            self.reset(log=False)
            return "Reset: everything back to the start."
        if c == "status":
            s = self.state()
            lines = ["Rail %+.0f mm (travel %.0f..%+.0f), speed %.0f mm/s" % (s["x_mm"], s["rail_mm"][0], s["rail_mm"][1], s["speed_mm_s"])]
            for j in s["joints"]:
                lines.append("%s %-11s %6.1f deg (target %6.1f, range %.0f..%.0f)" % (j["label"], j["name"], j["deg"], j["target"], j["min"], j["max"]))
            lines.append("Gripper %.0f%% open, force %.1f N, %s" % (s["grip_pct"], s["force_n"], "object held" if s["detected"] else "nothing held"))
            return "\n".join(lines)
        return "Unknown command `%s`. Type `help`." % c


# ---------------- 3D views ----------------
def make_views(bot):
    """Name -> function(cam, opt) that points the camera; all follow the bot along the rail."""
    def x():
        return float(bot.data.xpos[bot.model.body("bot").id][0])
    def free(az, el, dist, z, ortho=False):
        def setup(cam, opt):
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [x(), 0, z]
            cam.azimuth, cam.elevation, cam.distance = az, el, dist
            cam.orthographic = ortho
        return setup
    def end(cam, opt):
        free(180, 0, 1.0, 0.6, ortho=True)(cam, opt)
        opt.geomgroup[3] = 0                      # hide the legs and rods, which stand right in front of the arm
    return {"perspective": free(-125, -18, 1.9, 0.6),
            "top": free(90, -89.9, 1.0, 0.6, ortho=True),
            "end": end,
            "side": free(90, 0, 1.25, 0.6, ortho=True)}


class Frames:
    """Latest JPEG of each view, made in the main thread (OpenGL wants one thread)."""

    def __init__(self):
        self.jpeg, self.cond = {}, threading.Condition()

    def put(self, name, img):
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "JPEG", quality=80)
        with self.cond:
            self.jpeg[name] = buf.getvalue()

    def get(self, name):
        with self.cond:
            return self.jpeg.get(name)


def serve(bot, frames, port):
    page = os.path.join(HERE, "dashboard.html")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype, code=200):
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:          # the browser gave up on this request (e.g. the camera probe timed out): nothing to do
                pass

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                with open(page, "rb") as f:
                    self._send(f.read(), "text/html; charset=utf-8")
            elif path.startswith("/frame/"):
                jpg = frames.get(path[len("/frame/"):])
                if jpg:
                    self._send(jpg, "image/jpeg")
                else:
                    self._send(b"no frame yet", "text/plain", 404)
            elif path == "/bot_camera":
                # relay the bot's camera stream, so the browser only ever talks to this server
                # (a browser may not resolve the Tailscale name `locobot` the way Python does)
                url = getattr(bot, "camera_url", "")
                try:
                    up = urllib.request.urlopen(url, timeout=4)
                except Exception as e:
                    return self._send(("bot camera not reachable at %s: %s" % (url, e)).encode(), "text/plain", 502)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", up.headers.get("Content-Type", "multipart/x-mixed-replace; boundary=frame"))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    while True:
                        chunk = up.read1(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                except OSError:                       # page closed or switched to Sim, or the bot stopped streaming
                    pass
                finally:
                    up.close()
            elif path == "/api/state":
                since = int(self.path.split("since=")[1]) if "since=" in self.path else 0
                self._send(json.dumps(bot.state(since)).encode(), "application/json")
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            if self.path != "/api/cmd":
                return self._send(b"not found", "text/plain", 404)
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            out = bot.command(req.get("cmd", ""), echo=not req.get("quiet"))
            self._send(json.dumps({"out": out}).encode(), "application/json")

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def main():
    ap = argparse.ArgumentParser(description="LocomotionBot dashboard: the simulated bot, or the real one with --real")
    ap.add_argument("--model", default=os.path.join(HERE, "model_rail.xml"))
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--fps", type=float, default=15, help="frames per second for each view")
    ap.add_argument("--bot", default="locobot", help="the real bot's hostname or IP, for its camera (default: locobot)")
    ap.add_argument("--camera", default=None,
                    help="live camera stream URL (default: http://<bot>:8081/stream, served by camera_view.py on the bot)")
    ap.add_argument("--real", action="store_true", help="drive the real bot through locobotd at --bot")
    ap.add_argument("--watch", action="store_true", help="with --real: show the bot live but send nothing that moves it")
    ap.add_argument("--counts-per-mm", type=float, default=None, help="with --real: rail encoder counts per mm (unmeasured: leave out)")
    ap.add_argument("--rail-sign", type=float, default=1.0, choices=[1.0, -1.0], help="with --real: -1 if F counts the encoder down")
    a = ap.parse_args()

    if a.real:
        from realbot import RealBot
        model = prepare_model(mujoco.MjSpec.from_file(a.model))
        bot = RealBot(a.bot, model, mujoco.MjData(model), a.counts_per_mm, a.rail_sign, a.watch)
    else:
        bot = SimBot(a.model)
    bot.camera_url = a.camera or "http://%s:8081/stream" % a.bot
    frames = Frames()
    serve(bot, frames, a.port)

    def physics():
        dt, nxt = 1 / 60, time.time()
        while True:
            bot.step(dt)
            nxt += dt
            time.sleep(max(0.0, nxt - time.time()))
            if time.time() - nxt > 0.5:          # fell behind (laptop busy): don't try to catch up
                nxt = time.time()
    threading.Thread(target=physics, daemon=True).start()

    url = "http://localhost:%d" % a.port
    print("Dashboard on %s  (Ctrl+C to stop)" % url)
    if not a.no_browser:
        webbrowser.open(url)

    renderer = mujoco.Renderer(bot.model, 360, 480)
    views = make_views(bot)
    cam = mujoco.MjvCamera()
    try:
        while True:
            t0 = time.time()
            for name, setup in list(views.items()) + [("camera", None)]:
                opt = mujoco.MjvOption()
                with bot.lock:
                    if setup is None:
                        renderer.update_scene(bot.data, camera="down_cam", scene_option=opt)
                    else:
                        setup(cam, opt)
                        renderer.update_scene(bot.data, camera=cam, scene_option=opt)
                frames.put(name, renderer.render())
            time.sleep(max(0.0, 1 / a.fps - (time.time() - t0)))
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
