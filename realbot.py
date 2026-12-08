#!/usr/bin/env python3
"""The REAL LocomotionBot behind the dashboard: same command() / state() as dashboard.SimBot, but every
command goes to locobotd on the bot (http://<bot>:8080) and every reading comes back from it.

    python dashboard.py --real                 drive the real bot
    python dashboard.py --real --watch         watch only: show the real bot, refuse anything that moves it
    python dashboard.py --real --counts-per-mm 12.3 --rail-sign -1    once the rail encoder is measured

The four MuJoCo views show the model posed from the bot's readings (a live mirror; no physics).
Angles <-> servo counts use the calibration in reach.py (measured 2026-12-07/08); the gripper opening uses
its measured jaw-gap line (38 mm at 940).

Rail: the bot only knows encoder counts since `zero`. Zero it with the bot in the MIDDLE of the rail, so the
dashboard's rail bar and the 3D views line up. Until the encoder scale is measured (--counts-per-mm), the
position shown assumes 10 counts/mm and `f`/`r <mm>` are refused; jog works (speed slider -> PWM).
CAUTION: the header shows when the limit switches are OFF (they were once) - then watch the rail ends when jogging.
"""
import json, math, threading, time, urllib.error, urllib.request
import mujoco
import reach as R

GRIP_MAX_MM = 38.0               # jaw gap at 940
JOINT_SPEED = 150                # counts/s for dial moves
SEND_PERIOD = 0.12               # s: dial/slider targets are sent at most this often (latest value wins)
PWM_MIN, PWM_MAX = 40, 255       # the Nano's drive PWM range
JOG_MS = 400                     # each jog burst; the page repeats it every 150 ms while the button is held
PLACEHOLDER_CPM = 10.0

HELP = """    f <mm> / r <mm>     move along the rail by that much (needs --counts-per-mm)
    jog f|r <m/s>       move while a button is held (speed slider -> PWM 40..255)
    stop                stop the rail
    estop               stop everything: rail, smooth arm move, cancel the dashboard's own moves
    speed <mm/s>        slider value; sets the jog PWM
    j1..j5 <deg>        move an arm joint (model angles, as the dials)
    grip <0-100>        gripper opening, percent of 38 mm
    gripf               grip with force detection (the bot's /grip)
    release             open the gripper fully
    park                the bot's park pose (slow), then torque off
    rail on|off         servo power (off parks the arm first)
    arm / disarm / clear    the Nano's drive state (it must be ARMED to drive)
    switches on|off     use / ignore the rail's limit switches (off = watch the rail ends yourself;
                        they come back ON after any Nano reset)
    hold / limp yes     torque on all joints / torque OFF (the arm drops: support it first)
    zero                zero the rail encoder (do it with the bot mid-rail)
    status              everything the bot reports
    help"""


class RealBot:
    def __init__(self, host, model, data, counts_per_mm=None, rail_sign=1.0, watch=False):
        self.base = "http://%s:8080" % host
        self.host = host
        self.model, self.data = model, data
        self.lock = threading.Lock()
        self.watch = watch
        self.cpm = counts_per_mm
        self.rail_sign = rail_sign
        self.qadr = {n: model.jnt_qposadr[model.joint(n).id] for n in
                     ["bot_x", "claw_r", "claw_l", "jaw_r", "jaw_l", "link2_r", "link2_l"] + [R.CAL[s][0] for s in R.CAL]}
        self.rail_home = float(model.body("bot").pos[0])
        self.rail_range = tuple(model.jnt_range[model.joint("bot_x").id])
        # what the bot last told us
        self.online, self.error = False, "connecting"
        self.status, self.cal, self.joints_raw, self.pos = {}, {}, {}, {}
        # what we asked for
        self.targets = {}                 # sid -> count last commanded (dials / gripper)
        self.pending = {}                 # sid -> count waiting to be sent
        self.speed_mm = 60.0
        self.busy = None                  # name of a long operation in progress (park, grip, rail move...)
        self.cancel = threading.Event()
        self.grip_result, self.gripping = None, False
        self.log_lines, self.log_seq, self.last_refusal = [], 0, 0.0
        mujoco.mj_resetDataKeyframe(model, data, 0)
        threading.Thread(target=self._poll, daemon=True).start()
        threading.Thread(target=self._sender, daemon=True).start()
        self.log("REAL BOT at %s%s. Type `help`." % (self.base, " - WATCH ONLY, nothing will move" if watch else ""))
        if counts_per_mm is None:
            self.log("Rail encoder scale not set (--counts-per-mm): positions assume %g counts/mm; f/r <mm> refused." % PLACEHOLDER_CPM)

    # ---------------- talking to locobotd ----------------
    def _req(self, path, body=None, timeout=3.0):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method="GET" if body is None else "POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:                 # 409 = refused (limits, rail off), 400 = bad request
            try:
                return e.code, json.loads(e.read() or b"{}")
            except Exception:
                return e.code, {"error": str(e)}

    def _poll(self):
        n = 0
        while True:
            try:
                _, st = self._req("/status", timeout=1.5)
                if n % 30 == 0 or not self.cal:
                    _, c = self._req("/arm_cal", timeout=1.5)
                    self.cal = c.get("cal", {})
                if st.get("rail") and n % 2 == 0:            # servos only answer with the rail on
                    _, a = self._req("/arm_state", timeout=1.5)
                    self.joints_raw = a.get("joints", {})
                    for sid, p in (a.get("pos") or {}).items():
                        if p is not None:
                            self.pos[int(sid)] = p
                with self.lock:
                    self.status, self.online, self.error = st, True, ""
            except Exception as e:                           # bot off, Wi-Fi down, daemon restarting
                with self.lock:
                    if self.online:
                        self.log("Lost the bot: %s" % e)
                    self.online, self.error = False, str(e)
            n += 1
            time.sleep(0.1)

    def _sender(self):
        """Send the latest dial / gripper targets, at most every SEND_PERIOD."""
        while True:
            time.sleep(SEND_PERIOD)
            with self.lock:
                todo, self.pending = self.pending, {}
            for sid, cnt in todo.items():
                path, body = ("/gripper", {"pos": cnt, "speed": JOINT_SPEED}) if sid == 5 else \
                             ("/arm_goto", {"id": sid, "pos": cnt, "speed": JOINT_SPEED})
                try:
                    code, out = self._req(path, body)
                    if code != 200:
                        self.log("Bot refused %s %d: %s" % ("gripper" if sid == 5 else "joint %d" % sid, cnt, out.get("error", code)))
                except Exception as e:
                    self.log("Could not send to the bot: %s" % e)

    def _background(self, name, fn):
        if self.busy:
            return "Busy with %s - wait, or `estop`." % self.busy
        self.busy = name
        self.cancel.clear()

        def run():
            try:
                fn()
            except Exception as e:
                self.log("%s failed: %s" % (name, e))
            finally:
                self.busy = None
        threading.Thread(target=run, daemon=True).start()
        return ""

    # ---------------- conversions ----------------
    def cpm_used(self):
        return self.cpm or PLACEHOLDER_CPM

    def x_m(self):
        enc = (self.status.get("nano") or {}).get("enc")
        return 0.0 if enc is None else self.rail_sign * enc / self.cpm_used() / 1000.0

    def pwm(self):
        f = max(0.0, min(1.0, (self.speed_mm - 5) / 125.0))
        return int(round(PWM_MIN + f * (PWM_MAX - PWM_MIN)))

    def limits(self, sid):
        c = self.cal.get(str(sid)) or {}
        return c.get("min", 0), c.get("max", 1023)

    @staticmethod
    def grip_pct(count):
        return max(0.0, min(100.0, 100 * R.grip_gap_mm(count) / GRIP_MAX_MM))

    def nano(self):
        return self.status.get("nano") or {}

    # ---------------- the dashboard's interface ----------------
    def log(self, text):
        for line in str(text).splitlines() or [""]:
            self.log_seq += 1
            self.log_lines.append((self.log_seq, line))
        del self.log_lines[:-300]

    def step(self, dt):
        """No physics: pose the model from the latest readings (eased, so it doesn't jump)."""
        m, d = self.model, self.data
        with self.lock:
            want = {R.CAL[sid][0]: R.angle(sid, self.pos[sid]) for sid in R.CAL if sid in self.pos}
            if 5 in self.pos:
                gap = R.grip_gap_mm(self.pos[5])
                want["claw_r"] = max(0.0, min(0.542, math.asin(max(-1.0, min(1.0, (gap - 2.0) / 70.0)))))
            x = self.x_m()
            want["bot_x"] = max(self.rail_range[0], min(self.rail_range[1], x))
            for name, v in want.items():
                cur = float(d.qpos[self.qadr[name]])
                d.qpos[self.qadr[name]] = cur + (v - cur) * 0.4
            c = d.qpos[self.qadr["claw_r"]]
            for n, r in (("claw_l", 1), ("jaw_r", -1), ("jaw_l", -1), ("link2_r", 1), ("link2_l", 1)):
                d.qpos[self.qadr[n]] = r * c
            mujoco.mj_forward(m, d)

    def state(self, since=0):
        with self.lock:
            joints = []
            for sid, (label, name) in enumerate((("J1", "base"), ("J2", "shoulder"), ("J3", "elbow"),
                                                 ("J4", "wrist roll"), ("J5", "wrist pitch"))):
                lo, hi = sorted(math.degrees(R.angle(sid, c)) for c in self.limits(sid))
                now = math.degrees(R.angle(sid, self.pos[sid])) if sid in self.pos else 0.0
                tgt = math.degrees(R.angle(sid, self.targets[sid])) if sid in self.targets else now
                joints.append({"label": label, "name": name, "deg": now, "target": tgt, "min": lo, "max": hi})
            nano = self.nano()
            g = self.joints_raw.get("5") or {}
            x = self.x_m()
            s = {"mode": ("real bot - watch only" if self.watch else "real bot") if self.online else "real bot - OFFLINE",
                 "real": {"online": self.online, "error": self.error, "rail_power": bool(self.status.get("rail")),
                          "nano": nano.get("state", "?"), "fault": nano.get("fault"), "enc": nano.get("enc"),
                          "link": nano.get("link"), "limit_switches": nano.get("limit_switches"),
                          "pack_v": self.status.get("pack_v"), "busy": self.busy, "watch": self.watch,
                          "rail_scale": "measured" if self.cpm else "assumed %g counts/mm" % PLACEHOLDER_CPM},
                 "camera_url": getattr(self, "camera_url", ""),
                 "x_mm": x * 1000, "rail_mm": [r * 1000 for r in self.rail_range],
                 "moving": bool(nano.get("moving")),
                 "speed_mm_s": self.speed_mm, "speed_text": "PWM %d" % self.pwm(),
                 "joints": joints,
                 "grip_pct": self.grip_pct(self.pos[5]) if 5 in self.pos else 0.0,
                 "grip_target_pct": self.grip_pct(self.targets.get(5, self.pos.get(5, 940))),
                 "force_n": float(g.get("load") or 0), "force_text": "load %s" % g.get("load", "-"),
                 "detected": bool(self.grip_result and self.grip_result.get("touched")), "gripping": self.gripping}
        s["log"] = [{"n": n, "t": t} for n, t in self.log_lines if n > since]
        return s

    def command(self, line, echo=True):
        if echo:
            self.log("> " + line)
        try:
            out = self._command(line.strip())
        except (ValueError, IndexError):
            out = "Could not read that. Type `help`."
        except Exception as e:
            out = "Error talking to the bot: %s" % e
        if out and echo:
            self.log(out)
        return out or ""

    MOVES = {"f", "r", "jog", "j1", "j2", "j3", "j4", "j5", "grip", "gripf", "release", "park", "rail", "arm", "hold", "limp", "zero", "switches"}

    def _command(self, line):
        w = line.split()
        if not w:
            return ""
        c = w[0].lower()
        if c == "help":
            return HELP
        if c == "status":
            return self._status_text()
        if c == "reset":
            return "`reset` is for the simulation. On the real bot: `estop`, `park`, `rail off`."
        if c in ("stop", "estop"):                           # always allowed, even in watch mode or when busy
            self.cancel.set()
            with self.lock:
                self.pending = {}
            self._req("/stop", {"quick": True})
            if c == "estop":
                self._req("/arm_stop", {})
                return "STOP: rail stopped, smooth arm move ended (the arm holds where it is)."
            return "Rail stopped."
        if c == "speed":
            self.speed_mm = max(5.0, min(130.0, float(w[1])))
            return "Jog speed %.0f (PWM %d)." % (self.speed_mm, self.pwm())
        if c in self.MOVES or (c == "disarm") or (c == "clear"):
            if self.watch and c not in ("disarm",):
                return "Watch only: `%s` not sent. Restart without --watch to drive the bot." % c
            if not self.online:
                return "The bot is not answering (%s)." % self.error[:80]
        if c == "jog":
            if self.nano().get("state") != "ARMED":
                if time.time() - self.last_refusal > 2:
                    self.last_refusal = time.time()
                    self.log("Can't drive: the Nano is %s, not ARMED. Press ARM (or type `arm`)%s." % (
                        self.nano().get("state", "?"), "; `clear` first - fault %s" % self.nano().get("fault") if self.nano().get("fault") else ""))
                return ""
            if self.busy:
                return ""
            d = "F" if w[1] == "f" else "R"
            self._req("/drive", {"dir": d, "pwm": self.pwm(), "ms": JOG_MS, "quick": True})
            return ""
        if c in ("f", "r"):
            if not self.cpm:
                return "Rail distance needs the encoder scale: restart with --counts-per-mm <n>. Use the jog buttons for now."
            if self.nano().get("state") != "ARMED":
                return "The Nano is %s, not ARMED: `arm` first." % self.nano().get("state", "?")
            mm = float(w[1])
            return self._background("rail move", lambda: self._rail_move(mm if c == "f" else -mm)) or \
                "Moving %s %.0f mm..." % ("forward" if c == "f" else "in reverse", mm)
        if len(c) == 2 and c[0] == "j" and c[1] in "12345":
            sid = int(c[1]) - 1
            want = math.radians(float(w[1]))
            cnt = int(round(R.count(sid, want)))
            lo, hi = self.limits(sid)
            got = max(lo, min(hi, cnt))
            with self.lock:
                self.targets[sid], self.pending[sid] = got, got
            note = "" if got == cnt else " (the bot's limit %d..%d; asked for %d)" % (lo, hi, cnt)
            return "J%d -> %.1f deg = count %d%s." % (sid + 1, math.degrees(R.angle(sid, got)), got, note)
        if c == "grip":
            pct = max(0.0, min(100.0, float(w[1])))
            cnt = int(round(R.grip_count(pct / 100 * GRIP_MAX_MM)))
            lo, hi = self.limits(5)
            got = max(lo, min(hi, cnt))
            with self.lock:
                self.targets[5], self.pending[5] = got, got
                self.grip_result = None
            return "Gripper -> %.0f mm (count %d)%s." % (R.grip_gap_mm(got), got, "" if got == cnt else " - limited by the bot's %d..%d" % (lo, hi))
        if c == "release":
            return self._command("grip 100")
        if c == "gripf":
            def run():
                self.gripping = True
                try:
                    lo, _ = self.limits(5)
                    code, out = self._req("/grip", {"pos": lo, "rise": 80, "squeeze": 2}, timeout=30)
                    if code != 200:
                        self.log("Grip refused: %s" % out.get("error", code)); return
                    self.grip_result = out
                    p = out.get("pos")
                    if out.get("touched"):
                        self.log("Grip: touched at count %s = %.0f mm between the jaws (load %s), holding." % (p, R.grip_gap_mm(p or 0), out.get("load")))
                    else:
                        self.log("Grip: closed to %s, nothing detected." % p)
                    if p is not None:
                        self.targets[5] = p
                finally:
                    self.gripping = False
            return self._background("grip", run) or "Grip with force detection: closing..."
        if c == "park":
            def run():
                code, out = self._req("/arm_park", {}, timeout=60)
                self.log("Parked (torque off)." if code == 200 else "Park refused: %s" % out.get("error", code))
                with self.lock:
                    self.targets = {}
            return self._background("park", run) or "Parking (slow)..."
        if c == "rail":
            on = w[1].lower() == "on"
            def run():
                code, out = self._req("/rail", {"on": on, "soft": True}, timeout=60)
                self.log("Servo power %s%s." % ("ON" if out.get("rail") else "OFF", ", servos %s" % out.get("servos") if out.get("rail") else "")
                         if code == 200 else "Rail power refused: %s" % out.get("error", code))
            return self._background("servo power", run) or ("Servo power on..." if on else "Parking and switching servo power off...")
        if c == "switches":
            if len(w) < 2 or w[1].lower() not in ("on", "off"):
                return "`switches off` ignores the rail's limit switches, `switches on` uses them again."
            on = w[1].lower() == "on"
            code, out = self._req("/switches", {"on": on})
            if code != 200:
                return "Limit switches: refused (%s)." % out.get("error", code)
            return ("Limit switches ON." if on else
                    "Limit switches OFF: nothing stops the bot at the rail ends now - jog slowly and watch them.")
        if c in ("arm", "disarm", "clear"):
            code, out = self._req("/" + c, {})
            return "Nano: %s" % (" ".join(out.get("reply") or []) or "sent %s" % c.upper())
        if c == "hold":
            code, out = self._req("/arm_hold", {})
            return "Torque on, holding." if code == 200 else "Refused: %s" % out.get("error", code)
        if c == "limp":
            if len(w) < 2 or w[1] != "yes":
                return "`limp yes` switches the torque OFF on every joint: the arm drops. Support it first."
            code, out = self._req("/arm_limp", {})
            with self.lock:
                self.targets = {}
            return "Torque off." if code == 200 else "Refused: %s" % out.get("error", code)
        if c == "zero":
            self._req("/zero", {})
            return "Rail encoder zeroed: this is now the middle of the rail in the dashboard."
        return "Unknown command `%s`. Type `help`." % c

    def _rail_move(self, mm):
        """Closed loop on the encoder: short drive bursts until within 2 mm."""
        start = self.nano().get("enc")
        goal = start + self.rail_sign * mm * self.cpm
        deadline, first = time.time() + 60, True
        while not self.cancel.is_set() and time.time() < deadline:
            enc = self.nano().get("enc")
            left = (goal - enc) * self.rail_sign / self.cpm           # mm still to go, + = forward
            if abs(left) < 2:
                break
            if not first and (left > 0) != (mm > 0):
                break                                                 # overshot
            pwm = max(PWM_MIN + 5, min(self.pwm(), int(PWM_MIN + abs(left) * 2)))
            self._req("/drive", {"dir": "F" if left > 0 else "R", "pwm": pwm, "ms": 250, "quick": True})
            time.sleep(0.2)
            if first:
                moved = (self.nano().get("enc") - start) * self.rail_sign
                if moved * mm < 0:
                    self._req("/stop", {"quick": True})
                    self.log("The encoder counts the other way: restart with --rail-sign %g." % -self.rail_sign)
                    return
                first = False
        self._req("/stop", {"quick": True})
        enc = self.nano().get("enc")
        self.log("Rail move done: %+.0f mm (%s)." % ((enc - start) * self.rail_sign / self.cpm,
                                                     "cancelled" if self.cancel.is_set() else "arrived"))

    def _status_text(self):
        st, nano = self.status, self.nano()
        if not self.online:
            return "Bot not answering: %s" % self.error
        lines = ["Nano %s, fault %s, encoder %s (%+.0f mm, %s), limit switches %s, link %s" % (
                     nano.get("state"), nano.get("fault"), nano.get("enc"), self.x_m() * 1000,
                     "measured scale" if self.cpm else "assumed scale", {0: "OFF", 1: "on"}.get(nano.get("limit_switches"), "?"), nano.get("link")),
                 "Servo power %s, servos %s, pack %s V, up %s s" % ("on" if st.get("rail") else "OFF", st.get("servos"), st.get("pack_v"), st.get("uptime"))]
        for sid in range(6):
            j = self.joints_raw.get(str(sid)) or {}
            if sid < 5:
                ang = "%6.1f deg" % math.degrees(R.angle(sid, j["pos"])) if j.get("pos") is not None else "   -   "
            else:
                ang = "%4.0f mm   " % R.grip_gap_mm(j["pos"]) if j.get("pos") is not None else "   -   "
            lines.append("  %d %-12s count %4s  %s  load %4s  %sV  %s C  limits %s..%s" % (
                sid, ["base", "shoulder", "elbow", "wrist roll", "wrist pitch", "gripper"][sid], j.get("pos", "-"), ang,
                j.get("load", "-"), j.get("volt", "-"), j.get("temp", "-"), j.get("min", "-"), j.get("max", "-")))
        return "\n".join(lines)
