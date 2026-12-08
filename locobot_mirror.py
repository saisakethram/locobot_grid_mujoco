#!/usr/bin/env python3
"""Live 3D mirror of the real LocomotionBot in the MuJoCo viewer.

Runs on the laptop. It asks locobotd (on the bot) where the arm joints and the rail encoder are,
about ten times a second, and poses the MuJoCo model to match. Nothing is simulated and nothing
is sent to the bot: this only watches.

    python locobot_mirror.py                      follow the bot at http://locobot:8080
    python locobot_mirror.py --align              start in align mode (see below)
    python locobot_mirror.py --host 192.168.1.61 --counts-per-mm 12.5 --rail-sign -1

Needs:  pip install mujoco      and the model file. Without --model it looks next to this file for
model_rail.xml (the single rail as built), then model_fleet.xml, model_fleet_real_arm.xml, model_fleet_ideal_arm.xml.

Which model: the one that matches the real arm has the wrist ROLL before the PITCH (joints
j4_wrist_roll, j5_wrist_pitch). The archived "ideal arm" model has them the other way round
(j4_wrist_pitch, j5_wrist_roll); the mirror still runs on it, but the wrist will look wrong
whenever both wrist joints are away from centre, because the real arm is not built that way.

ALIGNING THE 3D ARM TO THE REAL ONE
While the viewer is open, type commands in this terminal window and press Enter:

    align          stop following; the 3D arm stays put so you can pose it
    1 +10          turn joint 1 by +10 degrees   (ids: 0 base, 1 shoulder, 2 elbow, 3 wrist roll, 4 wrist pitch)
    1 -5           turn joint 1 by -5 degrees
    1 =30          put joint 1 at exactly 30 degrees
    set            "the 3D arm now looks exactly like the real arm" - remember this pair (align mode only)
    follow         follow the real arm again, using what `set` recorded
    show           print the current mapping for every joint
    reset          forget all alignment and go back to the built-in mapping
    cam            switch the camera between following the bot and free (so you can pan)
    quit

Built in: the per-joint calibration measured 2026-12-07/08 (see JOINT_MAP). Alignment is only needed if
that drifts. One `set` (with the real arm at park, say) fixes each joint's offset.
A second `set` with the real arm in a clearly different pose also fixes each joint's direction and
scale (degrees per count), for every joint that moved at least 40 counts between the two.
The alignment is saved in mirror_align.json next to this file and loaded on the next start.
(If the viewer's own Joint sliders move the 3D arm on your MuJoCo version, you can pose with those
in align mode instead of typing; `set` records whatever pose is on screen.)

Rail position: the bot only knows encoder counts since the last zero (`loco zero`). The mirror puts
the bot at the model's starting point when the count is 0 and moves it by  counts / counts-per-mm.
"""
import argparse, json, math, os, queue, sys, threading, time, urllib.request

GRIP_ZERO, GRIP_MM_PER_COUNT = 296, 0.0591                      # real jaw gap mm = 0.0591 * (count - 296), measured 2026-12-08
CLAW_OPEN_RAD = 0.542                                           # model claw joint fully open (38 mm, count 940)
MIN_COUNTS_FOR_SCALE = 40                                       # a joint must move this far between two `set`s

# servo id -> (model joint, count where that joint's angle is 0, degrees per count)
# Measured by eye from commanded counts, arm empty (shoulder includes its ~10% sag): 2026-12-07,
# base 2026-12-08 after the gear was replaced. Same numbers as reach.py. Model angle 0 = arm hanging
# straight; base 0 = arm's plane along the rail, shoulder count down swinging the arm toward F.
# The two wrist names are for the real-arm model; main() swaps them if the model is the ideal-arm one.
JOINT_MAP = {
    0: ("j1_yaw", 518, -0.218),         # count up turns the arm clockwise from above (530 F, 100 W, 925 E)
    1: ("j2_shoulder", 373, 0.180),     # count down swings the arm toward the base heading
    2: ("j3_elbow", 341, 0.203),
    3: ("j4_wrist_roll", 407, 0.201),   # count up turns anticlockwise from above
    4: ("j5_wrist_pitch", 573, 0.225),
}
MODEL_NAMES = ["model_rail.xml", "model_fleet.xml", "model_fleet_real_arm.xml", "model_fleet_ideal_arm.xml"]
NAMES = {0: "base", 1: "shoulder", 2: "elbow", 3: "wrist roll", 4: "wrist pitch"}


class BotFeed:
    """Background thread that keeps the latest readings from locobotd."""

    def __init__(self, host, period=0.1):
        self.base = "http://%s:8080" % host
        self.period = period
        self.pos = {}            # servo id -> count (last good reading)
        self.status = {}
        self.cal = {}
        self.online = False
        self.error = "connecting"
        threading.Thread(target=self._loop, daemon=True).start()

    def _get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=2) as r:
            return json.loads(r.read())

    def _loop(self):
        n = 0
        while True:
            try:
                if n % 50 == 0:                                   # limits and park pose change rarely
                    self.cal = self._get("/arm_cal").get("cal", {})
                self.status = self._get("/status")
                if self.status.get("rail"):                       # servos only answer with the rail on
                    for sid, p in self._get("/arm_state")["pos"].items():
                        if p is not None:
                            self.pos[int(sid)] = p
                self.online, self.error = True, ""
            except Exception as e:                                # bot off, Wi-Fi down, daemon restarting
                self.online, self.error = False, str(e)
            n += 1
            time.sleep(self.period)


class Mapping:
    """Servo counts -> model joint angles. Built-in guess, refined by the points recorded with `set`."""

    def __init__(self, path):
        self.path = path
        self.points = []                                          # [{"counts": {"1": 375, ...}, "angles": {"j2_shoulder": 0.0, ...}}]
        if os.path.exists(path):
            try:
                with open(path) as f:
                    self.points = json.load(f).get("points", [])
                joints = {j for j, _, _ in JOINT_MAP.values()}
                if any(set(pt["angles"]) != joints for pt in self.points):
                    print("%s was made with a different model (other joint names) - ignoring it; align again." % path)
                    self.points = []
            except Exception as e:
                print("could not read %s (%s) - starting without alignment" % (path, e))

    def save(self):
        with open(self.path, "w") as f:
            json.dump({"points": self.points}, f, indent=1)

    def joint(self, sid, park):
        """(reference count, angle at that count, radians per count, how it was obtained) for one servo."""
        joint, zero_count, deg_per_count = JOINT_MAP[sid]
        ref_count, ref_angle, gain, source = float(zero_count), 0.0, math.radians(deg_per_count), "measured"
        if self.points:
            last, first = self.points[-1], self.points[0]
            ref_count, ref_angle, source = float(last["counts"][str(sid)]), last["angles"][joint], "offset from set"
            moved = ref_count - float(first["counts"][str(sid)])
            if len(self.points) >= 2 and abs(moved) >= MIN_COUNTS_FOR_SCALE:
                gain, source = (ref_angle - first["angles"][joint]) / moved, "offset and scale from two sets"
        return ref_count, ref_angle, gain, source

    def angle(self, sid, count, park):
        ref_count, ref_angle, gain, _ = self.joint(sid, park)
        return ref_angle + gain * (count - ref_count)

    def describe(self, park):
        lines = []
        for sid in JOINT_MAP:
            ref_count, ref_angle, gain, source = self.joint(sid, park)
            lines.append("  %d %-11s count %4.0f = %7.1f deg,  %+.3f deg per count (full range %4.0f deg)   [%s]"
                         % (sid, NAMES[sid], ref_count, math.degrees(ref_angle), math.degrees(gain),
                            abs(math.degrees(gain)) * 1023, source))
        return "\n".join(lines)


def summary(feed, shown, aligning):
    nano = feed.status.get("nano") or {}
    if not feed.online:
        return "OFFLINE  (%s)" % feed.error[:60]
    bits = ["ALIGN MODE - arm not following" if aligning else "following",
            "rail %+.0f mm (enc %s)" % (shown.get("bot_x", 0.0) * 1000, nano.get("enc", "-")),
            "nano %s" % nano.get("state", "?"),
            "servo rail %s" % ("on" if feed.status.get("rail") else "OFF - arm pose is the last one seen"),
            "pack %s V (uncalibrated)" % feed.status.get("pack_v")]
    if nano.get("fault"):
        bits.append("FAULT %s" % nano["fault"])
    if nano.get("limit_switches") == 0:
        bits.append("limit switches OFF")
    return "  |  ".join(bits)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Live MuJoCo mirror of the real LocomotionBot")
    ap.add_argument("--host", default="locobot", help="bot hostname or IP (default: locobot)")
    ap.add_argument("--model", default=None, help="MuJoCo model file (default: first of %s next to this script)" % ", ".join(MODEL_NAMES))
    ap.add_argument("--align", action="store_true", help="start in align mode instead of following")
    ap.add_argument("--counts-per-mm", type=float, default=10.0, help="encoder counts per mm of rail travel (placeholder 10)")
    ap.add_argument("--rail-sign", type=float, default=1.0, choices=[1.0, -1.0], help="-1 if the 3D bot moves the wrong way")
    ap.add_argument("--align-file", default=os.path.join(here, "mirror_align.json"))
    ap.add_argument("--headless", type=float, default=0, help="no window: run this many seconds and print (for testing)")
    ap.add_argument("--commands", default="", help="commands to run at start, separated by ';' (same as typing them)")
    a = ap.parse_args()

    import mujoco
    if a.model is None:
        found = [os.path.join(here, n) for n in MODEL_NAMES if os.path.exists(os.path.join(here, n))]
        if not found:
            sys.exit("no model file next to this script (%s) - give one with --model <path>" % ", ".join(MODEL_NAMES))
        a.model = found[0]
    if not os.path.exists(a.model):
        sys.exit("model file not found: %s" % a.model)
    model = mujoco.MjModel.from_xml_path(a.model)
    data = mujoco.MjData(model)
    print("Model: %s" % a.model)

    def has(name):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
    if not has("j4_wrist_roll") and has("j5_wrist_roll") and has("j4_wrist_pitch"):
        JOINT_MAP[3] = ("j5_wrist_roll",) + JOINT_MAP[3][1:]     # ideal-arm model: pitch first, then roll
        JOINT_MAP[4] = ("j4_wrist_pitch",) + JOINT_MAP[4][1:]
        print("NOTE: this is the ideal-arm model (wrist pitch before roll). The real arm is roll before pitch,\n"
              "      so the 3D wrist will not match whenever both wrist joints are off centre.\n"
              "      The model that matches the real arm has joints j4_wrist_roll and j5_wrist_pitch.")
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)               # the "park" pose, if the model has one

    def qadr(name):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            sys.exit("joint %s is not in the model - is this model_fleet_real_arm.xml?" % name)
        return model.jnt_qposadr[jid], model.jnt_range[jid]
    adr, rail_range = {}, (-1.0, 1.0)
    for name in [j for j, _, _ in JOINT_MAP.values()] + ["claw_r", "bot_x"]:
        adr[name], rng = qadr(name)
        if name == "bot_x":
            rail_range = (float(rng[0]), float(rng[1]))
    rail_home = float(data.qpos[adr["bot_x"]])
    # the claw's other joints follow claw_r through equality constraints only when the physics runs;
    # this mirror sets positions directly, so they are set here too
    claw_followers = {"claw_l": 1.0, "jaw_r": -1.0, "jaw_l": -1.0, "link2_r": 1.0, "link2_l": 1.0}
    follower_adr = {n: qadr(n)[0] for n in claw_followers}

    feed = BotFeed(a.host)
    mapping = Mapping(a.align_file)
    state = {"aligning": a.align, "quit": False, "cam_follow": True}
    shown = {}                                                    # what the 3D model is currently showing
    commands = queue.Queue()
    startup = [c.strip() for c in a.commands.split(";") if c.strip()]
    if startup:                                                   # give the first readings a moment to arrive
        threading.Timer(0.8, lambda: [commands.put(c) for c in startup]).start()

    def park():
        return feed.cal.get("park") or {}

    def run_command(line):
        """Runs in the main loop (it owns the model data)."""
        w = line.split()
        if not w:
            return
        c = w[0].lower()
        if c == "align":
            state["aligning"] = True
            print("Align mode: the 3D arm no longer follows. Pose it (e.g. `1 +10`), then `set`, then `follow`.")
        elif c == "follow":
            state["aligning"] = False
            print("Following the real arm.")
        elif c == "set":
            if not state["aligning"]:
                print("Type `align` first and pose the 3D arm to match - while following, `set` would only record\n"
                      "the current mapping.")
                return
            missing = [sid for sid in JOINT_MAP if sid not in feed.pos]
            if missing:
                print("Cannot set: no reading yet for joint(s) %s - is the bot reachable and the servo rail on?" % missing)
                return
            point = {"counts": {str(sid): feed.pos[sid] for sid in JOINT_MAP},
                     "angles": {JOINT_MAP[sid][0]: float(data.qpos[adr[JOINT_MAP[sid][0]]]) for sid in JOINT_MAP}}
            mapping.points.append(point)
            del mapping.points[1:-1]                              # keep the first and the newest point
            mapping.save()
            print("Recorded: 3D pose = real arm at counts %s" % point["counts"])
            print("Mapping now (%d point%s):\n%s" % (len(mapping.points), "" if len(mapping.points) == 1 else "s", mapping.describe(park())))
            if len(mapping.points) == 1:
                print("Offsets are set. For direction and scale too: move the real arm to a clearly different pose,\n"
                      "pose the 3D arm to match, and `set` again.")
        elif c == "reset":
            mapping.points = []
            mapping.save()
            print("Alignment cleared; using the built-in mapping.")
        elif c == "show":
            print(mapping.describe(park()))
        elif c == "cam":
            state["cam_follow"] = not state["cam_follow"]
            print("Camera %s." % ("follows the bot" if state["cam_follow"] else "is free (drag to pan)"))
        elif c in ("quit", "exit", "q"):
            state["quit"] = True
        elif c.isdigit() and int(c) in JOINT_MAP and len(w) == 2:
            if not state["aligning"]:
                print("Type `align` first - while following, the real arm sets the pose.")
                return
            joint = JOINT_MAP[int(c)][0]
            try:
                if w[1].startswith("="):
                    new = math.radians(float(w[1][1:]))
                else:
                    new = float(data.qpos[adr[joint]]) + math.radians(float(w[1]))
            except ValueError:
                print("Use `1 +10`, `1 -5` or `1 =30` (degrees).")
                return
            data.qpos[adr[joint]] = new
            print("  %s now at %.1f deg" % (NAMES[int(c)], math.degrees(new)))
        else:
            print("Commands: align | <id> +deg | <id> -deg | <id> =deg | set | follow | show | reset | cam | quit")

    def step(blend):
        while not commands.empty():
            run_command(commands.get())
        want = {}
        if not state["aligning"]:
            for sid, (joint, _, _) in JOINT_MAP.items():
                if sid in feed.pos:
                    want[joint] = mapping.angle(sid, feed.pos[sid], park())
        if 5 in feed.pos:
            gap = GRIP_MM_PER_COUNT * (feed.pos[5] - GRIP_ZERO)  # model jaw gap = 2 + 70 sin(claw_r) mm
            want["claw_r"] = max(0.0, min(CLAW_OPEN_RAD, math.asin(max(-1.0, min(1.0, (gap - 2.0) / 70.0)))))
        enc = (feed.status.get("nano") or {}).get("enc")
        if enc is not None:
            x = rail_home + a.rail_sign * enc / a.counts_per_mm / 1000.0
            want["bot_x"] = max(rail_range[0], min(rail_range[1], x))
        for name, v in want.items():
            cur = float(data.qpos[adr[name]])
            data.qpos[adr[name]] = cur + (v - cur) * blend        # ease toward the newest reading
        for n, ratio in claw_followers.items():
            data.qpos[follower_adr[n]] = ratio * data.qpos[adr["claw_r"]]
        mujoco.mj_forward(model, data)                            # positions only: no physics, nothing falls
        for name in adr:
            shown[name] = float(data.qpos[adr[name]]) - (rail_home if name == "bot_x" else 0.0)

    if a.headless:
        end = time.time() + a.headless
        while time.time() < end:
            step(1.0)
            time.sleep(0.1)
        print(summary(feed, shown, state["aligning"]))
        print(json.dumps({k: round(v, 3) for k, v in sorted(shown.items())}))
        return

    def console():
        for line in sys.stdin:
            commands.put(line.strip())
    threading.Thread(target=console, daemon=True).start()

    import mujoco.viewer
    bot_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bot")
    print("Mirroring http://%s:8080. Type `align`, `set`, `follow`, `show`, `cam` or `quit` here; close the viewer window to stop." % a.host)
    if mapping.points:
        print("Loaded alignment from %s:\n%s" % (a.align_file, mapping.describe({})))
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.6, 60, -15
        last_line, last_print = "", 0.0
        while viewer.is_running() and not state["quit"]:
            with viewer.lock():                                   # the viewer draws from the same data
                step(0.25)
                if state["cam_follow"]:                           # keep the bot in view as it travels (`cam` toggles)
                    viewer.cam.lookat[:] = data.xpos[bot_body] + [0, 0, -0.35]
            line = summary(feed, shown, state["aligning"])
            try:                                                  # status text in the corner of the window
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  "LocomotionBot", line.replace("  |  ", "\n")))
            except Exception:
                pass                                              # older viewer: the console line below still shows it
            if line != last_line and time.time() - last_print > 2.0:
                print(line)
                last_line, last_print = line, time.time()
            viewer.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    main()