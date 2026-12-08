#!/usr/bin/env python3
"""Demo "pharmacy rack" designed around the LocomotionBot's reach, checked slot by slot in MuJoCo.

    python rack.py           builds model_rack.xml, rack.json and rack.png, and prints the check

WHY THIS SHAPE. The arm hangs from the rail, so it picks best from ABOVE. Picking from the side (claw level)
was tried and dropped: with the claw level the arm can only move along a thin diagonal strip (1 cm up for
every ~3 cm out), so it can push into a shelf but can't lift a carton and pull it back out. From above, with
the base fixed square to the rail and only the rail moving between slots, the claw has 3-4.5 cm of straight
up-and-down travel at each distance from the centre line (claw within 10 deg of vertical), different
heights at different distances. So the rack is a set of STEPPED ROWS, a tiered riser like the step shelves
used for small items, each row at the height where the arm's up-and-down window is:

    row 0          on the rail's centre line (also the dispensing lane)
    rows +-1..3    ROW_PITCH apart on each side (W = +, E = -), each a step higher than the one inside it

Coordinates as in workspace.py: x along the rail from its R end, y across from the centre line (+ = W), z up
from the floor; metres in code, cm in the printout.

Items: pill bottles, ITEM_D x ITEM_H, upright, SLOT_PITCH apart along the rail (round, so the jaw angle doesn't
matter). The claw grips the top GRIP_FROM_TOP of a bottle: open at 940 (38 mm), close toward 27 mm with force
detection.

For every slot this plans travel -> pre (just above the bottle) -> grasp -> (close) -> lift -> travel and checks
every arm part, and the bottle once it is held, against the rack, the other bottles and the frame legs at each
step of each move. A slot is OK only if every pose is inside the joint limits with MARGIN_DEG to spare and
keeps CLEARANCE from everything it isn't meant to touch.

Not modelled: servo sag at the ends of the ranges (only the straight-down poses were measured; expect the
real arm to be a few mm off, which is most of the window - plan on feedback: force-detect grip, camera), and
the rail's encoder scale (rail_x_mm needs a home and counts per mm).
"""
import json, math, os
import numpy as np
import mujoco
from scipy.optimize import least_squares
import reach as R

HERE = os.path.dirname(os.path.abspath(__file__))
ITEM_D, ITEM_H = 0.030, 0.060      # pill bottle
SLOT_PITCH = 0.07                  # along the rail: 30 mm bottle + 2 x (4 mm gap + 13 mm jaw pad) + margin
SLOT_X = [round(0.12 + SLOT_PITCH * k, 3) for k in range(12)]   # 0.12 .. 0.89 m
ROW_PITCH = 0.07                   # across the rail
ROWS = [0, 1, -1, 2, -2, 3, -3]    # row n is at y = n * ROW_PITCH
BOARD_T = 0.005
BOARD_W = 0.05                     # each row's board: the 30 mm bottle + 10 mm each side (narrower = more room to pass)
RACK_X = (0.05, 0.97)
GRIP_FROM_TOP = 0.016              # claw tip this far below the bottle top (jaw pads are 19 mm long)
ABOVE = 0.005                      # pre-grasp / lift: tip this far above the bottle top
TILT_MAX = 10.0                    # claw may lean this far from vertical (in the arm's plane)
CLEARANCE = 0.003
MARGIN_DEG = 2.0
HEADINGS = (math.pi / 2, -1.53)    # arm square to the rail (base count ~105 / ~920)
TRAVEL = {"j2_shoulder": 1.0, "j3_elbow": 0.8, "j4_wrist_roll": 0.0, "j5_wrist_pitch": 1.0}   # folded up
JOINTS = ["j1_yaw", "j2_shoulder", "j3_elbow", "j4_wrist_roll", "j5_wrist_pitch"]


class Arm:
    def __init__(self, m):
        self.m, self.d = m, mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, self.d, 0)
        self.adr = {j: m.jnt_qposadr[m.joint(j).id] for j in JOINTS + ["bot_x", "claw_r"]}
        self.rng = {j: m.jnt_range[m.joint(j).id] for j in JOINTS + ["bot_x"]}
        self.bot_x0 = m.body("bot").pos[0]
        self.tip, self.grip = m.site("tip").id, m.body("gripper").id
        self.followers = {n: r for n, r in (("claw_l", 1), ("jaw_r", -1), ("jaw_l", -1), ("link2_r", 1), ("link2_l", 1))}
        root = m.body("arm_base").id

        def under(b):
            while b > 0:
                if b == root:
                    return True
                b = m.body_parentid[b]
            return False
        self.arm_geoms = [g for g in range(m.ngeom) if under(m.geom_bodyid[g])]
        self.obstacles = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(("rack_", "item_"))]
        self.legs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
                     and m.geom_size[g][2] > 0.4]
        self._sweep()

    def _sweep(self):
        """Dense table of (shoulder, elbow, tilt) -> in-plane tip (s, z), to start the solver near the answer."""
        mg = math.radians(MARGIN_DEG)
        r2, r3, r5 = self.rng["j2_shoulder"], self.rng["j3_elbow"], self.rng["j5_wrist_pitch"]
        rows = []
        for q2 in np.linspace(r2[0] + mg, r2[1] - mg, 90):
            for q3 in np.linspace(r3[0] + mg, r3[1] - mg, 70):
                for tl in np.radians(np.arange(-TILT_MAX, TILT_MAX + 0.1, 2.5)):
                    q5 = tl - q2 - q3
                    if not (r5[0] + mg <= q5 <= r5[1] - mg):
                        continue
                    self.set({"j1_yaw": math.pi / 2, "j2_shoulder": q2, "j3_elbow": q3, "j4_wrist_roll": 0.0,
                              "j5_wrist_pitch": q5}, self.bot_x0)
                    p = self.d.site_xpos[self.tip]
                    m_ = min(q2 - r2[0], r2[1] - q2, q3 - r3[0], r3[1] - q3, q5 - r5[0], r5[1] - q5)
                    rows.append((p[1], p[2], q2, q3, tl, m_))
        self.table = np.array(rows)

    def set(self, q, bot_x, claw=0.542):
        d = self.d
        for j, v in q.items():
            d.qpos[self.adr[j]] = v
        d.qpos[self.adr["bot_x"]] = bot_x - self.bot_x0
        d.qpos[self.adr["claw_r"]] = claw
        for n, r in self.followers.items():
            d.qpos[self.m.jnt_qposadr[self.m.joint(n).id]] = r * claw
        mujoco.mj_kinematics(self.m, d)

    def planar(self, s, z, seed=None):
        """Shoulder/elbow/pitch for the tip at in-plane (s, z), claw within TILT_MAX of vertical (preferring
        vertical). Returns (joints, margin rad) with the best joint-limit margin, or None."""
        lo = [self.rng[j][0] for j in ("j2_shoulder", "j3_elbow")]
        hi = [self.rng[j][1] for j in ("j2_shoulder", "j3_elbow")]
        tmax = math.radians(TILT_MAX)
        p5 = self.rng["j5_wrist_pitch"]

        def res(v):
            q2, q3, tl = v
            self.set({"j1_yaw": math.pi / 2, "j2_shoulder": q2, "j3_elbow": q3, "j4_wrist_roll": 0.0,
                      "j5_wrist_pitch": tl - q2 - q3}, self.bot_x0)
            p = self.d.site_xpos[self.tip]
            q5 = tl - q2 - q3
            over = max(0.0, p5[0] + 0.035 - q5) + max(0.0, q5 - p5[1] + 0.035)   # keep the pitch inside its range
            return [p[1] - s, p[2] - z, 0.001 * tl, 0.2 * over]

        T = self.table
        near = T[np.hypot(T[:, 0] - s, T[:, 1] - z) < 0.006]
        if not len(near):
            return None
        picks = near[np.argsort(-near[:, 5])[:3]]          # the nearest table points with the most margin
        seeds = ([seed] if seed is not None else []) + [list(p[2:5]) for p in picks]
        best = None
        for x0 in seeds:
            r = least_squares(res, x0, bounds=(lo + [-tmax], hi + [tmax]))
            if math.hypot(r.fun[0], r.fun[1]) > 5e-4:
                continue
            q2, q3, tl = r.x
            q = {"j2_shoulder": q2, "j3_elbow": q3, "j5_wrist_pitch": tl - q2 - q3, "j4_wrist_roll": 0.0}
            margin = min(min(q[j] - self.rng[j][0], self.rng[j][1] - q[j]) for j in ("j2_shoulder", "j3_elbow", "j5_wrist_pitch"))
            if best is None or margin > best[1]:
                best = (q, margin, list(r.x))
            if seed is not None and x0 is seed:
                break                                    # warm start: stay on the same branch (no jumps)
        return best

    def solve(self, x, y, z, seed=None, heading=None):
        """Claw (nearly) straight down with its tip at (x, y, z), arm square to the rail. Best joint margin wins.
        Returns (bot_x, joints, margin deg, seed for the next nearby solve) or None."""
        best = None
        for h in (HEADINGS if heading is None else (heading,)):
            s = y / math.sin(h)
            bot_x = x - s * math.cos(h)
            if not (self.rng["bot_x"][0] <= bot_x - self.bot_x0 <= self.rng["bot_x"][1]):
                continue
            r = self.planar(s, z, None if seed is None or seed[0] != h else seed[1])
            if r is None:
                continue
            q, margin, raw = r
            q["j1_yaw"] = h
            if best is None or margin > best[2]:
                best = (bot_x, q, math.degrees(margin), (h, raw))
        return best

    def clearance(self, skip=(), carried=None):
        """Smallest gap (m) from the arm (and a carried geom) to the rack, bottles and legs; sets self.pair."""
        m, d = self.m, self.d
        best, ft = 0.01, np.zeros(6)     # only near misses matter; with a large search distance MuJoCo's
        self.pair = None                 # box-box distance can wrongly come back as 0
        movers = self.arm_geoms + ([carried] if carried is not None else [])
        pos = d.geom_xpos[movers]
        for g2 in self.obstacles + self.legs:
            if g2 in skip or g2 == carried:
                continue
            if np.min(np.linalg.norm(pos - d.geom_xpos[g2], axis=1)) > 0.25 + m.geom_rbound[g2]:
                continue
            for g1 in movers:
                dist = mujoco.mj_geomDistance(m, d, g1, g2, 0.01, ft)
                if dist < best:
                    best, self.pair = dist, (m.geom(g1).name or "arm geom %d (%s)" % (g1, m.body(m.geom_bodyid[g1]).name), m.geom(g2).name or "leg")
        return best


def row_windows(arm):
    """For each row: (heading, lowest, highest tip height in m) of the longest up-and-down line the claw can
    follow at x mid-rail without the arm changing heading or jumping between joint configurations."""
    out = {}
    zs = np.arange(0.22, 0.37, 0.002)
    for n in ROWS:
        y = n * ROW_PITCH
        best = None
        for h in HEADINGS:
            reached = -1.0
            for z_start in zs[::3]:                    # start anywhere, then walk up keeping the same branch
                if z_start <= reached:
                    continue                           # inside a line already walked: it can only be shorter
                r = arm.solve(0.51, y, z_start, heading=h)
                if not r or r[2] < MARGIN_DEG:
                    continue
                seed, z1, prev = r[3], z_start, r[1]
                for z in zs[zs > z_start]:
                    r2 = arm.solve(0.51, y, z, seed, heading=h)
                    if not r2 or r2[2] < MARGIN_DEG or max(abs(r2[1][j] - prev[j]) for j in JOINTS) > 0.15:
                        break
                    seed, z1, prev = r2[3], z, r2[1]
                reached = z1
                if best is None or z1 - z_start > best[2] - best[1]:
                    best = (h, z_start, z1)
        out[n] = best
    return out


def layout(tops):
    """Boards (name, centre, half size) and bottles (name, centre, row) from each row's bottle-top height."""
    boards, items = [], []
    L, cx = RACK_X[1] - RACK_X[0], (RACK_X[0] + RACK_X[1]) / 2
    for n, top in tops.items():
        tag = "R0" if n == 0 else ("W%d" % n if n > 0 else "E%d" % -n)
        plate = top - ITEM_H
        y = n * ROW_PITCH
        boards.append(("rack_%s" % tag, (cx, y, plate - BOARD_T / 2), (L / 2, BOARD_W / 2, BOARD_T / 2)))
        for ex in RACK_X:                               # end panels, floor to board
            boards.append(("rack_%s_end%d" % (tag, ex > 0.5), (ex + (0.0025 if ex < 0.5 else -0.0025), y, plate / 2 - BOARD_T / 2),
                           (0.0025, BOARD_W / 2, plate / 2 - BOARD_T / 2)))
        if n == 0:
            continue                                    # row 0 is the dispensing lane: kept empty
        for k, x in enumerate(SLOT_X):
            items.append(("item_%s_%02d" % (tag, k + 1), (x, y, plate + ITEM_H / 2), n))
    return boards, items


def build_model(boards, items, path_xml):
    spec = mujoco.MjSpec.from_file(os.path.join(HERE, "model_rail.xml"))
    wb = spec.worldbody
    for name, c, h in boards:
        g = wb.add_geom()
        g.name, g.type, g.size, g.pos = name, mujoco.mjtGeom.mjGEOM_BOX, list(h), list(c)
        g.rgba = [0.80, 0.68, 0.50, 1] if "end" not in name else [0.70, 0.58, 0.42, 1]
    palette = {1: [0.85, 0.30, 0.30, 1], 2: [0.25, 0.55, 0.85, 1], 3: [0.35, 0.70, 0.40, 1]}
    for name, c, n in items:
        b = wb.add_body()
        b.name, b.pos = name, list(c)
        b.add_freejoint()
        g = b.add_geom()
        g.name, g.type, g.size, g.mass = name, mujoco.mjtGeom.mjGEOM_CYLINDER, [ITEM_D / 2, ITEM_H / 2, 0], 0.02
        g.rgba = palette[abs(n)]
    for x in (0.30, 0.51, 0.72):                        # dispensing spots on row 0
        g = wb.add_geom()
        g.name, g.type = "dispense_%d" % round(x * 100), mujoco.mjtGeom.mjGEOM_CYLINDER
        g.size, g.pos = [0.022, 0.0006, 0], [x, 0, boards[0][1][2] + BOARD_T / 2 + 0.0006]
        g.rgba, g.contype, g.conaffinity = [0.95, 0.85, 0.2, 1], 0, 0
    key = spec.keys[0]                                  # park = the travel pose: hanging straight hits the rack
    m0 = mujoco.MjModel.from_xml_path(os.path.join(HERE, "model_rail.xml"))
    qpos, ctrl = list(key.qpos), list(key.ctrl)
    for j, v in TRAVEL.items():
        qpos[m0.jnt_qposadr[m0.joint(j).id]] = v
        ctrl[m0.actuator("a%d" % (JOINTS.index(j) + 1)).id] = v
    for name, c, n in items:
        qpos += list(c) + [1, 0, 0, 0]
    key.qpos, key.ctrl = qpos, ctrl
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1600, 1200
    model = spec.compile()
    with open(path_xml, "w") as f:
        f.write(spec.to_xml())
    return model


def row_plan(arm, n, top, h):
    """Joint poses for one row at x mid-rail (every slot in the row uses the same ones, shifted along the rail)."""
    y = n * ROW_PITCH
    pts = {"pre": top + ABOVE, "grasp": top - GRIP_FROM_TOP}
    line = np.linspace(pts["pre"], pts["grasp"], 6)
    sols, seed = [], None
    for z in line:
        r = arm.solve(0.51, y, z, seed, heading=h)
        if r is None:
            return None
        sols.append(r); seed = r[3]
    return sols                                        # pre ... grasp (lift = the same line backwards)


def check_slot(arm, item, sols):
    name, c, n = item
    dx = c[0] - 0.51
    g_item = arm.m.geom(name).id
    b_item = arm.m.body(name).id
    jq = arm.m.jnt_qposadr[arm.m.body_jntadr[b_item]]
    home = arm.d.qpos[jq:jq + 7].copy()
    pre, grasp = sols[0], sols[-1]
    worst = []
    rel_p, Tg = np.zeros(3), [None, None]
    h0 = pre[1]["j1_yaw"]
    travel_options = [dict(TRAVEL, j1_yaw=h) for h in [h0] + [h for h in HEADINGS if h != h0]]

    def sweep(qa, qb, order, claw, carried=None, label=""):
        out = []
        for q in joint_path(qa, qb, order):
            arm.set(q, pre[0] + dx, claw=claw)
            if carried is not None:
                place_item()
            out.append((label, arm.clearance(carried=carried), arm.pair))
        return out

    def place_item():
        p = arm.d.xpos[arm.grip] + arm.d.xmat[arm.grip].reshape(3, 3) @ rel_p
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (arm.d.xmat[arm.grip].reshape(3, 3) @ Tg[1].T).ravel())
        arm.d.qpos[jq:jq + 3], arm.d.qpos[jq + 3:jq + 7] = p, quat
        mujoco.mj_kinematics(arm.m, arm.d)

    orders = {}
    tried = [(tq, o) for tq in travel_options for o in ORDERS]
    for k, (tq, order) in enumerate(tried):              # travel -> pre, claw open: first clear way in
        w = sweep(tq, pre[1], order, 0.542, label="travel->pre (%s)" % order)
        if min(g for _, g, _ in w) >= CLEARANCE or k == len(tried) - 1:
            worst += w; orders["in"] = order; orders["travel_in_base"] = int(round(R.count(0, tq["j1_yaw"])))
            break
    for r in sols[1:]:                                   # down onto the bottle, claw open (the jaws go round it)
        arm.set(r[1], r[0] + dx)
        worst.append(("pre->grasp", arm.clearance(skip={g_item}), arm.pair))
    # now holding it: the bottle moves with the gripper
    arm.set(grasp[1], grasp[0] + dx, claw=0.38)
    Tg[0], Tg[1] = arm.d.xpos[arm.grip].copy(), arm.d.xmat[arm.grip].reshape(3, 3).copy()
    rel_p[:] = Tg[1].T @ (np.array(c) - Tg[0])
    own_board = arm.m.geom("rack_" + name.split("_")[1]).id
    for r in sols[::-1][1:]:                             # lift back up the same line (off its own board)
        arm.set(r[1], r[0] + dx, claw=0.38); place_item()
        worst.append(("lift", arm.clearance(skip={own_board}, carried=g_item), arm.pair))
    for k, (tq, order) in enumerate(tried):              # pre -> travel carrying the bottle: first clear way out
        w = sweep(pre[1], tq, LEAVE[order], 0.38, carried=g_item, label="lift->travel (%s)" % LEAVE[order])
        if min(g for _, g, _ in w) >= CLEARANCE or k == len(tried) - 1:
            worst += w; orders["out"] = LEAVE[order]; orders["travel_out_base"] = int(round(R.count(0, tq["j1_yaw"])))
            break
    arm.d.qpos[jq:jq + 7] = home
    mujoco.mj_kinematics(arm.m, arm.d)
    problems = []
    bad = [(w, g, p) for w, g, p in worst if g < CLEARANCE]
    if bad:
        problems.append("%s: %.1f mm between %s and %s" % (bad[0][0], bad[0][1] * 1000, bad[0][2][0], bad[0][2][1]))
    margin = min(r[2] for r in sols)
    if margin < MARGIN_DEG:
        problems.append("only %.1f deg from a joint limit" % margin)
    return problems, min(g for _, g, _ in worst), margin, orders


ORDERS = ("together", "shoulder_last", "shoulder_first")
LEAVE = {"together": "together", "shoulder_last": "shoulder_first", "shoulder_first": "shoulder_last"}   # mirror image


def joint_path(qa, qb, order, n=12):
    """Joint dicts from qa to qb. together: all joints at once. shoulder_last: the others first, then the
    shoulder. shoulder_first: the shoulder first, then the others."""
    if order == "together":
        return [{j: qa[j] + (qb[j] - qa[j]) * k / n for j in JOINTS} for k in range(n + 1)]
    first = [j for j in JOINTS if j != "j2_shoulder"] if order == "shoulder_last" else ["j2_shoulder"]
    mid = {j: (qb[j] if j in first else qa[j]) for j in JOINTS}
    return joint_path(qa, mid, "together", n // 2) + joint_path(mid, qb, "together", n // 2)[1:]


def counts(bot_x, q):
    return {"rail_x_mm": round(bot_x * 1000, 1),
            "servo": {str(sid): int(round(R.count(sid, q[R.CAL[sid][0]]))) for sid in R.CAL}}


def main():
    arm0 = Arm(mujoco.MjModel.from_xml_path(os.path.join(HERE, "model_rail.xml")))
    print("Up-and-down window for the claw at each row (tip height, arm square to the rail, claw within %.0f deg of vertical):" % TILT_MAX)
    win = row_windows(arm0)
    need = ABOVE + GRIP_FROM_TOP
    tops, heading = {}, {}
    for n in ROWS:
        w = win[n]
        if w is None or w[2] - w[1] < need + 0.002:
            print("  row %+d (y %+5.1f cm): %s - too small, left out" % (n, n * ROW_PITCH * 100, "none" if w is None else "%.1f cm" % ((w[2] - w[1]) * 100)))
            continue
        heading[n] = w[0]
        w = w[1:]
        mid = (w[0] + w[1]) / 2                         # centre the pick's stroke in the window
        tops[n] = round(mid + (GRIP_FROM_TOP - ABOVE) / 2, 4)
        print("  row %+d (y %+5.1f cm): tip %.1f..%.1f cm (%.1f cm, need %.1f) -> bottle tops at %.1f cm, board top %.1f cm" % (
            n, n * ROW_PITCH * 100, w[0] * 100, w[1] * 100, (w[1] - w[0]) * 100, need * 100, tops[n] * 100, (tops[n] - ITEM_H) * 100))

    boards, items = layout(tops)
    model = build_model(boards, items, os.path.join(HERE, "model_rack.xml"))
    arm = Arm(model)
    arm.set(dict(TRAVEL, j1_yaw=math.pi / 2), 0.51)
    low = min(arm.d.geom_xpos[g][2] - model.geom_rbound[g] for g in arm.arm_geoms)
    print("Travel pose: lowest arm part ~%.0f cm up; highest bottle top %.0f cm" % (low * 100, max(tops.values()) * 100))

    plans = {n: row_plan(arm, n, top, heading[n]) for n, top in tops.items() if n != 0}
    print("\nChecking %d slots: every pose of travel -> pre -> grasp -> lift -> travel, holding the bottle on the way out..." % len(items))
    slots, rows = [], {}
    for it in items:
        name, c, n = it
        sols = plans[n]
        if sols is None:
            problems, gap, margin, orders = ["out of reach"], None, None, {}
        else:
            problems, gap, margin, orders = check_slot(arm, it, sols)
        rows.setdefault(n, []).append((not problems, gap, margin))
        if problems:
            print("  %-12s NOT OK: %s" % (name, "; ".join(problems)))
        dx = c[0] - 0.51
        slots.append({"slot": name[5:], "row": n, "item_centre_mm": [round(v * 1000, 1) for v in c],
                      "ok": not problems, "problems": problems,
                      "min_clearance_mm": None if gap is None else round(gap * 1000, 1),
                      "joint_margin_deg": None if margin is None else round(margin, 1),
                      "joint_order": orders,
                      "gripper": {"open": int(round(R.grip_count(38))), "close_to": int(round(R.grip_count(27)))},
                      "steps": {} if sols is None else {"pre": counts(sols[0][0] + dx, sols[0][1]),
                                                        "grasp": counts(sols[-1][0] + dx, sols[-1][1]),
                                                        "lift": counts(sols[0][0] + dx, sols[0][1])}})
    print("\n  row   y (cm)  board top  slots OK   min clearance  min joint margin")
    for n in sorted(rows, key=lambda v: (abs(v), -v)):
        v = rows[n]
        gaps = [g for _, g, _ in v if g is not None]
        mars = [mm for _, _, mm in v if mm is not None]
        print("  %+d    %+5.1f    %5.1f     %2d/%-2d    %5.1f mm       %4.1f deg" % (
            n, n * ROW_PITCH * 100, (tops[n] - ITEM_H) * 100, sum(o for o, _, _ in v), len(v),
            min(gaps) * 1000 if gaps else float("nan"), min(mars) if mars else float("nan")))
    travel_counts = {str(sid): int(round(R.count(sid, TRAVEL[R.CAL[sid][0]]))) for sid in (1, 2, 3, 4)}
    with open(os.path.join(HERE, "rack.json"), "w") as f:
        json.dump({"note": "Demo pharmacy rack for the LocomotionBot, from rack.py. rail_x_mm = arm base axis along the "
                           "rail from the rail's R end (needs a home and the encoder scale). Servo counts are commanded "
                           "counts (calibration 2026-12-07/08). Move to the travel pose before every rail move.",
                   "travel_pose_servo": travel_counts, "bottle_mm": [ITEM_D * 1000, ITEM_H * 1000],
                   "rows": {str(n): {"y_mm": n * ROW_PITCH * 1000, "board_top_mm": round((t - ITEM_H) * 1000, 1)} for n, t in tops.items()},
                   "boards": [{"name": nm, "centre_mm": [round(v * 1000, 1) for v in c], "size_mm": [round(2 * v * 1000, 1) for v in h]}
                              for nm, c, h in boards], "slots": slots}, f, indent=1)
    nok = sum(s["ok"] for s in slots)
    print("\n%d of %d slots OK.  Wrote model_rack.xml and rack.json" % (nok, len(slots)))
    draw(model, arm, boards, items, tops, slots, plans)


def draw(model, arm, boards, items, tops, slots, plans):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pick = next((s for s in slots if s["row"] == 3 and s["ok"] and s["slot"].endswith("06")), None) or next((s for s in slots if s["ok"]), None)

    def render(setup, size, pose=None):
        d = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, d, 0)
        if pose:
            st = pose["steps"]["grasp"]
            for k, v in st["servo"].items():
                d.qpos[model.jnt_qposadr[model.joint(R.CAL[int(k)][0]).id]] = R.angle(int(k), v)
            d.qpos[model.jnt_qposadr[model.joint("bot_x").id]] = st["rail_x_mm"] / 1000 - arm.bot_x0
            d.qpos[model.jnt_qposadr[model.joint("claw_r").id]] = 0.38
        mujoco.mj_forward(model, d)
        r = mujoco.Renderer(model, size[1], size[0])
        cam = mujoco.MjvCamera()
        setup(cam)
        r.update_scene(d, cam)
        img = r.render(); r.close()
        return img

    def iso(c):
        c.lookat[:] = [0.51, 0, 0.42]; c.distance = 2.0; c.azimuth = 125; c.elevation = -24

    def close(c):
        c.lookat[:] = [0.47, 0.08, 0.30]; c.distance = 0.85; c.azimuth = 215; c.elevation = -28

    img1, img2 = render(iso, (1300, 950), pick), render(close, (950, 950), pick)
    fig = plt.figure(figsize=(19, 11.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1.0], height_ratios=[1.05, 1])
    a = fig.add_subplot(gs[0, 0]); a.imshow(img1); a.axis("off")
    a.set_title("model_rack.xml - picking slot %s" % pick["slot"] if pick else "model_rack.xml", fontsize=10)
    b = fig.add_subplot(gs[0, 1]); b.imshow(img2); b.axis("off"); b.set_title("close-up, claw on the bottle", fontsize=10)

    # plan (top view) to lay out the boards
    pl = fig.add_subplot(gs[1, 0])
    for name, c, h in boards:
        if "end" in name:
            continue
        pl.add_patch(plt.Rectangle(((c[0] - h[0]) * 100, (c[1] - h[1]) * 100), 2 * h[0] * 100, 2 * h[1] * 100, color="#d9c4a0", ec="#8b6b3e"))
    for name, c, n in items:
        pl.add_patch(plt.Circle((c[0] * 100, c[1] * 100), ITEM_D * 50, color={1: "#d94c4c", 2: "#4089d9", 3: "#59b366"}[abs(n)]))
    for x in (30, 51, 72):
        pl.add_patch(plt.Circle((x, 0), 2.2, color="#f2d230"))
    for lx in (-3.5, 102.0):
        for ly in (3.5, -7.0):
            pl.add_patch(plt.Rectangle((lx, ly), 3.5, 3.5, color="#c0392b"))
    pl.plot([0, 102], [7.68, 7.68], color="#777", lw=1, ls="--"); pl.plot([0, 102], [-7.68, -7.68], color="#777", lw=1, ls="--")
    pl.annotate("", xy=(112, -27), xytext=(98, -27), arrowprops=dict(arrowstyle="->")); pl.text(99, -25.5, "F", fontsize=9)
    pl.set_xlim(-6, 114); pl.set_ylim(-30, 30); pl.set_aspect("equal"); pl.grid(alpha=.25)
    pl.set_xticks([5, 12, 19, 26, 33, 40, 47, 54, 61, 68, 75, 82, 89, 97]); pl.tick_params(labelsize=7)
    pl.set_yticks([-21, -7, 0, 7, 21])
    pl.set_xlabel("x along the rail from its R end (cm): slot centres every 7 cm"); pl.set_ylabel("y (cm), + = W")
    pl.set_title("Plan: boards (tan), bottles, dispensing spots (yellow), frame legs (red)", fontsize=10)

    e = fig.add_subplot(gs[1, 1])
    for n, top in sorted(tops.items()):
        y, plate = n * ROW_PITCH * 100, (top - ITEM_H) * 100
        e.add_patch(plt.Rectangle((y - BOARD_W * 50, plate - BOARD_T * 100), BOARD_W * 100, BOARD_T * 100, color="#b08850"))
        e.add_patch(plt.Rectangle((y - BOARD_W * 50, 0), BOARD_W * 100, plate - BOARD_T * 100, color="#e9dcc4", lw=0))
        e.text(y, plate - 3.2, "%.1f" % plate, ha="center", fontsize=8.5, weight="bold", color="#6b4f2a")
        e.text(y, -3.2, "%+.1f" % y if n else "0", ha="center", fontsize=8, color="#444")
        if n:
            e.add_patch(plt.Rectangle((y - ITEM_D * 50, plate), ITEM_D * 100, ITEM_H * 100, color={1: "#d94c4c", 2: "#4089d9", 3: "#59b366"}[abs(n)]))
    if pick:
        st = pick["steps"]["grasp"]
        q = {R.CAL[int(k)][0]: R.angle(int(k), v) for k, v in st["servo"].items()}
        arm.set(q, st["rail_x_mm"] / 1000, claw=0.38)
        chain = [model.body(nm).id for nm in ("arm_base", "upper_arm", "forearm", "wrist", "gripper")]
        p = np.array([arm.d.xpos[i] for i in chain] + [arm.d.site_xpos[arm.tip]]) * 100
        e.plot(p[:, 1], p[:, 2], color="#333", lw=3, alpha=.7, solid_capstyle="round")
    e.add_patch(plt.Rectangle((-8.5, 85.25), 17, 11, color="#1f8a96"))
    e.axhline(0, color="k", lw=1)
    e.set_xlim(-30, 30); e.set_ylim(-6, 100); e.set_aspect("equal"); e.grid(alpha=.25)
    e.set_xlabel("y across the rail (cm), W to the right; under each board: its centre")
    e.set_ylabel("z (cm)")
    e.set_title("Cross-section: board tops in bold (cm)\nboards %.0f cm wide, %.0f cm long (x %.0f..%.0f)" % (
        BOARD_W * 100, (RACK_X[1] - RACK_X[0]) * 100, RACK_X[0] * 100, RACK_X[1] * 100), fontsize=10)

    t = fig.add_subplot(gs[:, 2]); t.axis("off")
    lines = ["Stepped rack, picked from above", "",
             "Bottles %.0f mm dia x %.0f mm, upright" % (ITEM_D * 1000, ITEM_H * 1000),
             "Slots every %.0f cm along the rail:" % (SLOT_PITCH * 100),
             "  x = %s ... %.0f cm" % (", ".join("%.0f" % (x * 100) for x in SLOT_X[:3]), SLOT_X[-1] * 100),
             "  (%d per row)" % len(SLOT_X), "",
             "row  y cm  board top  OK     clear  margin"]
    by = {}
    for s in slots:
        by.setdefault(s["row"], []).append(s)
    for n in sorted(tops, key=lambda v: (abs(v), -v)):
        if n == 0:
            lines.append(" 0    0    %5.1f   dispensing lane" % ((tops[0] - ITEM_H) * 100))
            continue
        ss = by[n]
        gaps = [s["min_clearance_mm"] for s in ss if s["min_clearance_mm"] is not None]
        mars = [s["joint_margin_deg"] for s in ss if s["joint_margin_deg"] is not None]
        lines.append("%+d  %+5.1f   %5.1f   %2d/%-2d  %3.0f mm  %4.1f deg" % (n, n * ROW_PITCH * 100, (tops[n] - ITEM_H) * 100,
                     sum(s["ok"] for s in ss), len(ss), min(gaps) if gaps else float("nan"), min(mars) if mars else float("nan")))
    lines += ["", "Each pick (rack.json has the counts):",
              "  travel pose -> rail to slot x ->",
              "  pre (tip %.0f mm above the bottle)" % (ABOVE * 1000),
              "  -> down %.0f mm -> grip (force detect)" % ((ABOVE + GRIP_FROM_TOP) * 1000),
              "  -> back up -> travel pose", "",
              "Travel pose (arm folded up) before",
              "  EVERY rail move: hanging straight",
              "  the claw is below the bottle tops.", "",
              "The up-and-down window per row is",
              "only 3-4.5 cm: real-arm error of a",
              "few mm matters. Use the force-detect",
              "grip and check with the camera."]
    t.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=9.5)
    fig.suptitle("Demo pharmacy rack for the LocomotionBot - stepped rows, every slot checked in MuJoCo", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "rack.png"), dpi=95)
    print("Saved rack.png")


if __name__ == "__main__":
    main()
