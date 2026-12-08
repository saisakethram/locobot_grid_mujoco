"""Pick & place v3 — for the PROTOTYPE arm (model_fleet.xml, 2026-11-21).

What the prototype can do, and what that forces:
  * The joints only cover their surveyed soft ranges: with the claw (near)
    vertical the tip lives in a thin band, z ~-0.37..-0.35, out to ~0.12 m
    from the shoulder axis, and the base can't face within 38 deg of straight
    ahead. The tables are strips beside each lane (camera side, see the model).
  * The wrist is ROLL then PITCH. With the forearm tilted, rolling would tip
    the claw over, so roll stays 0 and the jaws open along the ARM HEADING.
    A cube looks the same every 90 deg, so a pick (or a placement at a given
    angle) needs the cube's bearing from the shoulder == its angle (mod 90).
    The bot supplies that degree of freedom by parking at the right x:
    Reach.park() finds those spots; the fleet drives there first.
  * Vertical travel at one spot is only ~10 mm, so the claw can't come down
    over the cube. But the jaws open ALONG the arm heading, so a small base-yaw
    swing moves the open claw SIDEWAYS past the cube's faces: the claw opens
    50 mm beside the cube at grasp height, swings in (the cube passes between
    the pads, nothing passes over it), and closes.
  * The claw may tilt up to TILT_MAX in the arm plane (pitch) to reach the far
    side of the band; the jaws may meet the faces up to JAW_TOL off square
    (closing squares the cube up).

Picking (steps 2-8):
  look      camera frame with the arm stowed -> detections (perception.py)
  plan      the nearest wanted cube that is reachable FROM HERE with matching
            bearing; open pads (and their sweep) clear of neighbours;
            keep-out check on every pose AND along every joint-space leg (as
            move_to will), with the claw at the opening it has on that leg
  move      up (tip 15 mm out, raised; claw closed) -> side (grasp height,
            50 mm beside the cube) -> open -> swing (base yaw: the cube slides
            between the pads) -> close
  verify    claw angle: ~asin(gap) for a cube-width grip = holding;
            ~0 = missed; anything else = bad grasp
  lift      to hover, 7 mm up -> HOLDING (held cube 6 mm above the table)

Placing (place_at(x, y[, yaw])): the bot must already be parked where the
spot's bearing matches the angle (Reach.park); the cube is carried in via
up, set down, released, the open claw swings out sideways, closes, stows,
then looks to verify. place_back() puts it back where it was picked.

Carrying (driving with the cube): stow_carry() tucks it into the "up" pose —
held under the bot, inside its hanging-arm column — state "carrying".
The dial can't turn a held cube in the air (roll only works with the forearm
vertical): it sets the angle to put it down at (hold_yaw), and the fleet
parks to match.

The Picker is a non-blocking state machine: call step(now) every physics
step. It only talks to the bot through the Hooks, so the same code drives
the fleet UI and the offline tests (and later the real bot).
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np

import keepout
import perception

STOW = np.array([np.pi / 2, 0.0, 0.0, 0.0, 0.0])   # = the real arm's park pose: hanging, plane facing W
CLAW_OPEN, CLAW_CLOSED = 1.2, 0.0
CLAW_LINK = 0.035                 # parallelogram link length (model_fleet.xml)
CLAW_GAP0 = 0.002                 # pad gap when closed
PAD_W = 0.010                     # pad half-width across the jaw axis
CLAW_PIVOT = 0.020                # link pivot offset from the claw centre
CLAW_OUTER = 0.0025               # link half-thickness: outermost claw edge beyond the jaw
Q_APPROACH = CLAW_OPEN            # approach fully open: 34 mm from the claw centre to each pad
HOVER_DZ = 0.010                  # hover (lifted): tip above the cube centre, held cube 6 mm off the table
GRASP_DZ = 0.003                  # grasp: tip above the cube centre
PLACE_DZ = 0.007                  # release: tip above the placed cube's centre — the held cube
                                  # (sits 4 mm low) is let go 3 mm above the table. Pressing it
                                  # INTO the table deflects the compliant servos: the claw slid
                                  # ~8 mm outward before letting go
TANG = 0.050                      # side waypoint: claw centre this far beside the cube, across the
                                  # jaw axis — the claw opens there, then swings in
UP_R = 0.015                      # "up" / carry pose: tip this far out along the arm heading,
                                  # at hover height — the held cube stays inside the arm column
TILT_MAX = np.radians(8.0)        # claw tilt (pitch, in the arm plane) allowed off vertical
JAW_TOL = np.radians(4.0)         # jaws may meet the cube faces this far off square
OBST_MARGIN = 0.005               # clearance kept between the claw and other cubes
TABLE_EDGE = 0.005                # placed cube's corners stay this far inside the table edge
PLACE_GAP = 0.005                 # min gap between a placed cube and its neighbours
HELD_DZ = -0.004                  # held cube centre relative to the tip (measured: sits ~4 mm low)
HELD_R = perception.CUBE / 2 * np.sqrt(2)   # held cube's footprint radius, any yaw in the jaws

ARRIVE_TOL = 0.01                 # rad, worst joint: a move counts as arrived
PARK_SLACK = 0.004                # m: a park spot must also work this far either side (drive stop error)

_TILTS = sorted(np.linspace(-TILT_MAX, TILT_MAX, 17), key=abs)
_JAW_STEPS = sorted(np.radians(np.arange(-4.0, 4.01, 1.0)), key=abs)


def claw_angle_for(width):
    """Claw link angle at which the pads are `width` apart."""
    return float(np.arcsin(np.clip((width - CLAW_GAP0) / (2 * CLAW_LINK), -1, 1)))


Q_HOLD = claw_angle_for(perception.CUBE)      # ~0.57 rad on a 40 mm cube
HOLD_TOL = 0.12                               # rad
MISS_BELOW = 0.20                             # rad


@dataclass
class Hooks:
    arm: object                          # ArmController (move_to / done / keepout / be)
    set_claw: Callable[[float], None]
    claw_q: Callable[[], float]
    bot_pose: Callable[[], tuple]        # (x, y, yaw) from the rail encoders
    look: Callable[[], list]             # -> [perception.Detection]
    known: Callable[[], list] = None     # -> registry beliefs (Detections), for cubes out of view


def _wrap(a, period):
    return (a + period / 2) % period - period / 2


def _in_square(pts, det, grow):
    """Points (N,2) inside detection det's top face grown by `grow`."""
    c, s = np.cos(det.yaw), np.sin(det.yaw)
    local = (pts - [det.x, det.y]) @ np.array([[c, -s], [s, c]])
    return np.all(np.abs(local) <= perception.CUBE / 2 + grow, axis=1)


def _square_pts(det, n=5):
    """Grid of points covering det's top face (edges included)."""
    h = perception.CUBE / 2
    g = np.linspace(-h, h, n)
    uu, vv = np.meshgrid(g, g)
    c, s = np.cos(det.yaw), np.sin(det.yaw)
    return np.column_stack([det.x + c * uu.ravel() - s * vv.ravel(),
                            det.y + s * uu.ravel() + c * vv.ravel()])


def overlaps(a, b, gap):
    """Do cubes a and b (top faces) come within `gap` of each other?"""
    return bool(np.any(_in_square(_square_pts(a), b, gap)) or np.any(_in_square(_square_pts(b), a, gap)))


def jaw_extent(q_open=Q_APPROACH):
    """(inner, outer, half-width) of each open jaw's footprint, measured from
    the claw centre along / across the jaw axis: pad face to the links'
    outer edge (what pads_clear checks)."""
    return (CLAW_GAP0 / 2 + CLAW_LINK * np.sin(q_open),
            CLAW_PIVOT + CLAW_LINK * np.sin(q_open) + CLAW_OUTER, PAD_W)


def pads_clear(det, jaw_yaw, others, q_open=Q_APPROACH, sweep=0.0):
    """Footprint of the open jaws around det, jaws along jaw_yaw, vs other
    cubes — including the band they sweep coming in from `sweep` (m, across
    the jaw axis; its sign = the side waypoint's side)."""
    inner, outer, w = jaw_extent(q_open)
    u = np.linspace(inner, outer, 6)
    v = np.linspace(min(-w, sweep - w), max(w, sweep + w), 5 + int(abs(sweep) / 0.005))
    uu, vv = np.meshgrid(np.concatenate([u, -u]), v)
    c, s = np.cos(jaw_yaw), np.sin(jaw_yaw)
    pts = np.column_stack([det.x + c * uu.ravel() - s * vv.ravel(),
                           det.y + s * uu.ravel() + c * vv.ravel()])
    return not any(np.any(_in_square(pts, o, OBST_MARGIN)) for o in others)


def jaw_rects(det, jaw_yaw, q_open=Q_APPROACH):
    """The two open jaws' footprints around det as (4,2) world corners."""
    inner, outer, w = jaw_extent(q_open)
    c, s = np.cos(jaw_yaw), np.sin(jaw_yaw)
    out = []
    for sg in (1.0, -1.0):
        uv = [(sg * inner, -w), (sg * outer, -w), (sg * outer, w), (sg * inner, w)]
        out.append(np.array([[det.x + c * u - s * v, det.y + s * u + c * v] for u, v in uv]))
    return out


class Reach:
    """The prototype arm's reach as pure geometry (link lengths from the
    model, soft limits from the controller): analytic IK at ANY bot pose, and
    where to park so a cube can be gripped / set down at a given angle."""

    def __init__(self, model, arm):
        be = arm.be
        body = [model.jnt_bodyid[j] for j in be.jids]
        grip = model.site_bodyid[be.tip]
        n = lambda v: float(np.linalg.norm(v))
        # shoulder->elbow, elbow->wrist pitch (through the roll), wrist pitch->tip
        self.links = (n(model.body_pos[body[2]]),
                      n(model.body_pos[body[3]]) + n(model.body_pos[body[4]]),
                      n(model.body_pos[grip]) + n(model.site_pos[be.tip]))
        pts, bpos, bmat = be.fk(STOW)
        self.sh_off = (pts[0] - bpos) @ bmat.reshape(3, 3)    # shoulder in the bot frame
        self.bot_z = float(bpos[2])
        self.lo, self.hi = arm.soft_lo, arm.soft_hi

    def shoulder(self, bx, by, byaw):
        c, s = np.cos(byaw), np.sin(byaw)
        return np.array([bx + c * self.sh_off[0] - s * self.sh_off[1],
                         by + s * self.sh_off[0] + c * self.sh_off[1], self.bot_z + self.sh_off[2]])

    def ik(self, sh, byaw, target):
        """Tip -> target with roll 0 and the claw within TILT_MAX of vertical
        (least tilt first). The arm plane points at the target, so the jaws
        open along the bearing shoulder->target. Planar: wrist pitch centre =
        tip + L3 along the (tilted) claw axis, then a 2-link solve for
        shoulder/elbow (both branches), pitch = tilt - (q2 + q3).
        Returns q (5,) or None."""
        L1, L2, L3 = self.links
        lo, hi = self.lo, self.hi
        dx, dy = target[0] - sh[0], target[1] - sh[1]
        r, head = np.hypot(dx, dy), np.arctan2(dy, dx)
        cands = [(q1, rs) for q1, rs in ((_wrap(head - byaw, 2 * np.pi), r),
                                         (_wrap(head - byaw + np.pi, 2 * np.pi), -r))
                 if lo[0] <= q1 <= hi[0]]
        for t in _TILTS:
            for q1, rs in cands:
                # MuJoCo pitch hinges: a link at cumulative angle a points (-sin a, -cos a)
                # in (arm-plane x, z); the claw's angle is t = q2 + q3 + q5
                u = -(rs + L3 * np.sin(t))
                b = sh[2] - (target[2] + L3 * np.cos(t))
                c = (u * u + b * b - L1 * L1 - L2 * L2) / (2 * L1 * L2)
                if abs(c) > 1.0:
                    continue
                for q3 in (np.arccos(c), -np.arccos(c)):
                    q2 = np.arctan2(u, b) - np.arctan2(L2 * np.sin(q3), L1 + L2 * np.cos(q3))
                    q = np.array([q1, q2, q3, 0.0, t - (q2 + q3)])
                    if np.all(q >= lo) and np.all(q <= hi):
                        return q
        return None

    def poses(self, bot, x, y, zc, side=1):
        """Joint waypoints {up, side, grasp, release, hover} for a cube centred at
        (x, y, zc) from bot pose (bx, by, byaw), the side waypoint on `side`
        (+1 = counter-clockwise about the shoulder), or None if any is out of
        reach. side/grasp at grasp height; release (where a held cube is let
        go) 4 mm higher; hover 7 mm higher (the lift); up near the arm
        column, on the side waypoint's heading."""
        sh = self.shoulder(*bot)
        gr = self.ik(sh, bot[2], (x, y, zc + GRASP_DZ))
        rl = self.ik(sh, bot[2], (x, y, zc + PLACE_DZ))
        hv = self.ik(sh, bot[2], (x, y, zc + HOVER_DZ))
        if gr is None or rl is None or hv is None:
            return None
        r = np.hypot(x - sh[0], y - sh[1])
        h = np.arctan2(y - sh[1], x - sh[0]) + side * TANG / max(r, 1e-6)
        sd = self.ik(sh, bot[2], (sh[0] + r * np.cos(h), sh[1] + r * np.sin(h), zc + GRASP_DZ))
        up = self.ik(sh, bot[2], (sh[0] + UP_R * np.cos(h), sh[1] + UP_R * np.sin(h), zc + HOVER_DZ))
        if sd is None or up is None:
            return None
        return {"up": up, "side": sd, "grasp": gr, "release": rl, "hover": hv}

    def park(self, x, y, zc, cube_yaw, lane_y, x_ok, others=(), prefer=None):
        """Bot x positions on lane_y (yaw 0) from which a cube centred at
        (x, y, zc) can be gripped — or set down — with the jaws square to
        cube_yaw (within JAW_TOL), open pads and their sweep clear of
        `others`. Returns [(bot_x, jaw)] best first: squarest, then nearest
        `prefer`."""
        found = []
        sy = lane_y + self.sh_off[1]
        det = perception.Detection("?", x, y, zc + perception.CUBE / 2, cube_yaw, 0, None)
        for k in range(4):
            for off in _JAW_STEPS:                       # least off-square first
                b = cube_yaw + k * np.pi / 2 + off       # bearing shoulder -> cube = jaw direction
                sb = np.sin(b)
                if abs(sb) < 0.2 or (y - sy) * sb <= 0:
                    continue
                r = (y - sy) / sb
                bx = x - r * np.cos(b) - self.sh_off[0]
                if not x_ok(bx):
                    continue
                if not any(all(self.poses((bx + e, lane_y, 0.0), x, y, zc, side) is not None
                               for e in (0.0, -PARK_SLACK, PARK_SLACK))
                           and pads_clear(det, b, others, sweep=side * TANG) for side in (1, -1)):
                    continue
                found.append((abs(off), abs(bx - prefer) if prefer is not None else 0.0, float(bx), float(b)))
                break
        found.sort()
        return [(bx, b) for _, _, bx, b in found]


class Picker:
    def __init__(self, model, data, hooks, name=None, dest=None, tables=(), carry=False):
        self.m, self.d, self.h = model, data, hooks
        self.want = name                 # cube colour to pick, or None = nearest
        self.dest = dest                 # (x, y[, yaw]) to place at after the pick (same pose), or None
        self.carry = carry               # after the lift, go to the carry pose (for travel)
        self.tables = tables             # [(lo_xy, hi_xy, top_z)] — where cubes may be placed
        self.reach = Reach(model, hooks.arm)
        self.state, self.reason = "look", ""
        self.t0 = 0.0
        self.target = None               # Detection being picked
        self.dets = []                   # the look this pick was planned from
        self.jaw = None                  # jaw direction of the grasp (world yaw)
        self.dest_det = None             # where the cube is being put (planned pose)
        self.placed = None               # where the camera saw it land
        self.hold_yaw = None             # angle to set the held cube down at (dial); None = as held
        self.wp = {}                     # waypoint name -> joint angles
        self._queue = []
        self._cur = ""
        self._sub = "move"
        self._T = 0.0

    # ---- status ----
    @property
    def busy(self):
        return self.state not in ("holding", "carrying", "done", "failed")

    def label(self):
        s = self.state.upper()
        if self.state in ("place", "retreat", "stow") and self._cur:
            s += f" ({self._cur})"
        if self.target is not None:
            s += f" {self.target.name}"
        return s + (f" — {self.reason}" if self.reason else "")

    # ---- planning ----
    def _ko(self, q, claw_q=None):
        """Keep-out zones at pose q with the claw at claw_q (None = live)."""
        return keepout.check(*self.h.arm.be.fk(q, claw=True, claw_q=claw_q))

    def _tip_ok(self, wp, goals):
        """FK check of the analytic IK on the model, at the bot's pose now."""
        return all(np.linalg.norm(self.h.arm.be.fk(wp[k])[0][3] - g) < 1e-3 for k, g in goals.items())

    def leg_hits(self, qa, qb, obstacles=(), carrying=False, claw_q=None):
        """Keep-out zones — and obstacle cubes, checked against the claw's
        box corners at opening claw_q (None = live; plus the held cube's
        volume when carrying) — that a joint-space leg qa -> qb passes
        through (same sampling as ArmController.move_to)."""
        n = max(2, int(np.ceil(np.max(np.abs(qb - qa)) / 0.02)) + 1)
        hits = set()
        g = np.linspace(-1.0, 1.0, 3)
        held = np.array([[x * HELD_R, y * HELD_R, z * perception.CUBE / 2 + HELD_DZ]
                         for x in g for y in g for z in (-1.0, 1.0)])
        for s in np.linspace(0.0, 1.0, n):
            q = qa + (qb - qa) * s
            pts, bpos, bmat, claw = self.h.arm.be.fk(q, claw=True, claw_q=claw_q)
            hits |= set(keepout.check(pts, bpos, bmat, claw))
            if obstacles:
                if carrying:
                    claw = np.vstack([claw, pts[3] + held])
                for o in obstacles:
                    inz = (claw[:, 2] >= o.z - perception.CUBE - OBST_MARGIN) & (claw[:, 2] <= o.z + OBST_MARGIN)
                    if np.any(inz & _in_square(claw[:, :2], o, OBST_MARGIN)):
                        hits.add(f"cube {o.name}")
        return sorted(hits)

    def _check_legs(self, legs):
        """legs: [(name, qa, qb, obstacles, carrying, claw_q)] -> reason or None."""
        for nm, qa, qb, obs, carry, cq in legs:
            hits = self.leg_hits(qa, qb, obs, carrying=carry, claw_q=cq)
            if hits:
                return f"{nm} crosses {', '.join(hits)}"
        return None

    def _plan_cube(self, det, others, bot, side):
        """Waypoints to grip det from here, coming in from `side`:
        ((wp, jaw), None) or (None, why)."""
        zc = det.z - perception.CUBE / 2
        wp = self.reach.poses(bot, det.x, det.y, zc, side)
        if wp is None:
            return None, f"{det.name}: out of reach from here"
        jaw = wp["grasp"][0] + bot[2]
        mis = _wrap(jaw - det.yaw, np.pi / 2)
        if abs(mis) > JAW_TOL + 1e-9:
            return None, (f"{det.name}: from here the jaws meet it {np.degrees(mis):+.0f}° off square "
                          "— park where its bearing matches its angle")
        if not pads_clear(det, jaw, others, sweep=side * TANG):
            return None, f"{det.name}: neighbours block the pads"
        if not self._tip_ok(wp, {"hover": [det.x, det.y, zc + HOVER_DZ], "grasp": [det.x, det.y, zc + GRASP_DZ]}):
            return None, f"{det.name}: IK/FK mismatch"
        for nm, q, cq in (("up", wp["up"], CLAW_CLOSED), ("side", wp["side"], Q_APPROACH),
                          ("grasp", wp["grasp"], Q_APPROACH)):
            hits = self._ko(q, cq)
            if hits:
                return None, f"{det.name}: {nm} in keep-out {', '.join(hits)}"
        # closed out to the side waypoint, clear of every cube (the target
        # too); open there; swing in open (the target passes between the
        # pads); lift holding it
        bad = self._check_legs([
            ("path from stow", STOW, wp["up"], others + [det], False, CLAW_CLOSED),
            ("path to the side", wp["up"], wp["side"], others + [det], False, CLAW_CLOSED),
            ("opening", wp["side"], wp["side"], others + [det], False, Q_APPROACH),
            ("swing in", wp["side"], wp["grasp"], others, False, Q_APPROACH),
            ("lift", wp["grasp"], wp["hover"], others, True, Q_HOLD)])
        if bad:
            return None, f"{det.name}: {bad}"
        return (wp, jaw), None

    def plan(self, dets):
        bot = self.h.bot_pose()
        pool = [d for d in dets if self.want in (None, d.name)]
        if not pool:
            return f"{self.want or 'no'} cube in view"
        pool.sort(key=lambda d: np.hypot(d.x - bot[0], d.y - bot[1]))
        why = ""
        for det in pool:
            others = [o for o in dets if o is not det]
            for side in (1, -1):
                got, why_s = self._plan_cube(det, others, bot, side)
                if got:
                    self.target, self.dets = det, dets
                    self.wp, self.jaw = got
                    return None
                why = why or why_s
        return why

    def table_of(self, x, y):
        for lo, hi, top in self.tables:
            if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]:
                return lo, hi, top
        return None

    def _off(self):
        """Jaw direction minus the held cube's faces: a whole number of quarter
        turns (closing squares the cube up to the jaws)."""
        return np.round((self.jaw - self.target.yaw) / (np.pi / 2)) * (np.pi / 2)

    def held_yaw(self):
        """World yaw the held cube will be set down at (dial), or as held."""
        if self.hold_yaw is not None:
            return self.hold_yaw
        return self.jaw - self._off()

    def _jaw_for(self, cube_yaw):
        """Jaw direction that holds the cube at cube_yaw."""
        return cube_yaw + self._off()

    def plan_place(self, x, y, yaw=None):
        """Plan putting the held cube down at (x, y) with world yaw `yaw`
        (None = as held) FROM THE BOT'S CURRENT POSE. Returns None
        (waypoints d_up / d_side / d_release / d_hover stored) or the reason
        it can't."""
        src = self.target
        yaw = self.held_yaw() if yaw is None else yaw
        tbl = self.table_of(x, y)
        if tbl is None:
            return "that spot isn't on a table"
        lo, hi, top = tbl
        dest = perception.Detection(src.name, x, y, top + perception.CUBE, yaw, 0, None)
        corners = dest.corners_xy()
        if np.any(corners < np.array(lo) + TABLE_EDGE) or np.any(corners > np.array(hi) - TABLE_EDGE):
            return "too close to the table edge"
        others = [o for o in self.dets if o.name != src.name]
        for o in others:
            if overlaps(dest, o, PLACE_GAP):
                return f"too close to {o.name}"
        zc = dest.z - perception.CUBE / 2
        bot = self.h.bot_pose()
        # where the arm is when the place starts: hover over the pick spot
        # (holding) or the carry pose (carrying), or — planned before the
        # pick — the hover the pick will end at
        start = self.h.arm.wanted.copy() if self.state in ("holding", "carrying") else self.wp["hover"]
        why = "out of reach from here"
        for side in (1, -1):
            wp = self.reach.poses(bot, x, y, zc, side)
            if wp is None:
                continue
            jaw = wp["grasp"][0] + bot[2]
            mis = _wrap(jaw - yaw, np.pi / 2)
            if abs(mis) > JAW_TOL + 1e-9:
                return (f"from here it would land at {np.degrees(yaw + mis):+.0f}°, not {np.degrees(yaw):+.0f}° "
                        "— park where the spot's bearing matches the angle")
            if not pads_clear(dest, jaw, others, sweep=side * TANG):
                why = "no room for the jaws there"
                continue
            if not self._tip_ok(wp, {"hover": [x, y, zc + HOVER_DZ], "grasp": [x, y, zc + GRASP_DZ]}):
                why = "IK/FK mismatch"
                continue
            bad = None
            for nm, q, cq in (("up", wp["up"], None), ("hover", wp["hover"], None),
                              ("release", wp["release"], Q_APPROACH), ("side", wp["side"], Q_APPROACH)):
                hits = self._ko(q, cq)
                if hits:
                    bad = f"{nm} in keep-out {', '.join(hits)}"
                    break
            land = perception.Detection(src.name, x, y, dest.z, yaw + mis, 0, None)   # where it really lands
            # carry in (other cubes are obstacles), set down, open, swing out
            # sideways open, close clear of everything, back to stow
            bad = bad or self._check_legs([
                ("carry", start, wp["up"], others, True, Q_HOLD),
                ("carry", wp["up"], wp["hover"], others, True, Q_HOLD),
                ("set down", wp["hover"], wp["release"], (), True, Q_HOLD),
                ("swing out", wp["release"], wp["side"], others, False, Q_APPROACH),
                ("closing", wp["side"], wp["side"], others + [land], False, CLAW_CLOSED),
                ("retreat", wp["side"], wp["up"], others + [land], False, CLAW_CLOSED),
                ("stow", wp["up"], STOW, others + [land], False, CLAW_CLOSED)])
            if bad:
                why = bad
                continue
            self.wp.update({f"d_{k}": v for k, v in wp.items()})
            self.place_jaw = jaw
            self.dest_det = land
            return None
        return why

    # ---- execution ----
    def _go(self, state, now):
        self.state, self.t0 = state, now

    def _move(self, q, now):
        T = self.h.arm.move_to(q, now)
        if T is None:
            self.reason = f"{self.state} refused — keep-out {', '.join(self.h.arm.refused)}"
            self._fail(now)
            return False
        self._T = T
        return True

    def _arrived(self, now):
        arm = self.h.arm
        err = np.max(np.abs(arm.be.read() - arm.target))
        # 0.01 rad ~ 1.5 mm at the tip: this arm's moves are a few cm, and the
        # wrist pitch settles over ~1 s — opening/closing early costs mm
        return (arm.done(now) and err < ARRIVE_TOL) or now - self.t0 > self._T + 2.0

    def _fail(self, now):
        """Retrace the approach: swing back out open (past the cube), close
        beside it, up, stow."""
        out = [("claw", Q_APPROACH), ("move", "side"), ("claw", CLAW_CLOSED), ("move", "up")]
        self._queue = {"side": [("move", "up")],
                       "open": [("claw", CLAW_CLOSED), ("move", "up")],
                       "swing": out, "close": out, "lift": out}.get(self.state, []) \
            + [("claw", CLAW_CLOSED), ("move", "stow")]
        self._after = "failed"
        self._go("retreat", now)
        self._next(now)

    def _next(self, now):
        """Run the queued (kind, arg) actions of a retreat/place sequence."""
        if not self._queue:
            self._go(self._after, now)
            return
        kind, arg = self._queue.pop(0)
        self._cur = arg if kind == "move" else ("open" if arg > 0 else "close")
        self.t0 = now
        if kind == "move":
            q = STOW if arg == "stow" else self.wp[arg]
            self._sub = "move"
            if self.h.arm.move_to(q, now) is None:
                self.reason += f"; {arg} refused ({', '.join(self.h.arm.refused)})"
                self._go("failed", now)
                return
            self._T = self.h.arm.move.T
        else:
            self._sub = "claw"
            self.h.set_claw(arg)

    def place_at(self, now, x, y, yaw=None):
        """Put the held cube down at (x, y) with world yaw `yaw` (None = as
        held), release, stow, then look to verify. The bot must be parked
        where the spot's bearing matches the angle. Returns None when
        started, else the reason it can't."""
        if self.state not in ("holding", "carrying"):
            return "not holding a cube"
        if self.state == "carrying":
            # the bot may have moved: obstacles from a fresh look, plus the
            # registry for cubes the claw hides from the camera
            dets = [d for d in self.h.look() if d.name != self.target.name]
            seen = {d.name for d in dets}
            if self.h.known:
                dets += [k for k in self.h.known() if k.name not in seen and k.name != self.target.name]
            self.dets = dets
        err = self.plan_place(x, y, yaw)
        if err:
            return err
        self._queue = [("move", "d_up"), ("move", "d_hover"), ("move", "d_release"), ("claw", Q_APPROACH),
                       ("move", "d_side"), ("claw", CLAW_CLOSED), ("move", "d_up"), ("move", "stow")]
        self._after = "verify"
        self.reason = ""
        self._go("place", now)
        self._next(now)
        return None

    def stow_carry(self, now):
        """Holding -> carry pose (the "up" pose, cube held inside the arm
        column) so the bot can drive. Returns None when started, else why not."""
        if self.state != "holding":
            return "not holding a cube"
        others = [o for o in self.dets if o.name != self.target.name]
        bad = self._check_legs([("to carry", self.wp["hover"], self.wp["up"], others, True, Q_HOLD)])
        if bad:
            return bad
        self._queue = [("move", "up")]
        self._after = "carrying"
        self._go("stow", now)
        self._next(now)
        return None

    def grip_lost(self):
        """While holding/carrying: has the claw closed past the cube width
        (cube slipped out)? Returns the reason, or None."""
        if self.state in ("holding", "carrying"):
            q = self.h.claw_q()
            if abs(q - Q_HOLD) > HOLD_TOL:
                return f"lost the cube (claw {np.degrees(q):.0f}°)"
        return None

    def place_back(self, now, keep_reason=False):
        """Put the held cube down where it was picked, release, stow, verify."""
        if self.state != "holding":
            return False
        reason = self.reason
        self.dest_det = perception.Detection(self.target.name, self.target.x, self.target.y,
                                             self.target.z, self.jaw - self._off(), 0, None)
        self._queue = [("move", "release"), ("claw", Q_APPROACH), ("move", "side"),
                       ("claw", CLAW_CLOSED), ("move", "up"), ("move", "stow")]
        self._after = "verify"
        self.reason = reason if keep_reason else ""
        self._go("place", now)
        self._next(now)
        return True

    def step(self, now):
        st = self.state
        if st == "look":
            err = self.plan(self.h.look())
            if not err and self.dest is not None:
                # the place plan needs only the pick plan: check it BEFORE
                # moving, rather than finding out while holding the cube
                err = self.plan_place(*self.dest)
                if err:
                    err = f"can't place {self.target.name} at ({self.dest[0]:.3f}, {self.dest[1]:.3f}): {err}"
            if err:
                self.reason = err
                self._go("failed", now)
                return
            self._go("up", now)
            self._move(self.wp["up"], now)
        elif st in ("up", "side", "swing"):
            if not self._arrived(now):
                return
            if st == "up":
                self._go("side", now); self._move(self.wp["side"], now)
            elif st == "side":
                self._go("open", now); self.h.set_claw(Q_APPROACH)
            else:
                self._go("close", now); self.h.set_claw(CLAW_CLOSED)
        elif st == "open":
            if now - self.t0 > 0.8:
                self._go("swing", now); self._move(self.wp["grasp"], now)
        elif st == "close":
            if now - self.t0 < 1.0:
                return
            q = self.h.claw_q()
            if q < MISS_BELOW:
                self.reason = f"missed (claw closed to {np.degrees(q):.0f}°)"
                self._fail(now)
            elif abs(q - Q_HOLD) > HOLD_TOL:
                self.reason = f"bad grasp (claw {np.degrees(q):.0f}°, want {np.degrees(Q_HOLD):.0f}°)"
                self._fail(now)
            else:
                self._go("lift", now); self._move(self.wp["hover"], now)
        elif st == "lift":
            if not self._arrived(now):
                return
            q = self.h.claw_q()
            if abs(q - Q_HOLD) > HOLD_TOL:
                self.reason = f"dropped during lift (claw {np.degrees(q):.0f}°)"
                self._fail(now)
            else:
                self._go("holding", now)
                if self.carry:
                    err = self.stow_carry(now)
                    if err:
                        self.reason = f"can't go to the carry pose: {err}"
                elif self.dest is not None:
                    err = self.place_at(now, *self.dest)
                    if err:
                        self.reason = (f"can't place at ({self.dest[0]:.3f}, {self.dest[1]:.3f}): "
                                       f"{err} — put it back")
                        self.place_back(now, keep_reason=True)
        elif st == "verify":                  # arm stowed: where did it really land?
            seen = [d for d in self.h.look() if d.name == self.target.name]
            goal = self.dest_det
            if seen:
                self.placed = min(seen, key=lambda d: np.hypot(d.x - goal.x, d.y - goal.y))
                err = np.hypot(self.placed.x - goal.x, self.placed.y - goal.y) * 1000
                yerr = np.degrees(perception.yaw_err(self.placed.yaw, goal.yaw))
                note = (f"placed at ({self.placed.x:.3f}, {self.placed.y:.3f}) "
                        f"{np.degrees(self.placed.yaw):+.0f}°, {err:.1f} mm / {yerr:+.1f}° from target")
            else:
                note = "placed — but the camera can't see it now"
            self.reason = f"{self.reason}; {note}" if self.reason else note
            self._go("done", now)
        elif st in ("retreat", "place", "stow"):
            if self._sub == "claw":
                if now - self.t0 > 0.8:
                    self._next(now)
            elif self._arrived(now):
                self._next(now)
