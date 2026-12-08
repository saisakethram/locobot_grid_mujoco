#!/usr/bin/env python3
"""Reach of the LocomotionBot arm on the single rail, from the servo calibration measured 2026-12-07.

    python reach.py                 draws reach.png and prints the numbers
    python reach.py --bot locobot   takes the joint limits from the bot (GET /arm_cal) instead of the model

Calibration: the counts were COMMANDED (loco goto) and the angles measured by eye, one joint at a time
with the others straight. So each line below is "what angle you get when you command this count, arm
empty" - sag included, which is what planning needs. angle = deg_per_count * (count - straight_count),
in the model's sign convention (count up = positive model angle, as in locobot_mirror.py).

    joint            straight count   deg/count    from
    1 shoulder            373           0.180       150->40, 375->0, 484->20   (sags ~10% under the arm)
    2 elbow               341           0.203       223->24, 325->0, 425->14..20
    3 wrist roll          407           0.201       0->82, 424->0, 854->90     (no gravity load: the servo's true rate)
    4 wrist pitch         573           0.225       373->45, 585->0, 750->40
    0 base                518           0.218       100->90, 530->0 (along the rail), 925->-90  (2026-12-08, new gear)

Base: the model's j1 angle = the arm's heading, CCW from the rail's +x (F, N): the way the tip swings
when the shoulder count goes DOWN. Checked against the 2026-12-08 photo: base 534, shoulder 213 -> arm
leaning toward F, so count 530 = heading 0 (F), count down = anticlockwise from above (100 -> 90, W),
count up = clockwise (925 -> -90, E). Linear fit through the three points, worst error ~2.6 deg (one
side reads 0.209 deg/count, the other 0.228 - worth a re-check at 300 and 750).

Claw pointing straight down: shoulder + elbow + wrist pitch = 0 (all three turn about parallel axes) and
wrist roll = 0. The jaws open along the wrist pitch axis, i.e. square to the arm's plane, so the jaw
direction theta = arm heading + 90 deg. Only with the forearm vertical (shoulder + elbow = 0) does wrist
roll turn the claw about the vertical, giving theta freedom without moving the base.
"""
import argparse, json, math, os, urllib.request
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
# servo id: (model joint, straight count, degrees per count, measured?)
CAL = {0: ("j1_yaw", 518, 0.218, True),
       1: ("j2_shoulder", 373, 0.180, True),
       2: ("j3_elbow", 341, 0.203, True),
       3: ("j4_wrist_roll", 407, 0.201, True),
       4: ("j5_wrist_pitch", 573, 0.225, True)}
# Soft limits in counts, from the bot's `loco arm_state` of 2026-12-08, except the base: the bot still holds
# the old gear's 121..748 (and park 55, outside it), so this uses the measured 100..925 until it is re-surveyed.
# --bot overrides all of these with the bot's /arm_cal, base included.
# Gripper (servo 5), measured 2026-12-08 with calipers on the jaws: gap between the jaw faces is linear in
# the count, 940 -> 37.5, 800 -> 30.5, 650 -> 21, 500 -> 12, 350 -> 3 mm (two readings averaged), fit within 1 mm.
GRIP_ZERO, GRIP_MM_PER_COUNT = 296, 0.0591


def grip_gap_mm(count):
    return GRIP_MM_PER_COUNT * (count - GRIP_ZERO)


def grip_count(gap_mm):
    return GRIP_ZERO + gap_mm / GRIP_MM_PER_COUNT


LIMITS = {0: (100, 925), 1: (185, 715), 2: (214, 588), 3: (123, 648), 4: (367, 837)}


def angle(sid, count):
    """Model joint angle (rad) for a commanded count. Base: heading 0 (F) at the straight count, count up = clockwise."""
    _, zero, dpc, _ = CAL[sid]
    a = math.radians(dpc * (count - zero))
    return -a if sid == 0 else a


def count(sid, ang):
    _, zero, dpc, _ = CAL[sid]
    a = -ang if sid == 0 else ang
    return zero + math.degrees(a) / dpc


def bot_limits(host):
    cal = json.loads(urllib.request.urlopen("http://%s:8080/arm_cal" % host, timeout=4).read())["cal"]
    return {sid: (cal[str(sid)]["min"], cal[str(sid)]["max"]) for sid in CAL if str(sid) in cal}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bot", help="read joint limits from this bot (hostname or IP)")
    ap.add_argument("--out", default=os.path.join(HERE, "reach.png"))
    a = ap.parse_args()
    limits = dict(LIMITS)
    if a.bot:
        limits.update(bot_limits(a.bot))
        print("Joint limits from the bot:", limits)

    m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "model_rail.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    q = {sid: m.jnt_qposadr[m.joint(CAL[sid][0]).id] for sid in CAL}
    tip, grip = m.site("tip").id, m.body("gripper").id
    base_y = 0.0                                          # the arm's base axis is on the lane centre line

    def fk(c1, c2, c4, c3=None):
        d.qpos[q[0]] = math.pi / 2                        # arm plane facing W: in-plane reach = world y
        d.qpos[q[1]], d.qpos[q[2]], d.qpos[q[4]] = angle(1, c1), angle(2, c2), angle(4, c4)
        d.qpos[q[3]] = angle(3, c3 if c3 is not None else CAL[3][1])
        mujoco.mj_kinematics(m, d)
        return d.site_xpos[tip].copy(), d.xmat[grip].reshape(3, 3)[:, 2].copy()

    # ---- claw straight down: sweep shoulder and elbow, wrist pitch takes whatever keeps the claw vertical ----
    down, anyway = [], []
    for c1 in range(limits[1][0], limits[1][1] + 1, 3):
        for c2 in range(limits[2][0], limits[2][1] + 1, 3):
            c4 = count(4, -(angle(1, c1) + angle(2, c2)))
            if limits[4][0] <= c4 <= limits[4][1]:
                p, z_axis = fk(c1, c2, c4)
                assert z_axis[2] > 0.999, "claw not vertical - the joint axes are not what this script assumes"
                down.append((p[1] - base_y, p[2], c1, c2, c4))
            for c4b in range(limits[4][0], limits[4][1] + 1, 40):
                p, _ = fk(c1, c2, c4b)
                anyway.append((p[1] - base_y, p[2]))
    down, anyway = np.array(down), np.array(anyway)
    shoulder_z = float(d.xpos[m.body("upper_arm").id][2])

    # ---- the numbers ----
    zmin = down[:, 1].min()
    print("Claw straight down, arm empty, wrist roll 0:")
    print("  shoulder axis %.3f m above the floor; lowest claw tip %.3f m (arm straight down)" % (shoulder_z, zmin))
    print("  height above floor    reach across the rail (0 = under the rail)")
    for z in np.arange(math.ceil(zmin * 100) / 100, down[:, 1].max(), 0.02):
        band = down[np.abs(down[:, 1] - z) < 0.006]
        if len(band):
            print("     %5.2f m            %+.3f .. %+.3f m" % (z, band[:, 0].min(), band[:, 0].max()))
    yaw_lo, yaw_hi = sorted(math.degrees(angle(0, c)) for c in limits[0])
    print("Base: arm heading %.0f..%.0f deg from the rail's +x (0 = F, 90 = W, -90 = E)" % (yaw_lo, yaw_hi))
    print("  -> jaw direction theta = heading + 90 deg (mod 180): %.0f..%.0f deg%s" % (yaw_lo + 90, yaw_hi + 90, "  = every direction" if yaw_hi - yaw_lo >= 179 else ""))

    # ---- the picture ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1, 1.15]})
    ax.scatter(anyway[:, 0], anyway[:, 1], s=2, color="#c9d6e3", label="tip, any claw angle")
    ax.scatter(down[:, 0], down[:, 1], s=3, color="#1f8a96", label="tip, claw straight down")
    ax.axhline(0, color="#555", lw=1)
    ax.axhline(1.0175, color="#888", lw=3)
    ax.text(-0.33, 1.03, "rail (wheel axles)", fontsize=8, color="#555")
    ax.plot([0], [shoulder_z], "ko", ms=4)
    ax.text(0.01, shoulder_z + 0.01, "shoulder axis", fontsize=8)
    p0, _ = fk(CAL[1][1], CAL[2][1], CAL[4][1])
    ax.plot([0, 0], [shoulder_z, p0[2]], color="#333", lw=2, alpha=.5)
    ax.text(0.01, zmin - 0.03, "lowest tip %.2f m" % zmin, fontsize=8)
    ax.set_xlabel("across the rail, in the arm's plane (m)   + = W, camera side")
    ax.set_ylabel("height above floor (m)")
    ax.set_title("Side view: where the claw tip can go (base facing W)")
    ax.set_xlim(-0.36, 0.36); ax.set_ylim(-0.02, 1.08); ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=.3)

    # top view: claw-down reach rings at a few heights, swept over the base's heading range
    heights = [h for h in (0.26, 0.30, 0.35, 0.40) if h > zmin]
    cols = ["#1f8a96", "#4aa3c9", "#8a7fd1", "#d18a7f"]
    th = np.radians(np.linspace(yaw_lo, yaw_hi, 120))
    for h, col in zip(heights, cols):
        band = down[np.abs(down[:, 1] - h) < 0.006]
        if not len(band):
            continue
        # the W half of the arm's plane (r >= 0) at heading h, and the E half (r < 0) = heading h + 180
        # (the actual radii, 5 mm bins - the band is a crescent, so min..max would paint over its gaps)
        for r in np.unique(np.round(band[:, 0] / 0.005) * 0.005):
            ax2.plot(r * np.cos(th), r * np.sin(th), color=col, lw=2.2, alpha=.45, solid_capstyle="butt")
        ax2.plot([], [], color=col, lw=6, alpha=.5, label="claw down at %.2f m" % h)
    ax2.add_patch(plt.Rectangle((-0.085, -0.085), 0.17, 0.17, fill=False, ec="#333"))
    ax2.axhline(0.0768, color="#888", lw=2); ax2.axhline(-0.0768, color="#888", lw=2)
    ax2.text(0.2, 0.085, "rail channel", fontsize=8, color="#555")
    ax2.annotate("", xy=(0.3, -0.3), xytext=(0.18, -0.3), arrowprops=dict(arrowstyle="->"))
    ax2.text(0.18, -0.29, "F (+x, N)", fontsize=8)
    ax2.set_title("Top view around the bot (base 100..925 = heading %.0f..%.0f deg)\nthe rail moves all of this along x" % (yaw_lo, yaw_hi))
    ax2.set_xlabel("along the rail (m)"); ax2.set_ylabel("across the rail (m)   + = W")
    ax2.set_xlim(-0.36, 0.36); ax2.set_ylim(-0.36, 0.36); ax2.set_aspect("equal"); ax2.grid(alpha=.3)
    ax2.legend(loc="lower left", fontsize=8)
    fig.suptitle("LocomotionBot reach - servo calibration of 2026-12-07 (commanded counts, arm empty)", fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("Saved", a.out)


if __name__ == "__main__":
    main()
