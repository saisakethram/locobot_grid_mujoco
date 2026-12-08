#!/usr/bin/env python3
"""Shelves beside the rail: where the claw can reach in from the side, and at what heights.

    python shelf.py          prints the bands and draws shelf.png

Same coordinates as workspace.py / iso.py (cm): y across from the rail's centre line (+ = W), z up from the
floor. The arm is turned square to the rail (works on either side, anywhere along the rail between the legs).

For each approach angle (0 = claw horizontal, pointing away from the rail; 90 = straight down) this finds
every claw-tip position the arm can reach with the claw at that angle, from the calibration and limits in
reach.py. With the arm square to the rail, the jaws open ALONG the rail: a horizontal claw closes on an item
from its left and right sides, like taking a bottle or a standing book off a shelf.

A shelf item is picked by moving the claw straight in along its own axis, so what matters at each height is
the in-and-out stroke: from the nearest to the furthest the tip can be at that height with that angle.
"""
import math, os
import numpy as np
import mujoco
import reach as R

HERE = os.path.dirname(os.path.abspath(__file__))
CM = 100.0
ANGLES = (0, 30, 60, 90)          # claw angle below horizontal, pointing away from the rail
GRIP_BELOW_TIP = 1.5              # cm: shelf board top under the claw tip, gripping a small item
GRIPPER_HALF_HEIGHT = 3.0         # cm: wrist/gripper above the tip axis when horizontal (+ margin), for the board above


def bands(step=3):
    m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "model_rail.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    q = {sid: m.jnt_qposadr[m.joint(R.CAL[sid][0]).id] for sid in R.CAL}
    tip, grip = m.site("tip").id, m.body("gripper").id
    d.qpos[q[0]] = math.pi / 2                         # arm plane square to the rail; s = world y
    L = R.LIMITS
    out = {a: [] for a in ANGLES}
    for c1 in range(L[1][0], L[1][1] + 1, step):
        for c2 in range(L[2][0], L[2][1] + 1, step):
            for a in ANGLES:
                for side in (1, -1):                   # the claw can point out on either side of the arm's plane
                    # sum of the three pitch-type joints sets the claw angle: 0 = down, +-90 = horizontal
                    want = side * math.radians(90 - a)
                    c4 = R.count(4, want - (R.angle(1, c1) + R.angle(2, c2)))
                    if not (L[4][0] <= c4 <= L[4][1]):
                        continue
                    d.qpos[q[1]], d.qpos[q[2]], d.qpos[q[4]], d.qpos[q[3]] = R.angle(1, c1), R.angle(2, c2), R.angle(4, c4), 0.0
                    mujoco.mj_kinematics(m, d)
                    p = d.site_xpos[tip]
                    v = -d.xmat[grip].reshape(3, 3)[:, 2]          # the way the claw points
                    if a < 90 and np.sign(v[1]) != np.sign(p[1]):
                        continue                                   # pointing back toward the rail: not useful
                    out[a].append((abs(p[1]) * CM, p[2] * CM, c1, c2, c4))
    return {a: np.array(v) for a, v in out.items() if v}, m, d, q


def stroke(pts, z, tol=0.6):
    """(nearest, furthest) tip distance from the centre line at height z (cm), or None."""
    b = pts[np.abs(pts[:, 1] - z) < tol]
    return (b[:, 0].min(), b[:, 0].max()) if len(b) else None


def main():
    B, m, d, q = bands()
    print("Claw tip reach with the arm square to the rail (distance out from the rail's centre line, cm):")
    for a, pts in B.items():
        print("  claw %2d deg below horizontal: tip height %.0f..%.0f cm" % (a, pts[:, 1].min(), pts[:, 1].max()))
    hz = B[0]
    print("\nHorizontal claw, by tip height:      in-and-out stroke")
    rows = []
    for z in np.arange(math.ceil(hz[:, 1].min()), hz[:, 1].max(), 2.0):
        s = stroke(hz, z)
        if s:
            rows.append((z, s))
            print("  tip %4.0f cm   %4.1f .. %4.1f cm out   (%.1f cm)" % (z, s[0], s[1], s[1] - s[0]))

    # an example "ladder shelf": boards chosen bottom-up so each gives >= 4 cm of stroke and clears the one below
    shelves, z = [], None
    for zt, (n, f) in rows:
        if f - n < 4.0:
            continue
        board = zt - GRIP_BELOW_TIP
        if z is None or board >= z + GRIP_BELOW_TIP + GRIPPER_HALF_HEIGHT + 4.0:   # room for the claw over the lower item
            shelves.append((zt, board, n, f)); z = zt
    print("\nExample ladder shelf (one side of the rail; the boards step outward as they go up):")
    for zt, board, n, f in shelves:
        print("  board top %4.1f cm, front edge %4.1f cm out, items up to %4.1f cm out (tip %4.0f cm)" % (board, n + 1, f, zt))

    # ---- picture: end view ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {0: "#d1495b", 30: "#edae49", 60: "#66a182", 90: "#00798c"}
    fig, (ax, tx) = plt.subplots(1, 2, figsize=(15, 9), gridspec_kw={"width_ratios": [1.6, 1]})
    for a, pts in B.items():
        ax.scatter(pts[:, 0], pts[:, 1], s=3, color=cols[a], alpha=.5, lw=0)
        ax.scatter(-pts[:, 0], pts[:, 1], s=3, color=cols[a], alpha=.5, lw=0)
        ax.plot([], [], color=cols[a], lw=6, label="claw %d deg below horizontal%s" % (a, "  (straight down)" if a == 90 else "  (level)" if a == 0 else ""))
    # glyphs showing the claw direction for each band
    for a, pts in B.items():
        c = pts[np.argsort(pts[:, 0])[len(pts) // 2]]
        dx, dz = 4 * math.cos(math.radians(a)), -4 * math.sin(math.radians(a))
        ax.annotate("", xy=(c[0] + dx, c[1] + dz), xytext=(c[0], c[1]), arrowprops=dict(arrowstyle="->", color="k", lw=1.5))
    # the rig
    ax.add_patch(plt.Rectangle((-8.5, 85.25), 17, 11, color="#1f8a96"))
    for wy in (7.68, -7.68):
        ax.add_patch(plt.Rectangle((wy - 0.3, 98.1), 0.6, 8.2, color="#888"))
    ax.axhline(0, color="k", lw=1)
    # example: draw the arm reaching the middle of each example shelf, and the shelf boards on the W side
    for zt, board, n, f in shelves:
        ax.add_patch(plt.Rectangle((n + 1, board - 1.5), 16, 1.5, color="#8b5a2b"))
        sel = hz[(np.abs(hz[:, 1] - zt) < 0.6)]
        c1, c2, c4 = sel[np.argmax(sel[:, 0])][2:5]
        d.qpos[q[1]], d.qpos[q[2]], d.qpos[q[4]] = R.angle(1, c1), R.angle(2, c2), R.angle(4, c4)
        mujoco.mj_kinematics(m, d)
        chain = [m.body(n_).id for n_ in ("arm_base", "upper_arm", "forearm", "wrist", "gripper")]
        pts = np.array([d.xpos[i] for i in chain] + [d.site_xpos[m.site("tip").id]]) * CM
        flip = 1 if pts[-1, 1] >= 0 else -1                # draw it on the shelf's side
        ax.plot(flip * pts[:, 1], pts[:, 2], color="#333", lw=2.5, alpha=.8, solid_capstyle="round")
        ax.plot([n + 17, n + 17], [0, board - 1.5], color="#8b5a2b", lw=2)                 # the board's support
        ax.add_patch(plt.Rectangle((f - 2.5, board), 3, 4, color="#d1495b", alpha=.9))      # an item
    ax.text(-58, 103, "rail", fontsize=9, color="#555")
    ax.set_xlim(-60, 75); ax.set_ylim(0, 110); ax.set_aspect("equal"); ax.grid(alpha=.3)
    ax.set_xticks(np.arange(-60, 76, 10)); ax.set_yticks(np.arange(0, 111, 10))
    ax.set_xlabel("y: out from the rail's centre line (cm)   (either side; drawn W to the right)")
    ax.set_ylabel("z: height above the floor (cm)")
    ax.set_title("End view: where the claw tip can be, by claw angle\n(arm square to the rail; example ladder shelf on the right)")
    ax.legend(loc="upper left", fontsize=8.5)

    lines = ["Claw angle  -> tip heights it can work at"]
    for a, pts in B.items():
        lines.append("  %2d deg     %3.0f .. %3.0f cm" % (a, pts[:, 1].min(), pts[:, 1].max()))
    lines += ["", "Level claw (shelf pick), by tip height:", "  tip    in-and-out stroke (cm out)"]
    for zt, (n, f) in rows:
        lines.append("  %3.0f    %4.1f .. %4.1f   (%4.1f)" % (zt, n, f, f - n))
    lines += ["", "Example ladder shelf (right):"]
    for zt, board, n, f in shelves:
        lines.append("  board top %4.1f cm, front at %4.1f cm out" % (board, n + 1))
    lines += ["", "Reading it:",
              " - straight down: plates 22-35 cm (iso.png)",
              " - level: shelves 43-70 cm high, but the",
              "   higher the shelf, the further out and",
              "   the shorter the reach in",
              " - in between, tilted: tiers 35-45 cm",
              " - shelves directly above one another",
              "   don't work: upper shelves have to step",
              "   OUT, like a ladder shelf leaning away",
              " - jaws close along the rail: grips items",
              "   from their sides (bottle, standing book)"]
    tx.axis("off")
    tx.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=9.5)
    fig.suptitle("LocomotionBot: shelves and stacks beside the rail (calibration 2026-12-07/08, limits as in reach.py)", fontsize=12)
    fig.tight_layout()
    out = os.path.join(HERE, "shelf.png")
    fig.savefig(out, dpi=105)
    print("Saved", out)


if __name__ == "__main__":
    main()
