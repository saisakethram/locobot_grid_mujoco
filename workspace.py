#!/usr/bin/env python3
"""Where the LocomotionBot can work: the claw's reach, swept along the rail, in the room's coordinates.
For planning physical props (cardboard platforms, boxes) under the rail.

    python workspace.py            prints the bounding boxes and draws workspace.png

Coordinates, all in cm, measured from things you can put a tape on:
    x  along the rail from the R end of the rail (0) toward the F end (102)
    y  across the rail from the rail's centre line, + = W (camera side)
    z  up from the floor

The space is a trough under the rail: at a distance off the centre line, the lowest reachable tip height rises
with the distance (the arm has to bend to get out there), the highest is ~36 cm everywhere. Beyond the frame
legs at the rail ends the arm would have to pass between them, so treat x 0..102 as the usable length.

"Claw straight down" is the working pose for picking: claw vertical, wrist roll free to set the jaw angle.
The numbers are for the claw TIP (the jaw ends): a 3 cm tall object on a platform is gripped with the tip
about 1-2 cm above the platform, so a platform top should sit roughly 1-2 cm below the tip heights shown.
Uses the joint/gripper calibration and limits in reach.py and the frame in model_rail.xml.
"""
import math, os
import numpy as np
import mujoco
import reach as R

HERE = os.path.dirname(os.path.abspath(__file__))
CM = 100.0
CELL = 0.01                     # occupancy grid, m


def planar_sets(limits):
    """Claw-tip points in the arm's plane: (s, z), s = distance from the base axis toward the heading
    (negative = the other way). Returns (claw straight down, any claw angle), and the model."""
    m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "model_rail.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    q = {sid: m.jnt_qposadr[m.joint(R.CAL[sid][0]).id] for sid in R.CAL}
    tip = m.site("tip").id
    d.qpos[q[0]] = math.pi / 2                       # heading +y, so s = world y - base y
    mujoco.mj_kinematics(m, d)
    base = d.xpos[m.body("arm_base").id].copy()
    base[2] = d.xpos[m.body("upper_arm").id][2]           # height of the shoulder axis

    def fk(c1, c2, c4):
        d.qpos[q[1]], d.qpos[q[2]], d.qpos[q[4]] = R.angle(1, c1), R.angle(2, c2), R.angle(4, c4)
        d.qpos[q[3]] = 0.0
        mujoco.mj_kinematics(m, d)
        p = d.site_xpos[tip]
        return p[1] - base[1], p[2]

    down, anyway = [], []
    for c1 in range(limits[1][0], limits[1][1] + 1, 3):
        for c2 in range(limits[2][0], limits[2][1] + 1, 3):
            c4 = R.count(4, -(R.angle(1, c1) + R.angle(2, c2)))
            if limits[4][0] <= c4 <= limits[4][1]:
                down.append(fk(c1, c2, c4))
            for c4b in range(limits[4][0], limits[4][1] + 1, 25):
                anyway.append(fk(c1, c2, c4b))
    return np.array(down), np.array(anyway), m, base


def footprint(pts_sz, headings, travel, xs, ys):
    """Grid (len(ys) x len(xs)) of cells the tip reaches: the in-plane points turned through the base's
    headings, then slid along the rail's travel."""
    s = pts_sz[:, 0][:, None]
    rx = (s * np.cos(headings)[None, :]).ravel()
    ry = (s * np.sin(headings)[None, :]).ravel()
    grid = np.zeros((len(ys), len(xs)), bool)
    iy = np.clip(np.round((ry - ys[0]) / CELL).astype(int), 0, len(ys) - 1)
    for row in np.unique(iy):
        sel = rx[iy == row]
        lo, hi = sel.min() + travel[0], sel.max() + travel[1]     # the rail fills every gap in between
        grid[row, (xs >= lo) & (xs <= hi)] = True                  # (travel 85 cm > any in-plane gap)
    return grid


def main():
    limits = dict(R.LIMITS)
    down, anyway, m, base = planar_sets(limits)
    rng = m.jnt_range[m.joint("bot_x").id]
    bot_x0 = m.body("bot").pos[0]
    travel = (bot_x0 + rng[0], bot_x0 + rng[1])                   # base axis x over the rail travel
    h_lo, h_hi = sorted(R.angle(0, c) for c in limits[0])
    headings = np.linspace(h_lo, h_hi, 181)
    xs = np.arange(-0.40, 1.42, CELL)
    ys = np.arange(-0.40, 0.40 + 1e-9, CELL)

    # ---- bounding boxes ----
    def box(pts):
        smax = np.abs(pts[:, 0]).max()
        fwd, back = pts[pts[:, 0] >= 0, 0].max(), -pts[pts[:, 0] <= 0, 0].min()
        # forward reach comes from the heading side (base covers the F half), back from the other side
        return (travel[0] - back, travel[1] + fwd), (-smax, smax), (pts[:, 1].min(), pts[:, 1].max())
    print("Coordinates in cm: x from the R end of the rail toward F, y from the centre line (+ = W), z from the floor.")
    print("Rail 0..102; the arm's base axis travels x %.1f .. %.1f (%.0f cm)." % (travel[0] * CM, travel[1] * CM, (travel[1] - travel[0]) * CM))
    for name, pts in (("claw straight down", down), ("any claw angle", anyway)):
        (x0, x1), (y0, y1), (z0, z1) = box(pts)
        print("%-19s x %5.1f .. %5.1f   y %+5.1f .. %+5.1f   z %4.1f .. %4.1f" % (
            name, x0 * CM, x1 * CM, y0 * CM, y1 * CM, z0 * CM, z1 * CM))

    # ---- claw-down footprints by height band ----
    zmin = down[:, 1].min()
    bands = []
    z = math.floor(zmin * 100) / 100
    while z < down[:, 1].max():
        sel = down[(down[:, 1] >= z) & (down[:, 1] < z + 0.03)]
        if len(sel) > 20:
            bands.append((z, z + 0.03, footprint(sel, headings, travel, xs, ys)))
        z += 0.03
    print("\nClaw straight down, by tip height (the area each band can reach; whole rail travel):")
    print("  tip height     across (y)          along (x) on the centre line")
    for z0, z1, g in bands:
        rows = np.where(g.any(axis=1))[0]
        mid = g[np.argmin(np.abs(ys)), :]
        print("  %4.1f-%4.1f cm   %+5.1f .. %+5.1f cm   %5.1f .. %5.1f cm" % (
            z0 * CM, z1 * CM, ys[rows[0]] * CM, ys[rows[-1]] * CM, xs[mid][0] * CM, xs[mid][-1] * CM))

    # ---- the trough: at a distance |y| off the centre line, the arm reaches out at least |y| (turned and slid
    # along the rail as needed), so the lowest tip height there is the lowest claw-down point with |s| >= |y| ----
    def trough(y):
        sel = down[np.abs(down[:, 0]) >= abs(y) - 1e-9]
        return (sel[:, 1].min(), sel[:, 1].max()) if len(sel) else (None, None)
    print("\nAway from the rail ends (any x the base can be slid to), claw straight down:")
    print("  off the centre line   tip height        jaws: within this of the rail direction")
    smax = np.abs(down[:, 0]).max()
    for yy in np.arange(0, smax + 0.001, 0.025):
        lo, hi = trough(yy)
        if lo is None:
            continue
        jaws = "any angle" if yy < 0.005 else "+-%.0f deg" % (90 - math.degrees(math.asin(min(1.0, yy / smax))))
        print("     %4.1f cm            %4.1f .. %4.1f cm    %s" % (yy * CM, lo * CM, hi * CM, jaws))

    # ---- picture ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    cols = ["#0b6e78", "#1f8a96", "#4aa3c9", "#8aa8dd", "#a88ad1", "#d18aa8", "#d1a88a"]
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.3, 1], height_ratios=[1.15, 1])
    top, end, side, note = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    legs = [(-0.035, 0.035), (-0.035, -0.070), (1.020, 0.035), (1.020, -0.070)]   # (x, y) corner, 3.5 x 3.5 cm

    # top view: each band's outline (bands overlap: a higher band reaches wider)
    for (z0, z1, g), col in zip(bands, cols):
        top.contourf(xs * CM, ys * CM, g.astype(float), levels=[0.5, 1.5], colors=[col], alpha=0.18)
        top.contour(xs * CM, ys * CM, g.astype(float), levels=[0.5], colors=[col], linewidths=1.6)
        top.plot([], [], color=col, lw=6, alpha=.6, label="tip %d-%d cm high" % (round(z0 * CM), round(z1 * CM)))
    top.add_patch(Rectangle((0, -7.68), 102, 15.36, fill=False, ec="#666", lw=1.2, ls="--"))
    top.text(1, 8.3, "rail channels (102 cm)", fontsize=8, color="#555")
    for lx, ly in legs:
        top.add_patch(Rectangle((lx * CM, ly * CM), 3.5, 3.5, color="#c0392b"))
    top.text(-14, -14, "frame legs\n(floor to rail)", fontsize=8, color="#c0392b")
    top.plot([travel[0] * CM, travel[1] * CM], [0, 0], color="#333", lw=2)
    top.text(travel[0] * CM + 2, 1.2, "arm base travel %.0f cm" % ((travel[1] - travel[0]) * CM), fontsize=8)
    top.annotate("", xy=(132, 30), xytext=(112, 30), arrowprops=dict(arrowstyle="->"))
    top.text(112, 31.5, "F", fontsize=9)
    top.set_title("Top view: where the claw can pick (claw straight down)")
    top.set_xlabel("x: along the rail from its R end (cm)")
    top.set_ylabel("y: across, from the centre line (cm)   + = W, camera side")
    top.set_aspect("equal"); top.grid(alpha=.3)
    top.set_xticks(np.arange(-40, 145, 10)); top.set_yticks(np.arange(-40, 41, 10))
    top.set_xlim(-38, 140); top.set_ylim(-36, 36)
    top.legend(loc="upper left", fontsize=7.5, ncol=2)

    # end view (looking along the rail): the cross-section, same anywhere mid-travel
    end.scatter(anyway[:, 0] * CM, anyway[:, 1] * CM, s=2, color="#d5dde6", label="any claw angle")
    yy = np.linspace(-smax, smax, 201)
    tz = np.array([trough(v) for v in yy], float)
    end.fill_between(yy * CM, tz[:, 0] * CM, tz[:, 1] * CM, color="#1f8a96", alpha=.25, lw=0,
                     label="claw down, arm turned + slid")
    end.scatter(down[:, 0] * CM, down[:, 1] * CM, s=2, color="#1f8a96", label="claw down, arm square to rail")
    end.axhline(0, color="#444", lw=1)
    end.plot([0], [base[2] * CM], "ko", ms=4); end.text(1.5, base[2] * CM, "shoulder", fontsize=8)
    end.axhline(101.75, color="#888", lw=3); end.text(-38, 103, "rail", fontsize=8, color="#555")
    end.set_title("End view: the cross-section\n(same anywhere between the legs)")
    end.set_xlabel("y (cm)   + = W"); end.set_ylabel("z: height above floor (cm)")
    end.set_xlim(-40, 40); end.set_ylim(0, 110); end.set_aspect("equal"); end.grid(alpha=.3)
    end.legend(loc="upper right", fontsize=7.5)

    # side view (looking across from W): claw-down envelope along x, both ends
    fwd = down[down[:, 0] >= 0]; back = down[down[:, 0] <= 0]
    for t, col in ((travel[0], "#4aa3c9"), (travel[1], "#4aa3c9")):
        side.scatter((t + fwd[:, 0]) * CM, fwd[:, 1] * CM, s=1.5, color=col)
        side.scatter((t + back[:, 0]) * CM, back[:, 1] * CM, s=1.5, color=col)
    zlo, zhi = down[:, 1].min(), down[:, 1].max()
    side.add_patch(Rectangle((travel[0] * CM, zlo * CM), (travel[1] - travel[0]) * CM, (zhi - zlo) * CM, color="#4aa3c9", alpha=.25, lw=0))
    side.add_patch(Rectangle((0, 101.75 - 1.5), 102, 3, color="#888"))
    for lx in (-0.035, 1.020):
        side.add_patch(Rectangle((lx * CM, 0), 3.5, 106.7, color="#c0392b", alpha=.8))
    side.axhline(0, color="#444", lw=1)
    side.set_title("Side view: claw-down tip band along the whole rail (arm along the rail at the ends)")
    side.set_xlabel("x: along the rail from its R end (cm)"); side.set_ylabel("z (cm)")
    side.set_xlim(-38, 140); side.set_ylim(0, 110); side.set_aspect("equal"); side.grid(alpha=.3)
    side.set_xticks(np.arange(-30, 141, 10))

    # notes: the numbers to build with
    (x0, x1), (y0, y1), (z0, z1) = box(down)
    lines = ["Bounding box, claw straight down (tip):",
             "  x  %.0f .. %.0f cm   y  %+.0f .. %+.0f cm   z  %.0f .. %.0f cm" % (x0 * CM, x1 * CM, y0 * CM, y1 * CM, z0 * CM, z1 * CM),
             "", "It is a trough, not a box (between the legs):",
             "  off centre line    lowest tip    highest"]
    for v in (0, 0.05, 0.10, 0.15, 0.20, 0.25):
        lo, hi = trough(v)
        if lo is not None:
            lines.append("     %2d cm            %4.1f cm     %4.1f cm" % (round(v * CM), lo * CM, hi * CM))
    lines += ["", "For props:",
              "  - nothing reachable below ~%d cm: build platforms" % round(zmin * CM),
              "  - further off the centre line = higher platform",
              "  - jaws within +-(90 - asin(|y|/%.0f cm)) deg of the" % (smax * CM),
              "    rail direction: any at y=0, along it at the edge",
              "  - keep clear of the red legs; beyond them the",
              "    arm would pass between them (7 cm gap)",
              "  - jaws open 38 mm max: objects up to ~35 mm wide",
              "", "Tip heights: platform top ~1-2 cm lower."]
    note.axis("off")
    note.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=9)
    fig.suptitle("LocomotionBot workspace on the single rail  (calibration 2026-12-07/08, limits as in reach.py)", fontsize=12)
    fig.tight_layout()
    out = os.path.join(HERE, "workspace.png")
    fig.savefig(out, dpi=110)
    print("\nSaved", out)


if __name__ == "__main__":
    main()
