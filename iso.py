#!/usr/bin/env python3
"""Isometric drawing of the LocomotionBot rig and the space where it can pick things up, for planning
cardboard plates/platforms to keep items on.

    python iso.py           draws iso.png (and prints the example plates)

Coordinates in cm, as in workspace.py: x along the rail from its R end (0) to the F end (102), y across
from the rail's centre line (+ = W, camera side), z up from the floor.

PLATE ZONE: where the TOP SURFACE of a plate can be, such that the claw (straight down) can pick an item
lying on it. The claw tip comes down to about TIP_ABOVE_PLATE above the plate, so the plate zone is the
claw-tip zone lowered by that much. Its floor rises away from the centre line and near the rail ends; its
ceiling is flat. Only x 0..102 (between the frame legs) is used.
"""
import math, os
import numpy as np
import reach as R
import workspace as W

HERE = os.path.dirname(os.path.abspath(__file__))
CM = 100.0
LEG_CLEAR = 2.0                 # cm kept clear of the frame legs at the rail ends
TIP_ABOVE_PLATE = 1.5           # cm: claw tip height above the plate when gripping a small item on it
# example plates: (name, y from, y to, top height) in cm; x extent is worked out to stay inside the zone
PLATES = [("A  centre plate", -10, 10, 25.0),
          ("B  W side step", 10, 20, 30.0),
          ("C  E side step", -20, -10, 30.0)]


def plate_zone(down, travel, xs, ys):
    """Lowest and highest plate-top height (cm) at each (x, y) grid point; NaN where nothing is reachable."""
    s, z = down[:, 0], down[:, 1]
    r = np.abs(s)
    lo = np.full((len(ys), len(xs)), np.nan)
    hi = np.full_like(lo, np.nan)
    for i, y in enumerate(ys):
        ok = r >= abs(y)
        dx = np.sqrt(np.maximum(r ** 2 - y ** 2, 0))          # how far along the rail the tip is from the base axis
        for j, x in enumerate(xs):
            if x < travel[0]:                                   # behind the R-most base position: reach back
                sel = ok & (s < 0) & (dx >= travel[0] - x)
            elif x > travel[1]:                                 # past the F-most base position: reach forward
                sel = ok & (s > 0) & (dx >= x - travel[1])
            else:                                               # the rail can put the base anywhere needed
                sel = ok
            if sel.any():
                lo[i, j] = z[sel].min() * CM - TIP_ABOVE_PLATE
                hi[i, j] = z[sel].max() * CM - TIP_ABOVE_PLATE
    return lo, hi


def fit_plate(lo, hi, xs, ys, y0, y1, top):
    """The longest x run (cm) over which a plate spanning y0..y1 with this top height is inside the zone."""
    rows = (ys * CM >= y0 - 1e-6) & (ys * CM <= y1 + 1e-6)
    good = np.all((lo[rows] <= top) & (hi[rows] >= top), axis=0)
    best, run, start = (None, None), 0, None
    for j, g in enumerate(good):
        if g:
            start = j if start is None else start
            if j - start + 1 > run:
                run, best = j - start + 1, (xs[start] * CM, xs[j] * CM)
        else:
            start = None
    return best


def box(ax, x0, x1, y0, y1, z0, z1, color, alpha=1.0, ec="#333", lw=0.4, zorder=1):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    faces = [[v[i] for i in f] for f in ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4))]
    ax.add_collection3d(Poly3DCollection(faces, facecolor=color, alpha=alpha, edgecolor=ec, linewidth=lw, zorder=zorder))


def iso_axes(ax, xlim, ylim, zlim):
    ax.set_proj_type("ortho")
    ax.computed_zorder = False                             # draw in the order given: matplotlib sorts 3D badly
    ax.view_init(elev=35.264, azim=125)                    # from the W side, looking toward the R end a little
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_zlim(*zlim)
    ax.set_box_aspect((xlim[1] - xlim[0], ylim[1] - ylim[0], zlim[1] - zlim[0]))
    ax.set_xlabel("x along rail (cm)"); ax.set_ylabel("y across (cm)"); ax.set_zlabel("z (cm)")
    ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False


def main():
    import mujoco
    down, _, m, _ = W.planar_sets(dict(R.LIMITS))
    rng = m.jnt_range[m.joint("bot_x").id]
    bot_x0 = m.body("bot").pos[0]
    travel = (bot_x0 + rng[0], bot_x0 + rng[1])
    xs = np.arange(0.0, 1.0201, 0.01)
    ys = np.arange(-0.26, 0.2601, 0.01)
    lo, hi = plate_zone(down, travel, xs, ys)
    ceiling = np.nanmax(hi)

    plates = []
    print("Plate zone: plate tops from %.1f cm (centre line, mid-rail) up to %.1f cm." % (np.nanmin(lo), ceiling))
    print("Example plates (top surface; x is where it fits):")
    for name, y0, y1, top in PLATES:
        x0, x1 = fit_plate(lo, hi, xs, ys, y0, y1, top)
        x0, x1 = max(x0, LEG_CLEAR), min(x1, 102 - LEG_CLEAR)
        plates.append((name, x0, x1, y0, y1, top))
        print("  %-16s x %5.1f .. %5.1f   y %+5.1f .. %+5.1f   top %4.1f cm   (%.0f x %.0f cm)" % (
            name, x0, x1, y0, y1, top, x1 - x0, y1 - y0))

    # the arm at park, for scale
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    chain = [m.body(n).id for n in ("arm_base", "upper_arm")]
    b = m.body("upper_arm").id
    while True:
        kids = [i for i in range(m.nbody) if m.body_parentid[i] == b and m.body(i).name not in ("link2_r", "link2_l", "link_l")]
        if not kids:
            break
        b = kids[0]; chain.append(b)
    arm = np.array([d.xpos[i] for i in chain] + [d.site_xpos[m.site("tip").id]]) * CM

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm as mcm
    fig = plt.figure(figsize=(17, 11))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], height_ratios=[1.25, 1])
    a1 = fig.add_subplot(gs[:, 0], projection="3d")
    a2 = fig.add_subplot(gs[0, 1], projection="3d")
    a3 = fig.add_subplot(gs[1, 1])
    X, Y = np.meshgrid(xs * CM, ys * CM)
    plate_cols = ["#e8b04a", "#7fb77e", "#7fb77e"]

    def legs(ax, full, near):
        for lx in (-3.5, 102.0):                                # frame legs (35 mm C-section posts)
            for ly in ((3.5,) if near else (-7.0,)):             # the viewer is on the W (+y) side
                box(ax, lx, lx + 3.5, ly, ly + 3.5, 0, 106.7 if full else 45, "#c0392b", 0.95, zorder=8 if near else 0)

    def rig(ax, full):
        if full:
            for wy in (7.68, -7.68):                            # rail channels
                box(ax, 0, 102, wy - 0.2, wy + 0.2, 98.1, 106.3, "#888", 0.9, zorder=6)
            for lx in (-1.75, 103.75):                          # tie rods
                ax.plot([lx, lx], [-15, 15], [101.75, 101.75], color="#555", lw=1.5)
            bx = travel[0] * 0 + bot_x0 * CM
            box(ax, bx - 8.5, bx + 8.5, -8.5, 8.5, 85.25, 96.25, "#1f8a96", 0.9, zorder=7)   # chassis
            ax.plot(arm[:, 0], arm[:, 1], arm[:, 2], color="#222", lw=3, solid_capstyle="round", zorder=7)
        ax.plot([0, 102, 102, 0, 0], [-26, -26, 26, 26, -26], [0, 0, 0, 0, 0], color="#aaa", lw=0.8)

    def zone(ax, alpha_floor=0.75):
        Z = np.where(np.isnan(lo), np.nan, lo)
        ax.plot_surface(X, Y, Z, cmap=mcm.viridis, vmin=22, vmax=36, alpha=alpha_floor, linewidth=0,
                        rstride=1, cstride=2, antialiased=False, shade=False, zorder=1)
        H = np.where(np.isnan(lo), np.nan, hi)
        ax.plot_surface(X, Y, H, color="#9ec5e8", alpha=0.15, linewidth=0, shade=False, zorder=5)
        # outline of the ceiling
        rows = np.where(~np.isnan(lo).all(axis=1))[0]
        ax.plot([0, 102, 102, 0, 0], [ys[rows[0]] * CM] * 2 + [ys[rows[-1]] * CM] * 2 + [ys[rows[0]] * CM],
                [ceiling] * 5, color="#4a7fb0", lw=0.8, ls="--", zorder=5)

    def draw_plates(ax, labels):
        for (name, x0, x1, y0, y1, top), col in zip(plates, plate_cols):
            box(ax, x0, x1, y0, y1, 0, top - 0.5, col, 0.10, ec=col, lw=0.3, zorder=2)   # what it stands on
            box(ax, x0, x1, y0, y1, top - 0.5, top, col, 1.0, lw=0.6, zorder=3)          # the plate
            if labels:
                ax.text((x0 + x1) / 2, (y0 + y1) / 2, top + 2, name.split()[0], fontsize=12, weight="bold", ha="center", zorder=9)

    # 1: the whole rig
    legs(a1, True, False); zone(a1, 0.55); draw_plates(a1, False); rig(a1, True); legs(a1, True, True)
    iso_axes(a1, (-10, 115), (-40, 40), (0, 110))
    a1.set_title("The rig (claw at park, hanging straight)\nred: frame legs   coloured: where plate tops can be", fontsize=10)

    # 2: close-up of the plate zone with the example plates
    legs(a2, False, False); zone(a2, 0.35); draw_plates(a2, True); rig(a2, False); legs(a2, False, True)
    iso_axes(a2, (-5, 107), (-28, 28), (0, 40))
    a2.set_zticks([0, 10, 20, 24, 30, 36])
    a2.set_title("Plate zone close-up: plate tops can go anywhere between the coloured floor and the dashed ceiling\n"
                 "(floor colour = lowest allowed top, %.0f-%.0f cm)  with three example plates A, B, C" % (np.nanmin(lo), ceiling), fontsize=10)

    # 3: dimensioned plan of the plates
    cs = a3.contourf(xs * CM, ys * CM, lo, levels=np.arange(22, 36.1, 1), cmap=mcm.viridis, alpha=0.8)
    cbar = fig.colorbar(cs, ax=a3, fraction=0.025, pad=0.01)
    cbar.set_label("lowest allowed plate top (cm)")
    for (name, x0, x1, y0, y1, top), col in zip(plates, plate_cols):
        a3.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="k", lw=1.6))
        a3.text((x0 + x1) / 2, (y0 + y1) / 2, "%s\n%.0f x %.0f cm, top %.0f cm\nx %.0f..%.0f" % (
            name, x1 - x0, y1 - y0, top, x0, x1), ha="center", va="center", fontsize=8.5,
            bbox=dict(fc="white", ec="none", alpha=0.75))
    for lx in (-3.5, 102.0):
        for ly in (3.5, -7.0):
            a3.add_patch(plt.Rectangle((lx, ly), 3.5, 3.5, color="#c0392b"))
    a3.axhline(0, color="k", lw=0.5, ls=":")
    a3.annotate("", xy=(112, -24), xytext=(100, -24), arrowprops=dict(arrowstyle="->"))
    a3.text(100, -22.5, "F", fontsize=9)
    a3.set_xlim(-6, 114); a3.set_ylim(-27, 27); a3.set_aspect("equal"); a3.grid(alpha=.3)
    a3.set_xticks(np.arange(0, 111, 10)); a3.set_yticks(np.arange(-25, 26, 5))
    a3.set_xlabel("x: along the rail from its R end (cm)"); a3.set_ylabel("y (cm)   + = W, camera side")
    a3.set_title("Plan (top view): plates and the lowest allowed plate top under each spot (ceiling %.0f cm everywhere)" % ceiling, fontsize=10)

    fig.suptitle("LocomotionBot: where to put plates for items to pick (claw straight down, tip %.1f cm above the plate)" % TIP_ABOVE_PLATE, fontsize=12)
    fig.subplots_adjust(left=0.02, right=0.97, top=0.93, bottom=0.05, wspace=0.05, hspace=0.12)
    out = os.path.join(HERE, "iso.png")
    fig.savefig(out, dpi=105)
    print("Saved", out)


if __name__ == "__main__":
    main()
