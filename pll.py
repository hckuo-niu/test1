import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.patches import Rectangle, Circle
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec


# ---------- Explanatory visuals ----------
def draw_block(ax_block):
    ax_block.clear()
    ax_block.set_xlim(0, 12)
    ax_block.set_ylim(0, 7)
    ax_block.axis("off")
    ax_block.set_title("SRF-PLL + Weak-Grid Coupling (Educational Model)", fontsize=11)

    def add_block(x, y, w, h, label):
        rect = Rectangle((x, y), w, h, fill=False, linewidth=1.4)
        ax_block.add_patch(rect)
        ax_block.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9)

    def add_arrow(x0, y0, x1, y1):
        ax_block.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="->", lw=1.2),
        )

    # Main PLL path
    sum_center = (1.5, 4.4)
    sum_circle = Circle(sum_center, 0.28, fill=False, linewidth=1.3)
    ax_block.add_patch(sum_circle)
    ax_block.text(sum_center[0], sum_center[1], "Σ", ha="center", va="center", fontsize=10)
    ax_block.text(sum_center[0] - 0.45, sum_center[1] + 0.45, "+", fontsize=9)
    ax_block.text(sum_center[0] - 0.45, sum_center[1] - 0.65, "−", fontsize=9)

    add_block(2.4, 3.8, 2.2, 1.2, "Phase Detector\ngain V")
    add_block(5.3, 3.8, 2.0, 1.2, "PI\nKp + Ki/s")
    add_block(8.0, 3.8, 1.4, 1.2, "1/s")

    ax_block.text(10.2, 4.4, r"$\hat{\theta}$", fontsize=11, va="center")
    ax_block.text(0.05, 5.2, r"$\theta_{meas}$", fontsize=10)

    add_arrow(0.7, 4.4, 1.22, 4.4)
    add_arrow(1.78, 4.4, 2.4, 4.4)
    add_arrow(4.6, 4.4, 5.3, 4.4)
    add_arrow(7.3, 4.4, 8.0, 4.4)
    add_arrow(9.4, 4.4, 10.0, 4.4)

    # Feedback into subtraction input
    add_arrow(10.0, 4.4, 10.0, 2.8)
    add_arrow(10.0, 2.8, 1.5, 2.8)
    add_arrow(1.5, 2.8, 1.5, 4.12)

    # Weak-grid coupling path
    add_block(4.2, 1.0, 3.2, 1.1, r"$x_{dot}=\omega_g(k\hat{\theta}-x)$")
    ax_block.text(1.0, 1.55, r"$\theta_{grid}$", fontsize=10)
    ax_block.text(7.95, 1.55, r"$x$", fontsize=10)
    ax_block.text(8.7, 1.55, r"$\theta_{meas}=\theta_{grid}+x$", fontsize=9)

    add_arrow(10.0, 3.8, 10.0, 1.55)
    add_arrow(10.0, 1.55, 7.4, 1.55)
    add_arrow(1.7, 1.55, 4.2, 1.55)
    add_arrow(7.4, 1.55, 8.55, 1.55)
    add_arrow(8.55, 1.55, 8.55, 4.95)
    add_arrow(8.55, 4.95, 1.22, 4.95)
    add_arrow(1.22, 4.95, 1.22, 4.66)


def bode_plot(ax_mag, ax_phase, Kp, Ki, V, k, wg_rad):
    ax_mag.clear()
    ax_phase.clear()

    w = np.logspace(0, 3, 1000)  # rad/s
    s = 1j * w

    l_pll = V * (Kp + Ki / s) * (1 / s)
    g_grid = 1 + (k * wg_rad) / (s + wg_rad)
    l_total = l_pll * g_grid

    mag_db = 20 * np.log10(np.maximum(np.abs(l_total), 1e-16))
    phase_deg = np.unwrap(np.angle(l_total)) * 180 / np.pi
    f_hz = w / (2 * np.pi)

    ax_mag.semilogx(f_hz, mag_db, color="tab:blue", lw=1.8)
    ax_mag.axhline(0, color="gray", lw=1.0, ls="--", alpha=0.7)
    ax_mag.set_ylabel("Magnitude (dB)")
    ax_mag.set_title("Open-loop Bode: L_total(jω)")
    ax_mag.grid(True, which="both", alpha=0.3)

    ax_phase.semilogx(f_hz, phase_deg, color="tab:orange", lw=1.8)
    ax_phase.set_ylabel("Phase (deg)")
    ax_phase.set_xlabel("Frequency (Hz)")
    ax_phase.grid(True, which="both", alpha=0.3)

    crossings = np.where(np.diff(np.sign(mag_db)) != 0)[0]
    if crossings.size:
        i = crossings[0]
        w1, w2 = w[i], w[i + 1]
        m1, m2 = mag_db[i], mag_db[i + 1]
        frac = 0.0 if np.isclose(m2, m1) else (0.0 - m1) / (m2 - m1)
        w_gc = w1 + frac * (w2 - w1)
        f_gc = w_gc / (2 * np.pi)

        p1, p2 = phase_deg[i], phase_deg[i + 1]
        phase_gc = p1 + frac * (p2 - p1)
        pm = 180 + phase_gc

        ax_mag.axvline(f_gc, color="crimson", ls=":", lw=1.3)
        ax_mag.plot([f_gc], [0], "o", color="crimson", ms=5)

        ax_phase.axvline(f_gc, color="crimson", ls=":", lw=1.3)
        ax_phase.plot([f_gc], [phase_gc], "o", color="crimson", ms=5)
        ax_phase.text(
            0.02,
            0.05,
            f"f_gc={f_gc:.2f} Hz, PM={pm:.1f}°",
            transform=ax_phase.transAxes,
            fontsize=9,
            bbox=dict(facecolor="white", edgecolor="crimson", alpha=0.85),
        )
    else:
        ax_mag.text(
            0.02,
            0.08,
            "No crossover in band",
            transform=ax_mag.transAxes,
            color="crimson",
            fontsize=9,
            bbox=dict(facecolor="white", edgecolor="crimson", alpha=0.85),
        )


# ---------- Core simulation (minimal-but-insightful) ----------
def simulate(
    T=3.0,
    dt=1e-4,
    f0=60.0,
    zeta=0.707,
    w_bw=2 * np.pi * 20,
    k=0.0,
    wg=2 * np.pi * 50,
    step_deg=5.0,
):
    """
    Educational model:
    - PLL small-signal (2nd order) designed by bandwidth w_bw and damping zeta.
    - Weak-grid coupling: measured phase = true phase + x,
      where x is a 1st-order filtered version of PLL's estimated phase (self-influence).
      x_dot = wg*(k*theta_hat - x)
    """
    n = int(T / dt)
    t = np.arange(n) * dt

    # PLL gains (assuming V=1 pu)
    Ki = w_bw**2
    Kp = 2 * zeta * w_bw

    theta_hat = 0.0
    xi = 0.0
    x = 0.0

    theta_grid = np.zeros(n)
    step = np.deg2rad(step_deg)
    theta_grid[int(0.2 / dt) :] = step

    th_hat = np.zeros(n)
    th_meas = np.zeros(n)
    vq_err = np.zeros(n)
    x_log = np.zeros(n)

    for i in range(n):
        theta_meas = theta_grid[i] + x
        e = theta_meas - theta_hat

        xi += Ki * e * dt
        domega = Kp * e + xi
        theta_hat += domega * dt

        x += wg * (k * theta_hat - x) * dt

        th_hat[i] = theta_hat
        th_meas[i] = theta_meas
        vq_err[i] = e
        x_log[i] = x

    return t, theta_grid, th_meas, th_hat, vq_err, x_log


# ---------- Interactive UI ----------
def main():
    T = 3.0
    dt = 1e-4

    zeta0 = 0.707
    bw0_hz = 20.0
    k0 = 0.05
    wg0_hz = 50.0
    step0 = 5.0

    t, thg, thm, thh, e, x = simulate(
        T=T,
        dt=dt,
        zeta=zeta0,
        w_bw=2 * np.pi * bw0_hz,
        k=k0,
        wg=2 * np.pi * wg0_hz,
        step_deg=step0,
    )

    fig = plt.figure(figsize=(14, 8))
    gs = GridSpec(2, 2, figure=fig)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax_block = fig.add_subplot(gs[0, 1])

    gs_bode = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.18)
    ax_mag = fig.add_subplot(gs_bode[0, 0])
    ax_phase = fig.add_subplot(gs_bode[1, 0], sharex=ax_mag)

    l1, = ax1.plot(t, np.rad2deg(thg), label="θ_grid", linewidth=1.8)
    l2, = ax1.plot(t, np.rad2deg(thm), label="θ_meas", linestyle="--", linewidth=1.5)
    l3, = ax1.plot(t, np.rad2deg(thh), label="θ_hat", linewidth=1.8)
    ax1.set_ylabel("Phase (deg)")
    ax1.set_title("Time-domain phase trajectories")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    l4, = ax2.plot(t, np.rad2deg(e), label="e = θ_meas-θ_hat")
    l5, = ax2.plot(t, np.rad2deg(x), label="x (self-influence)", linestyle="--")
    ax2.set_ylabel("Degrees")
    ax2.set_xlabel("Time (s)")
    ax2.set_title("Error / weak-grid coupling state")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    plt.subplots_adjust(left=0.08, right=0.98, bottom=0.22, top=0.93, wspace=0.24, hspace=0.28)

    ax_bw = plt.axes([0.10, 0.14, 0.75, 0.03])
    ax_ze = plt.axes([0.10, 0.10, 0.75, 0.03])
    ax_k = plt.axes([0.10, 0.06, 0.75, 0.03])
    ax_wg = plt.axes([0.10, 0.02, 0.75, 0.03])

    s_bw = Slider(ax_bw, "PLL BW (Hz)", 2.0, 60.0, valinit=bw0_hz, valstep=1.0)
    s_ze = Slider(ax_ze, "ζ (damping)", 0.2, 1.2, valinit=zeta0, valstep=0.01)
    s_k = Slider(ax_k, "Coupling k", 0.0, 0.6, valinit=k0, valstep=0.01)
    s_wg = Slider(ax_wg, "Grid speed wg (Hz)", 5.0, 200.0, valinit=wg0_hz, valstep=1.0)

    ax_reset = plt.axes([0.87, 0.11, 0.10, 0.06])
    btn = Button(ax_reset, "Reset")

    def update(_):
        bw = s_bw.val
        ze = s_ze.val
        k = s_k.val
        wg_hz = s_wg.val

        V = 1.0
        w_bw = 2 * np.pi * bw
        Ki = w_bw**2 / V
        Kp = 2 * ze * w_bw / V

        _, thg_new, thm_new, thh_new, e_new, x_new = simulate(
            T=T,
            dt=dt,
            zeta=ze,
            w_bw=w_bw,
            k=k,
            wg=2 * np.pi * wg_hz,
            step_deg=step0,
        )

        l1.set_ydata(np.rad2deg(thg_new))
        l2.set_ydata(np.rad2deg(thm_new))
        l3.set_ydata(np.rad2deg(thh_new))
        l4.set_ydata(np.rad2deg(e_new))
        l5.set_ydata(np.rad2deg(x_new))

        for axis in (ax1, ax2):
            axis.relim()
            axis.autoscale_view()

        draw_block(ax_block)
        bode_plot(ax_mag, ax_phase, Kp, Ki, V, k, wg_rad=2 * np.pi * wg_hz)

        fig.canvas.draw_idle()

    def reset(_):
        s_bw.reset()
        s_ze.reset()
        s_k.reset()
        s_wg.reset()

    s_bw.on_changed(update)
    s_ze.on_changed(update)
    s_k.on_changed(update)
    s_wg.on_changed(update)
    btn.on_clicked(reset)

    # initial draw of explanatory panels
    V0 = 1.0
    w_bw0 = 2 * np.pi * bw0_hz
    Ki0 = w_bw0**2 / V0
    Kp0 = 2 * zeta0 * w_bw0 / V0
    draw_block(ax_block)
    bode_plot(ax_mag, ax_phase, Kp0, Ki0, V0, k0, wg_rad=2 * np.pi * wg0_hz)

    fig.suptitle("Low-SCR Proxy → PLL Oscillation Intuition Dashboard")
    plt.show()


if __name__ == "__main__":
    main()
