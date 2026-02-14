import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

from scipy import signal
from matplotlib.patches import Rectangle

def bode_plot(ax_mag, ax_phase, Kp, Ki, V, k, wg):
    s = signal.lti([1, 0], [1])  # dummy

    # PLL part: V*(Kp + Ki/s)*(1/s)
    num_pll = [V*Kp, V*Ki]
    den_pll = [1, 0, 0]  # s^2

    # Weak grid: 1 + k*wg/(s+wg)
    num_g = [k*wg]
    den_g = [1, wg]

    # Combine 1 + Ggrid
    num_total = np.polymul(num_pll, [1, wg] )
    den_total = np.polymul(den_pll, [1, wg])

    # approximate multiplication (educational)
    sys = signal.lti(num_total, den_total)

    w = np.logspace(0, 3, 1000)
    w, mag, phase = signal.bode(sys, w)

    ax_mag.clear()
    ax_phase.clear()

    ax_mag.semilogx(w/(2*np.pi), mag)
    ax_mag.set_ylabel("Magnitude (dB)")
    ax_mag.grid(True, which="both", alpha=0.3)

    ax_phase.semilogx(w/(2*np.pi), phase)
    ax_phase.set_ylabel("Phase (deg)")
    ax_phase.set_xlabel("Frequency (Hz)")
    ax_phase.grid(True, which="both", alpha=0.3)

def draw_block(ax):
    ax.clear()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')

    # Blocks
    blocks = [
        (1,3,"Vq"),
        (3,3,"PI"),
        (5,3,"1/s"),
        (7,3,"θ̂")
    ]

    for x,y,label in blocks:
        rect = Rectangle((x,y),1.2,0.8, fill=False)
        ax.add_patch(rect)
        ax.text(x+0.6,y+0.4,label,ha='center',va='center')

    # arrows
    ax.arrow(2.2,3.4,0.6,0,head_width=0.2,length_includes_head=True)
    ax.arrow(4.2,3.4,0.6,0,head_width=0.2,length_includes_head=True)
    ax.arrow(6.2,3.4,0.6,0,head_width=0.2,length_includes_head=True)

    ax.text(1,4.5,"SRF-PLL Small Signal Model",fontsize=10)


# ---------- Core simulation (minimal-but-insightful) ----------
def simulate(T=3.0, dt=1e-4, f0=60.0, zeta=0.707, w_bw=2*np.pi*20,
             k=0.0, wg=2*np.pi*50, step_deg=5.0):
    """
    Educational model:
    - PLL small-signal (2nd order) designed by bandwidth w_bw and damping zeta.
    - Weak-grid coupling: measured phase = true phase + x,
      where x is a 1st-order filtered version of PLL's estimated phase (self-influence).
      x_dot = wg*(k*theta_hat - x)

    This creates an additional feedback path that can reduce phase margin and induce oscillation
    when k is large and wg is small (proxy for low SCR).

    Inputs:
      step_deg: a sudden grid phase jump (degrees) at t=0.2s.
    """
    n = int(T/dt)
    t = np.arange(n)*dt

    # PLL gains (assuming V=1 pu)
    # Ki = w_bw^2, Kp = 2*zeta*w_bw
    Ki = w_bw**2
    Kp = 2*zeta*w_bw

    # States
    theta_hat = 0.0       # estimated phase
    xi = 0.0              # PI integrator state (produces omega correction)
    x = 0.0               # weak-grid coupling state (phase disturbance)

    # True grid phase with a step
    theta_grid = np.zeros(n)
    step = np.deg2rad(step_deg)
    theta_grid[int(0.2/dt):] = step  # phase jump at 0.2s

    # Logs
    th_hat = np.zeros(n)
    th_meas = np.zeros(n)
    vq_err = np.zeros(n)
    x_log = np.zeros(n)

    for i in range(n):
        # measured phase includes coupling (self-influence through weak grid)
        theta_meas = theta_grid[i] + x

        # PLL phase error (small-signal): vq ~ (theta_meas - theta_hat)
        e = theta_meas - theta_hat

        # PI controller -> frequency correction (rad/s)
        xi += Ki * e * dt
        domega = Kp * e + xi

        # integrate estimated phase
        theta_hat += domega * dt

        # weak-grid coupling dynamics (1st-order)
        # x tends to k*theta_hat, filtered by wg
        x += wg * (k*theta_hat - x) * dt

        # log
        th_hat[i] = theta_hat
        th_meas[i] = theta_meas
        vq_err[i] = e
        x_log[i] = x

    return t, theta_grid, th_meas, th_hat, vq_err, x_log


# ---------- Interactive UI ----------
def main():
    # initial params
    T = 3.0
    dt = 1e-4

    zeta0 = 0.707
    bw0_hz = 20.0
    k0 = 0.05
    wg0_hz = 50.0
    step0 = 5.0

    # run once
    t, thg, thm, thh, e, x = simulate(T=T, dt=dt, zeta=zeta0,
                                      w_bw=2*np.pi*bw0_hz,
                                      k=k0, wg=2*np.pi*wg0_hz,
                                      step_deg=step0)

    #fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    #plt.subplots_adjust(left=0.12, right=0.97, bottom=0.22, top=0.95, hspace=0.15)
    fig = plt.figure(figsize=(12,8))

    ax1 = plt.subplot2grid((2,2),(0,0))
    ax2 = plt.subplot2grid((2,2),(1,0))
    ax_block = plt.subplot2grid((2,2),(0,1))
    ax_mag = plt.subplot2grid((2,2),(1,1))



    # plot 1: phases
    l1, = ax[0].plot(t, np.rad2deg(thg), label="θ_grid (true)", linewidth=2)
    l2, = ax[0].plot(t, np.rad2deg(thm), label="θ_meas = θ_grid + x", linestyle="--")
    l3, = ax[0].plot(t, np.rad2deg(thh), label="θ_hat (PLL)", linewidth=2)
    ax[0].set_ylabel("Phase (deg)")
    ax[0].grid(True, alpha=0.3)
    ax[0].legend(loc="upper right")

    # plot 2: error / coupling
    l4, = ax[1].plot(t, np.rad2deg(e), label="vq ~ phase error (deg)")
    l5, = ax[1].plot(t, np.rad2deg(x), label="x (self-influence)", linestyle="--")
    ax[1].set_ylabel("Deg")
    ax[1].set_xlabel("Time (s)")
    ax[1].grid(True, alpha=0.3)
    ax[1].legend(loc="upper right")

    # sliders
    ax_bw = plt.axes([0.12, 0.14, 0.75, 0.03])
    ax_ze = plt.axes([0.12, 0.10, 0.75, 0.03])
    ax_k  = plt.axes([0.12, 0.06, 0.75, 0.03])
    ax_wg = plt.axes([0.12, 0.02, 0.75, 0.03])

    s_bw = Slider(ax_bw, "PLL BW (Hz)", 2.0, 60.0, valinit=bw0_hz, valstep=1.0)
    s_ze = Slider(ax_ze, "ζ (damping)", 0.2, 1.2, valinit=zeta0, valstep=0.01)
    s_k  = Slider(ax_k,  "Coupling k (↑ when SCR↓)", 0.0, 0.6, valinit=k0, valstep=0.01)
    s_wg = Slider(ax_wg, "Grid speed wg (Hz) (↓ when SCR↓)", 5.0, 200.0, valinit=wg0_hz, valstep=1.0)

    # reset button
    ax_reset = plt.axes([0.89, 0.14, 0.08, 0.08])
    btn = Button(ax_reset, "Reset")

    def update(_):
        bw = s_bw.val
        ze = s_ze.val
        k  = s_k.val
        wg = s_wg.val

        t, thg, thm, thh, e, x = simulate(T=T, dt=dt, zeta=ze,
                                          w_bw=2*np.pi*bw,
                                          k=k, wg=2*np.pi*wg,
                                          step_deg=step0)
        l1.set_ydata(np.rad2deg(thg))
        l2.set_ydata(np.rad2deg(thm))
        l3.set_ydata(np.rad2deg(thh))
        l4.set_ydata(np.rad2deg(e))
        l5.set_ydata(np.rad2deg(x))

        # autoscale y to keep it readable
        for a in ax:
            a.relim()
            a.autoscale_view()

        fig.canvas.draw_idle()

    def reset(_):
        s_bw.reset(); s_ze.reset(); s_k.reset(); s_wg.reset()

    s_bw.on_changed(update)
    s_ze.on_changed(update)
    s_k.on_changed(update)
    s_wg.on_changed(update)
    btn.on_clicked(reset)
    
    draw_block(ax_block)
    bode_plot(ax_mag, ax_phase_dummy, Kp, Ki, V=1.0, k=k, wg=2*np.pi*wg)

    fig.suptitle("Low-SCR → PLL Oscillation (Educational Minimal Model)")
    plt.show()

if __name__ == "__main__":
    main()
