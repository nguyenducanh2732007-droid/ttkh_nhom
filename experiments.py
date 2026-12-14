# thực nghiệm số giải hệ phương trình vi phân giá trị ban đầu: con lắc đơn và mô hình dịch tễ sir

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


# cấu hình đồ họa
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.8,
    "figure.titlesize": 11,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLOR_RK4 = "#D55E00"      # đỏ cam
COLOR_VERLET = "#0072B2"   # xanh dương đậm
COLOR_EXACT = "#222222"    # đen than
COLOR_S = "#0072B2"
COLOR_I = "#D55E00"
COLOR_R = "#009E73"


# các bộ giải số
def solve_euler(f, y0, T, k):
    # euler thuận dạng vector: y_{j+1} = y_j + k * f(t_j, y_j)
    M = int(round(T / k))
    y0 = np.asarray(y0, dtype=np.float64)
    t = np.linspace(0.0, M * k, M + 1)
    y = np.empty((M + 1, y0.size), dtype=np.float64)
    y[0] = y0
    n_eval = 0
    for j in range(M):
        y[j + 1] = y[j] + k * f(t[j], y[j])
        n_eval += 1
    return t, y, n_eval


def solve_rk4(f, y0, T, k):
    # thuật toán 1: rk4 cổ điển dạng vector
    M = int(round(T / k))
    y0 = np.asarray(y0, dtype=np.float64)
    t = np.linspace(0.0, M * k, M + 1)
    y = np.empty((M + 1, y0.size), dtype=np.float64)
    y[0] = y0
    half_k = 0.5 * k
    sixth = 1.0 / 6.0
    n_eval = 0
    for j in range(M):
        tj = t[j]
        yj = y[j]
        k1 = k * f(tj, yj)
        k2 = k * f(tj + half_k, yj + 0.5 * k1)
        k3 = k * f(tj + half_k, yj + 0.5 * k2)
        k4 = k * f(tj + k, yj + k3)
        y[j + 1] = yj + sixth * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        n_eval += 4
    return t, y, n_eval


def solve_velocity_verlet(accel, theta0, v0, T, k):
    # thuật toán 2: velocity verlet cho hệ cơ học y'' = a(y)
    M = int(round(T / k))
    t = np.linspace(0.0, M * k, M + 1)
    theta = np.empty(M + 1, dtype=np.float64)
    v = np.empty(M + 1, dtype=np.float64)
    theta[0] = theta0
    v[0] = v0
    a_curr = accel(theta0)
    n_eval = 1
    half_k2 = 0.5 * k * k
    half_k = 0.5 * k
    for j in range(M):
        theta_next = theta[j] + k * v[j] + half_k2 * a_curr
        a_next = accel(theta_next)
        v_next = v[j] + half_k * (a_curr + a_next)
        theta[j + 1] = theta_next
        v[j + 1] = v_next
        a_curr = a_next
        n_eval += 1
    return t, theta, v, n_eval


def benchmark_median(fn, repeats=5):
    # đo thời gian thực thi trung vị (ms) sau 1 lần chạy làm nóng
    fn()  # chạy làm nóng
    times_ms = []
    res = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    return float(np.median(times_ms)), res


# các hàm đo lường cho bài toán con lắc đơn
def exact_pendulum_period(l, g, theta0):
    # tính chu kỳ phi tuyến chính xác bằng trung bình cộng nhân
    a = 1.0
    b = np.cos(0.5 * theta0)
    for _ in range(30):
        a_new = 0.5 * (a + b)
        b_new = np.sqrt(a * b)
        a, b = a_new, b_new
        if abs(a - b) < 1e-15:
            break
    return 2.0 * np.pi * np.sqrt(l / g) / a


def hamiltonian(theta, v, l=1.0, g=1.0):
    # hàm năng lượng hamiltonian của con lắc đơn
    return 0.5 * l * v * v + g * (1.0 - np.cos(theta))


def measure_periods(t, theta, k):
    # đo các chu kỳ từ các điểm đổi dấu tăng có nội suy tuyến tính
    idx = np.where((theta[:-1] <= 0.0) & (theta[1:] > 0.0))[0]
    if len(idx) < 2:
        return np.nan, np.nan, np.nan, np.array([])
    denom = theta[idx + 1] - theta[idx]
    t_cross = t[idx] - theta[idx] * (k / denom)
    periods = np.diff(t_cross)
    t_mid = 0.5 * (t_cross[:-1] + t_cross[1:])
    t_all = float(np.mean(periods))
    init_mask = t_mid <= 100.0
    late_mask = t_mid >= 9060.0
    t_init = float(np.mean(periods[init_mask])) if np.any(init_mask) else np.nan
    t_late = float(np.mean(periods[late_mask])) if np.any(late_mask) else np.nan
    return t_all, t_init, t_late, t_cross


def compute_pendulum_metrics(t, theta, v, k, H0, n_eval, time_ms, l=1.0, g=1.0):
    # tính đầy đủ bộ chỉ số định lượng cho con lắc đơn
    H = hamiltonian(theta, v, l=l, g=g)
    late_mask = t >= 9060.0
    amp_late = float(np.max(np.abs(theta[late_mask])))
    max_H_err = float(np.max(np.abs(H - H0)))
    H_end = float(H[-1])
    T_all, T_init, T_late, t_cross = measure_periods(t, theta, k)
    return {
        "k": k,
        "M": len(t) - 1,
        "H": H,
        "amp_late": amp_late,
        "max_H_err": max_H_err,
        "H_end": H_end,
        "T_all": T_all,
        "T_init": T_init,
        "T_late": T_late,
        "n_cross": len(t_cross),
        "n_eval": n_eval,
        "time_ms": time_ms,
    }


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # bài toán 1: con lắc đơn
    l = 1.0
    g = 1.0
    theta0 = np.pi / 4.0
    v0 = 0.0
    T_end = 10000.0

    H0 = g * (1.0 - np.cos(theta0))  # năng lượng chính xác 1 - sqrt(2)/2
    T_exact = exact_pendulum_period(l, g, theta0)

    def f_pendulum(t_val, y_vec):
        return np.array([y_vec[1], -(g / l) * np.sin(y_vec[0])], dtype=np.float64)

    def accel_pendulum(theta_val):
        return -(g / l) * np.sin(theta_val)

    print("=" * 84)
    print("BÀI TOÁN 1: CON LẮC ĐƠN (l=1, g=1, theta0=pi/4, v0=0, T=10000)")
    print(f"Năng lượng chính xác H0      = {H0:.10f} (1 - sqrt(2)/2)")
    print(f"Chu kỳ phi tuyến chính xác   = {T_exact:.10f}")
    print("=" * 84)

    # kiểm tra euler thuận ở k = 0.5 trên miền ngắn hạn và dài hạn
    t_eul_short, y_eul_short, n_eul_short = solve_euler(f_pendulum, [theta0, v0], 40.0, 0.5)
    H_eul_short = hamiltonian(y_eul_short[:, 0], y_eul_short[:, 1], l, g)
    overturn_idx = np.where(np.abs(y_eul_short[:, 0]) > np.pi)[0]
    t_overturn = t_eul_short[overturn_idx[0]] if len(overturn_idx) > 0 else np.nan

    t_eul_ms, (t_eul, y_eul, n_eul) = benchmark_median(
        lambda: solve_euler(f_pendulum, [theta0, v0], T_end, 0.5), repeats=3
    )
    m_eul = compute_pendulum_metrics(
        t_eul, y_eul[:, 0], y_eul[:, 1], 0.5, H0, n_eul, t_eul_ms, l, g
    )
    print("\n[Euler thuận, k = 0.5]")
    print(f"  Tại T=40: max|theta| = {np.max(np.abs(y_eul_short[:,0])):.4f} rad, "
          f"H(40) = {H_eul_short[-1]:.4f}, thời điểm |theta|>pi đầu tiên: t = {t_overturn:.2f}")
    print(f"  Tại T=10000: max|theta|_[9060,10000] = {m_eul['amp_late']:.4f} rad (quay tròn/phát tán), "
          f"max|H-H0| = {m_eul['max_H_err']:.4f}, H(10000) = {m_eul['H_end']:.4f}, "
          f"evals = {m_eul['n_eval']}, time = {m_eul['time_ms']:.2f} ms")

    # chạy rk4 và velocity verlet với các bước tính 0.5, 0.1 và 0.05
    step_sizes = [0.5, 0.1, 0.05]
    rk4_results = {}
    verlet_results = {}

    for k in step_sizes:
        repeats = 5 if k >= 0.1 else 3
        rk4_ms, (t_r, y_r, n_r) = benchmark_median(
            lambda k_=k: solve_rk4(f_pendulum, [theta0, v0], T_end, k_), repeats=repeats
        )
        m_r = compute_pendulum_metrics(
            t_r, y_r[:, 0], y_r[:, 1], k, H0, n_r, rk4_ms, l, g
        )
        rk4_results[k] = {"t": t_r, "theta": y_r[:, 0], "v": y_r[:, 1], "metrics": m_r}

        vv_ms, (t_v, th_v, vv_v, n_v) = benchmark_median(
            lambda k_=k: solve_velocity_verlet(accel_pendulum, theta0, v0, T_end, k_), repeats=repeats
        )
        m_v = compute_pendulum_metrics(
            t_v, th_v, vv_v, k, H0, n_v, vv_ms, l, g
        )
        verlet_results[k] = {"t": t_v, "theta": th_v, "v": vv_v, "metrics": m_v}

    print("\nBẢNG TỔNG HỢP KẾT QUẢ CON LẮC ĐƠN (T = 10000):")
    header = (
        f"{'Phương pháp':<16} {'k':>5} {'Biên độ cuối':>13} {'max|H-H0|':>13} "
        f"{'H(10000)':>12} {'T_tb (đầu->cuối)':>24} {'Evals':>9} {'Time(ms)':>10}"
    )
    print(header)
    print("-" * len(header))
    for k in step_sizes:
        mr = rk4_results[k]["metrics"]
        print(
            f"{'RK4 vector':<16} {k:>5.2f} {mr['amp_late']:>13.6f} {mr['max_H_err']:>13.6e} "
            f"{mr['H_end']:>12.6f} {mr['T_all']:>7.4f} ({mr['T_init']:.4f}->{mr['T_late']:.4f}) "
            f"{mr['n_eval']:>9d} {mr['time_ms']:>10.2f}"
        )
        mv = verlet_results[k]["metrics"]
        print(
            f"{'Velocity Verlet':<16} {k:>5.2f} {mv['amp_late']:>13.6f} {mv['max_H_err']:>13.6e} "
            f"{mv['H_end']:>12.6f} {mv['T_all']:>7.4f} ({mv['T_init']:.4f}->{mv['T_late']:.4f}) "
            f"{mv['n_eval']:>9d} {mv['time_ms']:>10.2f}"
        )

    # in độ lệch chu kỳ và tỷ số tốc độ tại từng bước tính
    for k in step_sizes:
        mr = rk4_results[k]["metrics"]
        mv = verlet_results[k]["metrics"]
        print(
            f"  [k={k:.2f}] |T_RK4 - T_exact| = {abs(mr['T_all'] - T_exact):.6e}, "
            f"|T_Verlet - T_exact| = {abs(mv['T_all'] - T_exact):.6e}, "
            f"Tỷ số tốc độ RK4/Verlet = {mr['time_ms'] / mv['time_ms']:.2f}x"
        )

    # bài toán 2: mô hình dịch tễ sir
    a_sir = 0.0005
    b_sir = 0.2
    S0, I0, R0 = 990.0, 10.0, 0.0
    N_pop = S0 + I0 + R0
    T_sir = 60.0
    k_sir = 0.1

    def f_sir(t_val, y_vec):
        S, I, _ = y_vec
        dS = -a_sir * S * I
        dI = a_sir * S * I - b_sir * I
        dR = b_sir * I
        return np.array([dS, dI, dR], dtype=np.float64)

    sir_ms, (t_sir, y_sir, n_sir) = benchmark_median(
        lambda: solve_rk4(f_sir, [S0, I0, R0], T_sir, k_sir), repeats=10
    )
    S_arr, I_arr, R_arr = y_sir[:, 0], y_sir[:, 1], y_sir[:, 2]
    pop_sum = S_arr + I_arr + R_arr
    pop_err = np.abs(pop_sum - N_pop)
    max_pop_err = float(np.max(pop_err))
    idx_peak = int(np.argmax(I_arr))
    t_peak = float(t_sir[idx_peak])
    I_peak = float(I_arr[idx_peak])

    print("\n" + "=" * 84)
    print("BÀI TOÁN 2: MÔ HÌNH DỊCH TỄ SIR (a=0.0005, b=0.2, N=1000, T=60, k=0.1)")
    print(f"  Số bước M = {len(t_sir)-1}, số lần gọi f = {n_sir}, thời gian = {sir_ms:.4f} ms")
    print(f"  Độ lệch bảo toàn tổng dân số max|(S+I+R) - 1000| = {max_pop_err:.6e}")
    print(f"  Đỉnh dịch I_max = {I_peak:.4f} người tại t = {t_peak:.1f} ngày")
    print(f"  Trạng thái cuối (t=60): S={S_arr[-1]:.4f}, I={I_arr[-1]:.4f}, R={R_arr[-1]:.4f}")
    print("=" * 84)

    # xuất 4 đồ thị pdf vào thư mục figures
    r05 = rk4_results[0.5]
    v05 = verlet_results[0.5]
    t05 = r05["t"]

    # hình 1: so sánh góc lệch theo thời gian
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 4.35), sharey=True, constrained_layout=True)

    mask_early = t05 <= 40.0
    axes[0].plot(t05[mask_early], v05["theta"][mask_early], color=COLOR_VERLET,
                 lw=1.45, label="Velocity Verlet")
    axes[0].plot(t05[mask_early], r05["theta"][mask_early], color=COLOR_RK4,
                 lw=1.35, ls="--", label="RK4 cổ điển")
    axes[0].axhline(theta0, color=COLOR_EXACT, lw=0.8, ls=":", alpha=0.7, label=r"Biên độ ban đầu $\pm\pi/4$")
    axes[0].axhline(-theta0, color=COLOR_EXACT, lw=0.8, ls=":", alpha=0.7)
    axes[0].set_xlim(0, 40)
    axes[0].set_ylim(-0.92, 1.18)
    axes[0].set_title(r"(a) Giai đoạn đầu $t \in [0, 40]$ với $k = 0{,}5$")
    axes[0].set_xlabel(r"Thời gian $t$")
    axes[0].set_ylabel(r"Góc lệch $\theta(t)$ (rad)")
    axes[0].legend(loc="upper right", ncol=3, frameon=True, framealpha=0.95)

    mask_late = t05 >= 9060.0
    axes[1].plot(t05[mask_late], v05["theta"][mask_late], color=COLOR_VERLET,
                 lw=0.62, alpha=0.9, label="Velocity Verlet (giữ nguyên biên độ)")
    axes[1].plot(t05[mask_late], r05["theta"][mask_late], color=COLOR_RK4,
                 lw=0.85, zorder=5, label="RK4 cổ điển (tắt dần giả tạo)")
    axes[1].axhline(theta0, color=COLOR_EXACT, lw=0.8, ls=":", alpha=0.7)
    axes[1].axhline(-theta0, color=COLOR_EXACT, lw=0.8, ls=":", alpha=0.7)
    axes[1].set_xlim(9060, 10000)
    axes[1].set_title(r"(b) Giai đoạn dài hạn $t \in [9060, 10000]$ với $k = 0{,}5$")
    axes[1].set_xlabel(r"Thời gian $t$")
    axes[1].set_ylabel(r"Góc lệch $\theta(t)$ (rad)")
    axes[1].legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95)

    fig.savefig(os.path.join(fig_dir, "fig_pendulum_theta.pdf"), bbox_inches="tight")
    plt.close(fig)

    # hình 2: so sánh năng lượng hamiltonian
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), constrained_layout=True)

    H_r05 = r05["metrics"]["H"]
    H_v05 = v05["metrics"]["H"]

    # đồ thị trái: toàn miền thời gian
    axes[0].plot(t05, H_v05, color=COLOR_VERLET, lw=0.55, alpha=0.85, label="Velocity Verlet")
    axes[0].plot(t05, H_r05, color=COLOR_RK4, lw=1.5, zorder=5, label="RK4 cổ điển")
    axes[0].axhline(H0, color=COLOR_EXACT, lw=1.1, ls="--", zorder=6, label=r"Chính xác $H_0 \approx 0{,}2929$")
    axes[0].set_xlim(0, 10000)
    axes[0].set_ylim(-0.01, 0.34)
    axes[0].set_title(r"(a) Toàn miền $t \in [0, 10000]$ ($k = 0{,}5$)")
    axes[0].set_xlabel(r"Thời gian $t$")
    axes[0].set_ylabel(r"Hàm Hamiltonian $H(t)$")
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.92)

    # đồ thị phải: cận cảnh đoạn cuối
    axes[1].plot(t05[mask_late], H_v05[mask_late], color=COLOR_VERLET, lw=0.75, label="Velocity Verlet")
    axes[1].plot(t05[mask_late], H_r05[mask_late], color=COLOR_RK4, lw=1.4, label="RK4 cổ điển")
    axes[1].axhline(H0, color=COLOR_EXACT, lw=1.1, ls="--", label=r"Chính xác $H_0$")
    axes[1].set_xlim(9060, 10000)
    axes[1].set_ylim(-0.01, 0.34)
    axes[1].set_title(r"(b) Cận cảnh $t \in [9060, 10000]$ ($k = 0{,}5$)")
    axes[1].set_xlabel(r"Thời gian $t$")
    axes[1].set_ylabel(r"Hàm Hamiltonian $H(t)$")

    # khung phóng đại quanh mức năng lượng chính xác
    ax_ins = inset_axes(axes[1], width="52%", height="38%", loc="center right",
                        bbox_to_anchor=(0, 0.02, 0.98, 0.95), bbox_transform=axes[1].transAxes)
    mask_zoom = (t05 >= 9060.0) & (t05 <= 9100.0)
    ax_ins.plot(t05[mask_zoom], H_v05[mask_zoom], color=COLOR_VERLET, lw=0.95)
    ax_ins.axhline(H0, color=COLOR_EXACT, lw=0.9, ls="--")
    ax_ins.set_xlim(9060, 9100)
    ax_ins.set_ylim(H0 - 0.015, H0 + 0.015)
    ax_ins.tick_params(labelsize=7.5)
    ax_ins.set_title(r"Phóng đại quanh $H_0$", fontsize=8)

    fig.savefig(os.path.join(fig_dir, "fig_pendulum_energy.pdf"), bbox_inches="tight")
    plt.close(fig)

    # hình 3: không gian pha và tốc độ hội tụ theo bước tính
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.65), constrained_layout=True)

    # đồ thị trái: quỹ đạo không gian pha
    th_grid = np.linspace(-theta0, theta0, 400)
    v_pos = np.sqrt(np.maximum(0.0, 2.0 * (H0 - g * (1.0 - np.cos(th_grid))) / l))
    axes[0].plot(th_grid, v_pos, color=COLOR_EXACT, lw=1.2, ls="--", zorder=6,
                 label=r"Quỹ đạo chính xác ($H=H_0$)")
    axes[0].plot(th_grid, -v_pos, color=COLOR_EXACT, lw=1.2, ls="--", zorder=6)

    # quỹ đạo khép kín của velocity verlet
    axes[0].scatter(v05["theta"][::8], v05["v"][::8], s=2.2, color=COLOR_VERLET,
                    alpha=0.55, rasterized=True, zorder=5, label="Velocity Verlet (khép kín)")
    # đường xoắn ốc co vào tâm của rk4
    axes[0].plot(r05["theta"], r05["v"], color=COLOR_RK4, lw=0.35, alpha=0.6,
                 zorder=3, label="RK4 cổ điển (xoắn co vào gốc)")
    axes[0].plot([theta0], [v0], "o", color="black", ms=5.0, zorder=7, label=r"Điểm đầu $(\pi/4, 0)$")
    axes[0].set_xlim(-0.88, 0.88)
    axes[0].set_ylim(-1.18, 0.90)
    axes[0].set_title(r"(a) Không gian pha $(\theta, v)$ với $k = 0{,}5$")
    axes[0].set_xlabel(r"Góc lệch $\theta$ (rad)")
    axes[0].set_ylabel(r"Vận tốc góc $v$ (rad/s)")
    axes[0].legend(loc="lower center", ncol=2, fontsize=7.5, frameon=True, framealpha=0.95)

    # đồ thị phải: giảm sai số năng lượng theo bước tính trên thang log
    ks = np.array(step_sizes, dtype=np.float64)
    err_rk4 = np.array([rk4_results[k]["metrics"]["max_H_err"] for k in step_sizes])
    err_vv = np.array([verlet_results[k]["metrics"]["max_H_err"] for k in step_sizes])

    axes[1].loglog(ks, err_rk4, "o-", color=COLOR_RK4, lw=1.6, ms=6, label="RK4 cổ điển")
    axes[1].loglog(ks, err_vv, "s-", color=COLOR_VERLET, lw=1.6, ms=6, label="Velocity Verlet")

    # hai đường tham chiếu bậc 2 và bậc 4
    k_ref = np.array([0.045, 0.55])
    axes[1].loglog(k_ref, err_vv[0] * (k_ref / 0.5) ** 2 * 1.4, ":", color=COLOR_VERLET,
                   lw=1.0, alpha=0.75, label=r"Tham chiếu bậc $O(k^2)$")
    axes[1].loglog(k_ref, err_rk4[1] * (k_ref / 0.1) ** 4 * 0.6, ":", color=COLOR_RK4,
                   lw=1.0, alpha=0.75, label=r"Tham chiếu bậc $O(k^4)$")

    axes[1].invert_xaxis()
    axes[1].set_xticks(step_sizes)
    axes[1].set_xticklabels([r"$0{,}5$", r"$0{,}1$", r"$0{,}05$"])
    axes[1].minorticks_off()
    axes[1].set_title(r"(b) Giảm sai số năng lượng khi thu nhỏ $k$")
    axes[1].set_xlabel(r"Bước thời gian $k$ (thang log)")
    axes[1].set_ylabel(r"Sai số cực đại $\max_j |H(t_j) - H_0|$")
    axes[1].legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.95)

    fig.savefig(os.path.join(fig_dir, "fig_pendulum_phase.pdf"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # hình 4: diễn biến dịch tễ sir và độ lệch tổng dân số
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.15), constrained_layout=True)

    axes[0].plot(t_sir, S_arr, color=COLOR_S, lw=1.8, label=r"Dễ nhiễm $S(t)$")
    axes[0].plot(t_sir, I_arr, color=COLOR_I, lw=1.8, label=r"Đang nhiễm $I(t)$")
    axes[0].plot(t_sir, R_arr, color=COLOR_R, lw=1.8, label=r"Hồi phục $R(t)$")
    axes[0].plot(t_sir, pop_sum, color=COLOR_EXACT, lw=1.1, ls="--", label=r"Tổng $S+I+R$")
    axes[0].plot([t_peak], [I_peak], "o", color=COLOR_I, ms=5)
    I_peak_str = f"{I_peak:.1f}".replace(".", ",")
    t_peak_str = f"{t_peak:.1f}".replace(".", ",")
    axes[0].annotate(
        rf"Đỉnh dịch: $I_{{\max}}={I_peak_str}$" + "\n" + rf"($t={t_peak_str}$ ngày)",
        xy=(t_peak, I_peak), xytext=(t_peak + 3.5, 45.0),
        arrowprops=dict(arrowstyle="->", lw=0.9, color="#333333"),
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9),
    )
    axes[0].set_xlim(0, 60)
    axes[0].set_ylim(-20, 1070)
    axes[0].set_title(r"(a) Diễn biến dịch bệnh mô hình SIR ($k = 0{,}1$)")
    axes[0].set_xlabel(r"Thời gian $t$ (ngày)")
    axes[0].set_ylabel(r"Số lượng cá thể")
    axes[0].legend(loc="center right", bbox_to_anchor=(0.99, 0.58), fontsize=8.1, frameon=True, framealpha=0.95)

    axes[1].plot(t_sir, pop_err, color="#444444", lw=1.2)
    axes[1].set_xlim(0, 60)
    axes[1].set_title(r"(b) Độ lệch bảo toàn tổng dân số $|(S+I+R) - 1000|$")
    axes[1].set_xlabel(r"Thời gian $t$ (ngày)")
    axes[1].set_ylabel(r"Sai số tuyệt đối")
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))

    fig.savefig(os.path.join(fig_dir, "fig_sir.pdf"), bbox_inches="tight")
    plt.close(fig)

    print("\nĐã xuất 4 đồ thị thành công vào:", fig_dir)


if __name__ == "__main__":
    main()
