import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

op = pd.read_csv("timing_openloop.csv")
st = pd.read_csv("timing_steps.csv")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

bars = ax[0].bar(op["solver"], op["time_ms"], color="tab:blue")
ax[0].set_yscale("log")
ax[0].set_ylabel("solve time [ms] (log scale)")
ax[0].set_title("Open-loop solve time, N = 100 (best of 3)")
ax[0].grid(True, axis="y", which="both", alpha=0.4)
for b, v in zip(bars, op["time_ms"]):
    ax[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom")

ax[1].plot(st["k"] * 0.05, st["mppi_ms"], label="MPPI (K=2000)")
ax[1].plot(st["k"] * 0.05, st["sqp_rti_ms"], label="SQP-RTI")
ax[1].axhline(50, color="r", ls="--", label="50 ms control period")
ax[1].set_yscale("log")
ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("time per control step [ms]")
ax[1].set_title("Closed-loop time per control step, N = 40")
ax[1].grid(True, which="both", alpha=0.4); ax[1].legend()

plt.tight_layout()
plt.savefig("timing.png", dpi=120)
print("Saved timing.png")
print(op.to_string(index=False))
print("MPPI    avg %.3f ms, max %.3f ms" % (st["mppi_ms"].mean(), st["mppi_ms"].max()))
print("SQP-RTI avg %.3f ms, max %.3f ms" % (st["sqp_rti_ms"].mean(), st["sqp_rti_ms"].max()))
