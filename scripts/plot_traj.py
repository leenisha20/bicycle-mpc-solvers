import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv = sys.argv[1] if len(sys.argv) > 1 else "ddp_traj.csv"
gx = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
out = csv.replace(".csv", ".png")
df = pd.read_csv(csv)
dt = 0.05
t = df["k"] * dt

fig, ax = plt.subplots(2, 2, figsize=(11, 8))

ax[0, 0].plot(df["X"], df["Y"], "b-o", markersize=2)
ax[0, 0].plot(df["X"].iloc[0], df["Y"].iloc[0], "go", label="start")
ax[0, 0].plot(gx, 2, "r*", markersize=12, label="goal")
ax[0, 0].set_xlabel("X [m]"); ax[0, 0].set_ylabel("Y [m]")
ax[0, 0].set_title("Path"); ax[0, 0].axis("equal")
ax[0, 0].legend(); ax[0, 0].grid(True)

ax[0, 1].plot(t, df["v"]); ax[0, 1].set_title("Speed v [m/s]")
ax[0, 1].set_xlabel("t [s]"); ax[0, 1].grid(True)

ax[1, 0].plot(t, df["a"]); ax[1, 0].set_title("Acceleration a [m/s^2]")
ax[1, 0].set_xlabel("t [s]"); ax[1, 0].grid(True)

ax[1, 1].plot(t, df["delta"]); ax[1, 1].set_title("Steering delta [rad]")
ax[1, 1].set_xlabel("t [s]"); ax[1, 1].grid(True)

plt.tight_layout()
plt.savefig(out, dpi=120)
print("Saved", out)
