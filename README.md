# bicycle-mpc-solvers

C++ implementations of seven numerical optimal-control solvers applied to the
kinematic bicycle model used in autonomous-vehicle planning and control.

All solvers share one model (`include/bicycle_model.hpp`) and one cost, so their
results can be compared directly.

## Model

State x = [X, Y, psi, v], input u = [a, delta] (acceleration, steering angle):

    X' = v cos(psi)
    Y' = v sin(psi)
    psi' = (v / L) tan(delta)
    v' = a

L = 2.7 m, dt = 0.05 s, discretised with RK4.

## Problem

    min  1/2 (x_N - x_ref)' Qf (x_N - x_ref)
         + sum_k [ 1/2 (x_k - x_ref)' Q (x_k - x_ref) + 1/2 u_k' R u_k ]
    s.t. x_{k+1} = F(x_k, u_k),  x_0 given
         |a| <= 3 m/s^2,  |delta| <= 0.5 rad,  v >= 0

Q = diag(1, 1, 1, 5), R = diag(1, 50), Qf = diag(100, 100, 50, 100).
Start (0, 0, 0, 2 m/s), goal (10, 2, 0, 2 m/s). Derivatives of F are computed
by finite differences of `step()`.

## Solvers

| Solver | Idea | Source | Folder |
|---|---|---|---|
| DDP | Second-order dynamic programming, full f_xx/f_ux/f_uu terms | from scratch | `src/ddp` |
| MPPI | Sampling-based, importance-weighted average of noisy rollouts | from scratch | `src/mppi` |
| IPOPT | General interior-point NLP solver on states + inputs | IPOPT library | `src/ipopt` |
| PANOC | Projected gradient + L-BFGS on forward-backward envelope | from scratch | `src/panoc` |
| SQP-RTI | One condensed SQP iteration per control step | from scratch | `src/sqp_rti` |
| ALTRO | Augmented-Lagrangian iLQR | from scratch (simplified) | `src/altro` |
| FATROP | Interior-point with Riccati-solved KKT system | from scratch (simplified) | `src/fatrop` |

### DDP
Backward pass with A = df/dx, B = df/du:

    Qx  = lx  + A'Vx                 Qu  = lu + B'Vx
    Qxx = lxx + A'Vxx A + sum_i Vx_i (f_xx)_i
    Quu = luu + B'Vxx B + sum_i Vx_i (f_uu)_i + mu I
    Qux = lux + B'Vxx A + sum_i Vx_i (f_ux)_i
    K = -Quu^-1 Qux,   d = -Quu^-1 Qu

Forward pass: u_new = u + alpha d + K (x_new - x), with line search on alpha and
regularisation mu. Dropping the sum terms gives iLQR. The example uses no input
limits (constrained DDP is future work).

### MPPI
Sample K noisy input sequences, clamp them to the limits, roll out, and update

    w_i = exp(-(S_i - S_min)/lambda) / eta,    u_k <- u_k + sum_i w_i eps_k^i

Closed loop: apply u_0, shift, repeat.

### IPOPT
Variables z = [x_0..x_N, u_0..u_{N-1}], dynamics as equality constraints, limits
as bounds. Bounds become log barriers, and each barrier problem is solved by
Newton's method on the KKT system with a filter line search. We use IPOPT's
L-BFGS Hessian approximation.

### PANOC
Single shooting (inputs only). Gradient by adjoint sweep. Step

    u+ = Proj_U(u - gamma grad J(u)),   r = (u - u+)/gamma

with an L-BFGS direction accepted when the forward-backward envelope
phi(u) = J + grad J'(u+ - u) + |u+ - u|^2/(2 gamma) decreases sufficiently,
otherwise falling back to the gradient step.

### SQP-RTI
At each control step: roll out, linearise, condense to a QP in the input
deviation du (Gauss-Newton Hessian H = G'WG + R), solve the box-constrained QP
with projected Newton, and apply a single full step (no iteration to
convergence). Then apply u_0 and shift the plan.

### ALTRO
Inner solver iLQR on the augmented Lagrangian

    J_AL = J + sum (1/(2 rho)) ( max(0, lambda + rho c)^2 - lambda^2 )

Outer loop: lambda <- max(0, lambda + rho c), rho <- 10 rho, until the maximum
violation is below 1e-4. Omits the infeasible-state start and final projection
of the full ALTRO.

### FATROP
Interior point with multiple shooting. Slacks s and multipliers z for each
inequality; Newton on the KKT conditions with s.z = mu. Eliminating ds and dz
leaves an equality-constrained LQ problem solved by a Riccati recursion
(linear in N). Fraction-to-boundary rule and residual-norm backtracking.
Omits the filter and inertia correction of the real FATROP.

## Results

Open-loop problem, N = 100 (5 s), goal (10, 2):

| Solver | Iterations | Final cost | Final state (X, Y, psi, v) | max abs a | max abs delta |
|---|---|---|---|---|---|
| IPOPT | 61 | 1503.6 | (10.686, 2.080, 0.242, 1.786) | 3.000 | 0.188 |
| PANOC | 174 | 1503.6 | (10.686, 2.080, 0.242, 1.786) | 3.000 | 0.188 |
| FATROP | 9 | 1503.5956 | (10.686, 2.080, 0.242, 1.786) | 3.000 | 0.188 |
| ALTRO | 4 outer | 1503.6 | (10.686, 2.080, 0.242, 1.786) | 3.000 | 0.188 |

Closed-loop MPC problem, horizon N = 40 (2 s), 5 s simulation, goal (10, 2):

| Solver | Behaviour |
|---|---|
| MPPI | Reaches about (10.2, 2.0). Speed peaks near 3.9 m/s, ends near 0.4. Steering is noisy early on (sampling). |
| SQP-RTI | Reaches about (10.2, 2.0). Speed peaks near 4 m/s, ends near 0.5. Smooth steering, acceleration at the 3.0 limit for the first 0.45 s. Final state (10.200, 1.974, 0.241, 0.461). Average 0.20 ms per control step, worst 0.33 ms. |

DDP (unconstrained, goal (8, 2), so its cost is not comparable to the table above): cost 987.075, final state (8.883, 2.080, 0.298, 1.722). See `docs/ddp_traj.png`.

Plots are in `docs/`.

## Notes and limitations

- ALTRO and FATROP are simplified versions of the real libraries.
- SQP-RTI is condensed single shooting, not the multiple-shooting form used by acados.
- PANOC is a from-scratch implementation, not the alpaqa library.
- DDP has no input constraints here.
- The speed drop in the closed-loop runs comes from the short horizon, not a bug.
- Derivatives use finite differences, so speed is not representative of tuned code.

## Build

Requires g++ (C++17), Eigen3 (`sudo apt install libeigen3-dev`). IPOPT also needs
`coinor-libipopt-dev` and `pkg-config`. Run from the repo root:

    g++ -std=c++17 -O2 -I include -I src/ddp -I /usr/include/eigen3 examples/run_ddp.cpp -o run_ddp
    g++ -std=c++17 -O2 -I include -I src/mppi -I /usr/include/eigen3 examples/run_mppi.cpp -o run_mppi
    g++ -std=c++17 -O2 -I include -I src/ipopt -I /usr/include/eigen3 $(pkg-config --cflags ipopt) examples/run_ipopt.cpp -o run_ipopt $(pkg-config --libs ipopt)
    g++ -std=c++17 -O2 -I include -I src/panoc -I /usr/include/eigen3 examples/run_panoc.cpp -o run_panoc
    g++ -std=c++17 -O2 -I include -I src/sqp_rti -I /usr/include/eigen3 examples/run_sqp_rti.cpp -o run_sqp_rti
    g++ -std=c++17 -O2 -I include -I src/altro -I /usr/include/eigen3 examples/run_altro.cpp -o run_altro
    g++ -std=c++17 -O2 -I include -I src/fatrop -I /usr/include/eigen3 examples/run_fatrop.cpp -o run_fatrop

Plot a result (needs Python with pandas and matplotlib):

    python3 scripts/plot_traj.py fatrop_traj.csv 10

## Plots

![IPOPT](docs/ipopt_traj.png)
![PANOC](docs/panoc_traj.png)
![FATROP](docs/fatrop_traj.png)
![ALTRO](docs/altro_traj.png)
![SQP-RTI](docs/sqp_rti_traj.png)
![MPPI](docs/mppi_traj.png)
![DDP](docs/ddp_traj.png)

## License

MIT

## Computation time

`examples/benchmark.cpp` times every solver on the same problem. Open-loop
solvers (DDP, IPOPT, PANOC, ALTRO, FATROP) are timed over the full N = 100 solve
(best of 3). Closed-loop solvers (MPPI, SQP-RTI) are timed per control step with
N = 40, which must stay under the 50 ms control period. All derivatives are finite
differences, and DDP runs unconstrained, so absolute times are pessimistic and
only the relative ordering is meaningful.

![Timing](docs/timing.png)

### Timing results (WSL, one machine, finite-difference derivatives)

Open-loop, N = 100, best of 3:

| Solver | Solve time |
|---|---|
| ALTRO | 3.9 ms |
| DDP (unconstrained) | 9.0 ms |
| FATROP | 21.1 ms |
| PANOC | 32.2 ms |
| IPOPT | 468.6 ms |

Closed-loop, N = 40, time per control step (period 50 ms):

| Solver | Average | Worst |
|---|---|---|
| SQP-RTI | 0.24 ms | 0.49 ms |
| MPPI (K = 2000) | 16.2 ms | 20.5 ms |

These are single-machine timings, so treat them as indicative. DDP runs
without input limits, so its time is not directly comparable to the others.
