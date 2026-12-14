#pragma once
#include <Eigen/Dense>
#include <cmath>

namespace bicycle {

constexpr int NX = 4;  // state: X, Y, psi, v
constexpr int NU = 2;  // input: a, delta

using Vec4 = Eigen::Matrix<double, NX, 1>;
using Vec2 = Eigen::Matrix<double, NU, 1>;

struct BicycleModel {
    double L  = 2.7;   // wheelbase [m]
    double dt = 0.05;  // timestep [s]

    // Continuous dynamics: xdot = f(x, u)
    Vec4 f(const Vec4& x, const Vec2& u) const {
        Vec4 xdot;
        xdot(0) = x(3) * std::cos(x(2));
        xdot(1) = x(3) * std::sin(x(2));
        xdot(2) = x(3) / L * std::tan(u(1));
        xdot(3) = u(0);
        return xdot;
    }

    // Discrete dynamics via RK4: x_next = F(x, u)
    Vec4 step(const Vec4& x, const Vec2& u) const {
        Vec4 k1 = f(x, u);
        Vec4 k2 = f(x + 0.5 * dt * k1, u);
        Vec4 k3 = f(x + 0.5 * dt * k2, u);
        Vec4 k4 = f(x + dt * k3, u);
        return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
};

}  // namespace bicycle
