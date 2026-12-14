#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cmath>
#include "mppi.hpp"

using namespace bicycle;

int main() {
    BicycleModel model;
    const int N = 40;        // planning horizon: 40 * 0.05 = 2 s
    const int steps = 100;   // closed-loop simulation: 5 s

    Eigen::Matrix4d Q  = Eigen::Vector4d(1.0, 1.0, 1.0, 5.0).asDiagonal();
    Eigen::Matrix2d R  = Eigen::Vector2d(1.0, 50.0).asDiagonal();
    Eigen::Matrix4d Qf = Eigen::Vector4d(100.0, 100.0, 50.0, 100.0).asDiagonal();

    Vec4 x(0.0, 0.0, 0.0, 2.0);
    Vec4 xref(10.0, 2.0, 0.0, 2.0);

    MPPIOptions opt;
    MPPI mppi(model, N, Q, R, Qf, xref, opt);

    std::ofstream f("mppi_traj.csv");
    f << "k,X,Y,psi,v,a,delta\n";

    double max_a = 0.0, max_d = 0.0;
    for (int k = 0; k < steps; ++k) {
        Vec2 u = mppi.control(x);
        f << k << "," << x(0) << "," << x(1) << "," << x(2) << ","
          << x(3) << "," << u(0) << "," << u(1) << "\n";
        max_a = std::max(max_a, std::abs(u(0)));
        max_d = std::max(max_d, std::abs(u(1)));
        if (k % 10 == 0)
            std::cout << "k=" << k << "  X=" << x(0) << " Y=" << x(1)
                      << " psi=" << x(2) << " v=" << x(3) << std::endl;
        x = model.step(x, u);
    }
    f << steps << "," << x(0) << "," << x(1) << "," << x(2) << ","
      << x(3) << ",0,0\n";

    std::cout << "\nFinal state: X=" << x(0) << " Y=" << x(1)
              << " psi=" << x(2) << " v=" << x(3) << std::endl;
    std::cout << "Max |a| = " << max_a << "  Max |delta| = " << max_d << std::endl;
    std::cout << "Saved mppi_traj.csv" << std::endl;
}
