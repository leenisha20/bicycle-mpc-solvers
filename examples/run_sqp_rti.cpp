#include <iostream>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <cmath>
#include "sqp_rti.hpp"

using namespace bicycle;

int main() {
    BicycleModel model;
    const int N = 40;        // horizon 2 s
    const int steps = 100;   // closed loop 5 s

    Eigen::Matrix4d Q  = Eigen::Vector4d(1.0, 1.0, 1.0, 5.0).asDiagonal();
    Eigen::Matrix2d R  = Eigen::Vector2d(1.0, 50.0).asDiagonal();
    Eigen::Matrix4d Qf = Eigen::Vector4d(100.0, 100.0, 50.0, 100.0).asDiagonal();

    Vec4 x(0.0, 0.0, 0.0, 2.0);
    Vec4 xref(10.0, 2.0, 0.0, 2.0);

    SQPRTI sqp(model, N, Q, R, Qf, xref);

    double s = sqp.warmup(x, 15);
    std::cout << "Warm-up done, last step norm = " << s << std::endl;

    std::ofstream f("sqp_rti_traj.csv");
    f << "k,X,Y,psi,v,a,delta\n";

    double max_a = 0, max_d = 0, total_ms = 0, worst_ms = 0;
    for (int k = 0; k < steps; ++k) {
        auto t0 = std::chrono::steady_clock::now();
        Vec2 u = sqp.control(x);
        double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
        total_ms += ms; worst_ms = std::max(worst_ms, ms);

        f << k << "," << x(0) << "," << x(1) << "," << x(2) << ","
          << x(3) << "," << u(0) << "," << u(1) << "\n";
        max_a = std::max(max_a, std::abs(u(0)));
        max_d = std::max(max_d, std::abs(u(1)));
        if (k % 10 == 0)
            std::cout << "k=" << k << "  X=" << x(0) << " Y=" << x(1)
                      << " psi=" << x(2) << " v=" << x(3)
                      << "  QP iters=" << sqp.lastQPIters() << std::endl;
        x = model.step(x, u);
    }
    f << steps << "," << x(0) << "," << x(1) << "," << x(2) << ","
      << x(3) << ",0,0\n";

    std::cout << "\nFinal state: X=" << x(0) << " Y=" << x(1)
              << " psi=" << x(2) << " v=" << x(3) << std::endl;
    std::cout << "Max |a| = " << max_a << "  Max |delta| = " << max_d << std::endl;
    std::cout << "Avg time per control step: " << total_ms / steps
              << " ms,  worst: " << worst_ms << " ms" << std::endl;
    std::cout << "Saved sqp_rti_traj.csv" << std::endl;
}
