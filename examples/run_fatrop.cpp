#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cmath>
#include "fatrop.hpp"

using namespace bicycle;

int main() {
    BicycleModel model;
    const int N = 100;

    Eigen::Matrix4d Q  = Eigen::Vector4d(1.0, 1.0, 1.0, 5.0).asDiagonal();
    Eigen::Matrix2d R  = Eigen::Vector2d(1.0, 50.0).asDiagonal();
    Eigen::Matrix4d Qf = Eigen::Vector4d(100.0, 100.0, 50.0, 100.0).asDiagonal();

    Vec4 x0(0.0, 0.0, 0.0, 2.0);
    Vec4 xref(10.0, 2.0, 0.0, 2.0);

    FATROP solver(model, N, Q, R, Qf, xref);

    std::vector<Vec2> U(N, Vec2::Zero());
    std::vector<Vec4> X;
    double J = solver.solve(x0, U, X);

    double max_a = 0, max_d = 0;
    std::ofstream f("fatrop_traj.csv");
    f << "k,X,Y,psi,v,a,delta\n";
    for (int k = 0; k <= N; ++k) {
        f << k << "," << X[k](0) << "," << X[k](1) << ","
          << X[k](2) << "," << X[k](3);
        if (k < N) {
            f << "," << U[k](0) << "," << U[k](1);
            max_a = std::max(max_a, std::abs(U[k](0)));
            max_d = std::max(max_d, std::abs(U[k](1)));
        } else f << ",0,0";
        f << "\n";
    }
    std::cout << "\nFinal cost: " << J << std::endl;
    std::cout << "Final state: X=" << X[N](0) << " Y=" << X[N](1)
              << " psi=" << X[N](2) << " v=" << X[N](3) << std::endl;
    std::cout << "Max |a| = " << max_a << "  Max |delta| = " << max_d << std::endl;
    std::cout << "Saved fatrop_traj.csv" << std::endl;
}
