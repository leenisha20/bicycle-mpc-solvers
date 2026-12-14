#include <iostream>
#include <fstream>
#include <vector>
#include "ddp.hpp"

using namespace bicycle;

int main() {
    BicycleModel model;
    const int N = 100;

    Mat4 Q  = Eigen::Vector4d(1.0, 1.0, 1.0, 5.0).asDiagonal();
    Mat2 R  = Eigen::Vector2d(1.0, 50.0).asDiagonal();
    Mat4 Qf = Eigen::Vector4d(100.0, 100.0, 50.0, 100.0).asDiagonal();

    Vec4 x0(0.0, 0.0, 0.0, 2.0);
    Vec4 xref(8.0, 2.0, 0.0, 2.0);

    DDP solver(model, N, Q, R, Qf, xref);

    std::vector<Vec2> U(N, Vec2::Zero());  // initial guess: zero inputs
    std::vector<Vec4> X;

    double J = solver.solve(x0, U, X);

    std::cout << "\nFinal cost: " << J << std::endl;
    std::cout << "Final state: X=" << X[N](0) << " Y=" << X[N](1)
              << " psi=" << X[N](2) << " v=" << X[N](3) << std::endl;

    // Save trajectory for plotting later
    std::ofstream f("ddp_traj.csv");
    f << "k,X,Y,psi,v,a,delta\n";
    for (int k = 0; k <= N; ++k) {
        f << k << "," << X[k](0) << "," << X[k](1) << ","
          << X[k](2) << "," << X[k](3);
        if (k < N) f << "," << U[k](0) << "," << U[k](1);
        else       f << ",0,0";
        f << "\n";
    }
    std::cout << "Saved ddp_traj.csv" << std::endl;
}
