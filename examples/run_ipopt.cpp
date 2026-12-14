#include <iostream>
#include <fstream>
#include "IpIpoptApplication.hpp"
#include "ipopt_solver.hpp"

using namespace bicycle;

int main() {
    BicycleModel model;
    const int N = 100;  // 5 s horizon

    Eigen::Matrix4d Q  = Eigen::Vector4d(1.0, 1.0, 1.0, 5.0).asDiagonal();
    Eigen::Matrix2d R  = Eigen::Vector2d(1.0, 50.0).asDiagonal();
    Eigen::Matrix4d Qf = Eigen::Vector4d(100.0, 100.0, 50.0, 100.0).asDiagonal();

    Vec4 x0(0.0, 0.0, 0.0, 2.0);
    Vec4 xref(10.0, 2.0, 0.0, 2.0);

    BicycleNLP* raw = new BicycleNLP(model, N, Q, R, Qf, x0, xref);
    Ipopt::SmartPtr<Ipopt::TNLP> nlp = raw;

    Ipopt::SmartPtr<Ipopt::IpoptApplication> app = IpoptApplicationFactory();
    app->Options()->SetStringValue("hessian_approximation", "limited-memory");
    app->Options()->SetIntegerValue("max_iter", 1000);
    app->Options()->SetNumericValue("tol", 1e-6);
    app->Options()->SetIntegerValue("print_level", 5);

    if (app->Initialize() != Ipopt::Solve_Succeeded) {
        std::cerr << "IPOPT initialization failed" << std::endl;
        return 1;
    }
    Ipopt::ApplicationReturnStatus status = app->OptimizeTNLP(nlp);
    std::cout << "\nIPOPT status code: " << status
              << (status == Ipopt::Solve_Succeeded ? " (solved)" : " (check log)")
              << std::endl;

    const std::vector<double>& z = raw->sol;
    if (z.empty()) { std::cerr << "No solution returned" << std::endl; return 1; }

    std::ofstream f("ipopt_traj.csv");
    f << "k,X,Y,psi,v,a,delta\n";
    double max_a = 0, max_d = 0;
    for (int k = 0; k <= N; ++k) {
        const double* xk = &z[4 * k];
        f << k << "," << xk[0] << "," << xk[1] << "," << xk[2] << "," << xk[3];
        if (k < N) {
            const double* uk = &z[4 * (N + 1) + 2 * k];
            f << "," << uk[0] << "," << uk[1];
            max_a = std::max(max_a, std::abs(uk[0]));
            max_d = std::max(max_d, std::abs(uk[1]));
        } else f << ",0,0";
        f << "\n";
    }
    const double* xe = &z[4 * N];
    std::cout << "Final state: X=" << xe[0] << " Y=" << xe[1]
              << " psi=" << xe[2] << " v=" << xe[3] << std::endl;
    std::cout << "Max |a| = " << max_a << "  Max |delta| = " << max_d << std::endl;
    std::cout << "Saved ipopt_traj.csv" << std::endl;
}
