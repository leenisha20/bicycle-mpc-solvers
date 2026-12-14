#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <streambuf>
#include "IpIpoptApplication.hpp"
#include "ddp.hpp"
#include "mppi.hpp"
#include "ipopt_solver.hpp"
#include "panoc.hpp"
#include "sqp_rti.hpp"
#include "altro.hpp"
#include "fatrop.hpp"

using namespace bicycle;
using Clock = std::chrono::steady_clock;

struct NullBuf : std::streambuf { int overflow(int c) override { return c; } };

template <class F>
double timeMs(F&& f) {
    auto t0 = Clock::now();
    f();
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int main() {
    NullBuf nb;
    std::streambuf* coutBuf = std::cout.rdbuf();
    std::ofstream real("/dev/stdout");  // for our own messages
    auto say = [&](const std::string& s) { std::cerr << s << std::endl; };

    BicycleModel model;
    Eigen::Matrix4d Q  = Eigen::Vector4d(1.0, 1.0, 1.0, 5.0).asDiagonal();
    Eigen::Matrix2d R  = Eigen::Vector2d(1.0, 50.0).asDiagonal();
    Eigen::Matrix4d Qf = Eigen::Vector4d(100.0, 100.0, 50.0, 100.0).asDiagonal();
    Vec4 x0(0.0, 0.0, 0.0, 2.0);
    Vec4 xref(10.0, 2.0, 0.0, 2.0);

    const int N = 100, REPS = 3;
    std::ofstream open("timing_openloop.csv");
    open << "solver,time_ms\n";

    std::cout.rdbuf(&nb);  // mute solver printouts

    // ---- DDP ----
    {
        double best = 1e18;
        for (int r = 0; r < REPS; ++r) {
            DDP s(model, N, Q, R, Qf, xref);
            std::vector<Vec2> U(N, Vec2::Zero()); std::vector<Vec4> X;
            best = std::min(best, timeMs([&] { s.solve(x0, U, X); }));
        }
        open << "DDP," << best << "\n"; say("DDP done");
    }
    // ---- IPOPT ----
    {
        double best = 1e18;
        for (int r = 0; r < REPS; ++r) {
            BicycleNLP* raw = new BicycleNLP(model, N, Q, R, Qf, x0, xref);
            Ipopt::SmartPtr<Ipopt::TNLP> nlp = raw;
            Ipopt::SmartPtr<Ipopt::IpoptApplication> app = IpoptApplicationFactory();
            app->Options()->SetStringValue("hessian_approximation", "limited-memory");
            app->Options()->SetIntegerValue("max_iter", 1000);
            app->Options()->SetNumericValue("tol", 1e-6);
            app->Options()->SetIntegerValue("print_level", 0);
            app->Initialize();
            best = std::min(best, timeMs([&] { app->OptimizeTNLP(nlp); }));
        }
        open << "IPOPT," << best << "\n"; say("IPOPT done");
    }
    // ---- PANOC ----
    {
        double best = 1e18;
        for (int r = 0; r < REPS; ++r) {
            PANOC s(model, N, Q, R, Qf, xref);
            Eigen::VectorXd u = Eigen::VectorXd::Zero(2 * N); std::vector<Vec4> X;
            best = std::min(best, timeMs([&] { s.solve(x0, u, X); }));
        }
        open << "PANOC," << best << "\n"; say("PANOC done");
    }
    // ---- ALTRO ----
    {
        double best = 1e18;
        for (int r = 0; r < REPS; ++r) {
            ALTROOptions o; o.verbose = false;
            ALTRO s(model, N, Q, R, Qf, xref, o);
            std::vector<Vec2> U(N, Vec2::Zero()); std::vector<Vec4> X;
            best = std::min(best, timeMs([&] { s.solve(x0, U, X); }));
        }
        open << "ALTRO," << best << "\n"; say("ALTRO done");
    }
    // ---- FATROP ----
    {
        double best = 1e18;
        for (int r = 0; r < REPS; ++r) {
            FATROPOptions o; o.verbose = false;
            FATROP s(model, N, Q, R, Qf, xref, o);
            std::vector<Vec2> U(N, Vec2::Zero()); std::vector<Vec4> X;
            best = std::min(best, timeMs([&] { s.solve(x0, U, X); }));
        }
        open << "FATROP," << best << "\n"; say("FATROP done");
    }

    // ---- closed loop: per-step time ----
    const int Nc = 40, steps = 100;
    std::vector<double> tm(steps), ts(steps);
    {
        MPPI s(model, Nc, Q, R, Qf, xref);
        Vec4 x = x0;
        for (int k = 0; k < steps; ++k) {
            Vec2 u;
            tm[k] = timeMs([&] { u = s.control(x); });
            x = model.step(x, u);
        }
        say("MPPI done");
    }
    {
        SQPRTI s(model, Nc, Q, R, Qf, xref);
        Vec4 x = x0;
        s.warmup(x, 15);
        for (int k = 0; k < steps; ++k) {
            Vec2 u;
            ts[k] = timeMs([&] { u = s.control(x); });
            x = model.step(x, u);
        }
        say("SQP-RTI done");
    }
    std::ofstream cl("timing_steps.csv");
    cl << "k,mppi_ms,sqp_rti_ms\n";
    for (int k = 0; k < steps; ++k) cl << k << "," << tm[k] << "," << ts[k] << "\n";

    std::cout.rdbuf(coutBuf);
    std::cout << "Saved timing_openloop.csv and timing_steps.csv" << std::endl;
}
