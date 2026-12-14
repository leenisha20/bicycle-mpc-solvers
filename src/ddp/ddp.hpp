#pragma once
#include <vector>
#include <array>
#include <iostream>
#include <algorithm>
#include <Eigen/Dense>
#include "bicycle_model.hpp"

namespace bicycle {

constexpr int NZ = NX + NU;  // stacked z = [x; u]
using Mat4   = Eigen::Matrix<double, NX, NX>;
using Mat2   = Eigen::Matrix<double, NU, NU>;
using Mat42  = Eigen::Matrix<double, NX, NU>;
using Mat24  = Eigen::Matrix<double, NU, NX>;
using Mat46  = Eigen::Matrix<double, NX, NZ>;
using Mat6   = Eigen::Matrix<double, NZ, NZ>;

struct DDPOptions {
    int    max_iter = 100;
    double tol      = 1e-6;    // stop when cost decrease < tol
    double mu_min   = 1e-6;
    double mu_max   = 1e10;
    double mu_factor = 4.0;
};

class DDP {
public:
    DDP(const BicycleModel& model, int N,
        const Mat4& Q, const Mat2& R, const Mat4& Qf, const Vec4& xref)
        : m_(model), N_(N), Q_(Q), R_(R), Qf_(Qf), xref_(xref) {}

    // U: initial guess of N inputs (overwritten with solution)
    // X: resulting N+1 states
    double solve(const Vec4& x0, std::vector<Vec2>& U, std::vector<Vec4>& X,
                 const DDPOptions& opt = DDPOptions()) {
        X.assign(N_ + 1, Vec4::Zero());
        rollout(x0, U, X);
        double J = cost(X, U);
        double mu = 1.0;

        std::vector<Mat24> K(N_);
        std::vector<Vec2>  d(N_);
        const double alphas[] = {1.0, 0.5, 0.25, 0.125, 0.0625,
                                 0.03125, 0.015625, 0.0078125, 0.00390625};

        for (int it = 0; it < opt.max_iter; ++it) {
            if (!backward(X, U, mu, K, d)) {
                mu *= opt.mu_factor;
                if (mu > opt.mu_max) break;
                continue;
            }

            bool accepted = false;
            std::vector<Vec4> Xn(N_ + 1);
            std::vector<Vec2> Un(N_);
            double Jn = J;
            for (double a : alphas) {
                forward(x0, X, U, K, d, a, Xn, Un);
                Jn = cost(Xn, Un);
                if (Jn < J) { accepted = true; break; }
            }

            if (accepted) {
                double dJ = J - Jn;
                X = Xn; U = Un; J = Jn;
                mu = std::max(mu / opt.mu_factor, opt.mu_min);
                std::cout << "iter " << it << "  cost " << J
                          << "  mu " << mu << std::endl;
                if (dJ < opt.tol) break;
            } else {
                mu *= opt.mu_factor;
                if (mu > opt.mu_max) break;
            }
        }
        return J;
    }

private:
    BicycleModel m_;
    int N_;
    Mat4 Q_; Mat2 R_; Mat4 Qf_; Vec4 xref_;

    void rollout(const Vec4& x0, const std::vector<Vec2>& U,
                 std::vector<Vec4>& X) const {
        X[0] = x0;
        for (int k = 0; k < N_; ++k) X[k + 1] = m_.step(X[k], U[k]);
    }

    double cost(const std::vector<Vec4>& X, const std::vector<Vec2>& U) const {
        double J = 0.0;
        for (int k = 0; k < N_; ++k) {
            Vec4 e = X[k] - xref_;
            J += 0.5 * e.dot(Q_ * e) + 0.5 * U[k].dot(R_ * U[k]);
        }
        Vec4 e = X[N_] - xref_;
        J += 0.5 * e.dot(Qf_ * e);
        return J;
    }

    // Jacobian [A B] of the discrete dynamics (central differences)
    Mat46 jac(const Vec4& x, const Vec2& u) const {
        Mat46 J;
        const double e = 1e-5;
        for (int j = 0; j < NZ; ++j) {
            Vec4 xp = x, xm = x; Vec2 up = u, um = u;
            if (j < NX) { xp(j) += e; xm(j) -= e; }
            else        { up(j - NX) += e; um(j - NX) -= e; }
            J.col(j) = (m_.step(xp, up) - m_.step(xm, um)) / (2.0 * e);
        }
        return J;
    }

    // Jacobian J and second-derivative tensor H[i] = Hessian of f_i w.r.t. z
    void derivs(const Vec4& x, const Vec2& u, Mat46& J,
                std::array<Mat6, NX>& H) const {
        J = jac(x, u);
        const double h = 1e-4;
        for (int j = 0; j < NZ; ++j) {
            Vec4 xp = x, xm = x; Vec2 up = u, um = u;
            if (j < NX) { xp(j) += h; xm(j) -= h; }
            else        { up(j - NX) += h; um(j - NX) -= h; }
            Mat46 dJ = (jac(xp, up) - jac(xm, um)) / (2.0 * h);
            for (int i = 0; i < NX; ++i) H[i].row(j) = dJ.row(i);
        }
    }

    bool backward(const std::vector<Vec4>& X, const std::vector<Vec2>& U,
                  double mu, std::vector<Mat24>& K, std::vector<Vec2>& d) const {
        Vec4 Vx  = Qf_ * (X[N_] - xref_);
        Mat4 Vxx = Qf_;

        for (int k = N_ - 1; k >= 0; --k) {
            Mat46 J; std::array<Mat6, NX> H;
            derivs(X[k], U[k], J, H);
            Mat4  A = J.leftCols<NX>();
            Mat42 B = J.rightCols<NU>();

            Vec4 Qx  = Q_ * (X[k] - xref_) + A.transpose() * Vx;
            Vec2 Qu  = R_ * U[k]           + B.transpose() * Vx;
            Mat4 Qxx = Q_ + A.transpose() * Vxx * A;
            Mat2 Quu = R_ + B.transpose() * Vxx * B;
            Mat24 Qux = B.transpose() * Vxx * A;

            // DDP: second-order dynamics terms
            for (int i = 0; i < NX; ++i) {
                Qxx += Vx(i) * H[i].topLeftCorner<NX, NX>();
                Qux += Vx(i) * H[i].bottomLeftCorner<NU, NX>();
                Quu += Vx(i) * H[i].bottomRightCorner<NU, NU>();
            }

            Mat2 Quu_reg = Quu + mu * Mat2::Identity();
            Eigen::LLT<Mat2> llt(Quu_reg);
            if (llt.info() != Eigen::Success) return false;  // not pos. def.

            d[k] = -llt.solve(Qu);
            K[k] = -llt.solve(Qux);

            Vx  = Qx  + K[k].transpose() * Quu * d[k]
                      + K[k].transpose() * Qu
                      + Qux.transpose() * d[k];
            Vxx = Qxx + K[k].transpose() * Quu * K[k]
                      + K[k].transpose() * Qux
                      + Qux.transpose() * K[k];
            Vxx = 0.5 * (Vxx + Vxx.transpose());
        }
        return true;
    }

    void forward(const Vec4& x0, const std::vector<Vec4>& X,
                 const std::vector<Vec2>& U, const std::vector<Mat24>& K,
                 const std::vector<Vec2>& d, double alpha,
                 std::vector<Vec4>& Xn, std::vector<Vec2>& Un) const {
        Xn[0] = x0;
        for (int k = 0; k < N_; ++k) {
            Un[k] = U[k] + alpha * d[k] + K[k] * (Xn[k] - X[k]);
            Xn[k + 1] = m_.step(Xn[k], Un[k]);
        }
    }
};

}  // namespace bicycle
