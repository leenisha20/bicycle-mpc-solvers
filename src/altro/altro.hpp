#pragma once
#include <vector>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <Eigen/Dense>
#include "bicycle_model.hpp"

namespace bicycle {

struct ALTROOptions {
    int    max_outer  = 20;
    int    max_inner  = 100;
    double a_max      = 3.0;
    double delta_max  = 0.5;
    double rho0       = 1.0;
    double rho_factor = 10.0;
    double rho_max    = 1e8;
    double cstr_tol   = 1e-4;
    double inner_tol  = 1e-6;
    double mu_min     = 1e-6;
    double mu_max     = 1e10;
    double mu_factor  = 4.0;
    bool   verbose    = true;
};

class ALTRO {
public:
    static constexpr int NC = 5;  // 4 input limits + v >= 0
    using Vec5  = Eigen::Matrix<double, NC, 1>;
    using Mat5  = Eigen::Matrix<double, NC, NC>;
    using Mat4  = Eigen::Matrix<double, NX, NX>;
    using Mat2  = Eigen::Matrix<double, NU, NU>;
    using Mat24 = Eigen::Matrix<double, NU, NX>;
    using Mat42 = Eigen::Matrix<double, NX, NU>;
    using Mat46 = Eigen::Matrix<double, NX, NX + NU>;
    using Mat54 = Eigen::Matrix<double, NC, NX>;
    using Mat52 = Eigen::Matrix<double, NC, NU>;

    ALTRO(const BicycleModel& model, int N, const Mat4& Q, const Mat2& R,
          const Mat4& Qf, const Vec4& xref,
          const ALTROOptions& opt = ALTROOptions())
        : m_(model), N_(N), Q_(Q), R_(R), Qf_(Qf), xref_(xref), opt_(opt) {
        Cx_.setZero(); Cu_.setZero();
        Cu_(0, 0) =  1.0;  // a - amax
        Cu_(1, 0) = -1.0;  // -a - amax
        Cu_(2, 1) =  1.0;  // delta - dmax
        Cu_(3, 1) = -1.0;  // -delta - dmax
        Cx_(4, 3) = -1.0;  // -v
    }

    // U: initial guess (overwritten), X: resulting trajectory.
    // Returns the true cost (without penalty terms).
    double solve(const Vec4& x0, std::vector<Vec2>& U, std::vector<Vec4>& X) {
        X.assign(N_ + 1, Vec4::Zero());
        lam_.assign(N_, Vec5::Zero());
        lamN_ = 0.0;
        double rho = opt_.rho0;
        double mu = 1.0;
        rollout(x0, U, X);

        std::vector<Mat24> K(N_);
        std::vector<Vec2>  d(N_);
        const double alphas[] = {1.0, 0.5, 0.25, 0.125, 0.0625,
                                 0.03125, 0.015625, 0.0078125, 0.00390625};

        for (int outer = 0; outer < opt_.max_outer; ++outer) {
            double J = alCost(X, U, rho);
            mu = 1.0;
            int inner_used = 0;
            for (int it = 0; it < opt_.max_inner; ++it) {
                inner_used = it + 1;
                if (!backward(X, U, rho, mu, K, d)) {
                    mu *= opt_.mu_factor;
                    if (mu > opt_.mu_max) break;
                    continue;
                }
                bool accepted = false;
                std::vector<Vec4> Xn(N_ + 1);
                std::vector<Vec2> Un(N_);
                double Jn = J;
                for (double a : alphas) {
                    forward(x0, X, U, K, d, a, Xn, Un);
                    Jn = alCost(Xn, Un, rho);
                    if (Jn < J) { accepted = true; break; }
                }
                if (accepted) {
                    double dJ = J - Jn;
                    X = Xn; U = Un; J = Jn;
                    mu = std::max(mu / opt_.mu_factor, opt_.mu_min);
                    if (dJ < opt_.inner_tol) break;
                } else {
                    mu *= opt_.mu_factor;
                    if (mu > opt_.mu_max) break;
                }
            }
            double viol = maxViolation(X, U);
            if (opt_.verbose)
                std::cout << "outer " << outer << "  rho " << rho
                          << "  inner iters " << inner_used
                          << "  cost " << baseCost(X, U)
                          << "  max violation " << viol << std::endl;
            if (viol < opt_.cstr_tol) break;

            // multiplier and penalty update
            for (int k = 0; k < N_; ++k) {
                Vec5 c = cons(X[k], U[k]);
                lam_[k] = (lam_[k] + rho * c).cwiseMax(0.0);
            }
            lamN_ = std::max(0.0, lamN_ + rho * (-X[N_](3)));
            rho = std::min(rho * opt_.rho_factor, opt_.rho_max);
        }
        return baseCost(X, U);
    }

private:
    BicycleModel m_;
    int N_;
    Mat4 Q_; Mat2 R_; Mat4 Qf_; Vec4 xref_;
    ALTROOptions opt_;
    Mat54 Cx_; Mat52 Cu_;
    std::vector<Vec5> lam_;
    double lamN_ = 0.0;

    Vec5 cons(const Vec4& x, const Vec2& u) const {
        Vec5 c;
        c(0) =  u(0) - opt_.a_max;
        c(1) = -u(0) - opt_.a_max;
        c(2) =  u(1) - opt_.delta_max;
        c(3) = -u(1) - opt_.delta_max;
        c(4) = -x(3);
        return c;
    }

    double maxViolation(const std::vector<Vec4>& X,
                        const std::vector<Vec2>& U) const {
        double v = std::max(0.0, -X[N_](3));
        for (int k = 0; k < N_; ++k)
            v = std::max(v, std::max(0.0, cons(X[k], U[k]).maxCoeff()));
        return v;
    }

    void rollout(const Vec4& x0, const std::vector<Vec2>& U,
                 std::vector<Vec4>& X) const {
        X[0] = x0;
        for (int k = 0; k < N_; ++k) X[k + 1] = m_.step(X[k], U[k]);
    }

    double baseCost(const std::vector<Vec4>& X, const std::vector<Vec2>& U) const {
        double J = 0.0;
        for (int k = 0; k < N_; ++k) {
            Vec4 e = X[k] - xref_;
            J += 0.5 * e.dot(Q_ * e) + 0.5 * U[k].dot(R_ * U[k]);
        }
        Vec4 e = X[N_] - xref_;
        return J + 0.5 * e.dot(Qf_ * e);
    }

    double alCost(const std::vector<Vec4>& X, const std::vector<Vec2>& U,
                  double rho) const {
        double J = baseCost(X, U);
        for (int k = 0; k < N_; ++k) {
            Vec5 c = cons(X[k], U[k]);
            for (int i = 0; i < NC; ++i) {
                double p = std::max(0.0, lam_[k](i) + rho * c(i));
                J += (p * p - lam_[k](i) * lam_[k](i)) / (2.0 * rho);
            }
        }
        double p = std::max(0.0, lamN_ + rho * (-X[N_](3)));
        J += (p * p - lamN_ * lamN_) / (2.0 * rho);
        return J;
    }

    Mat46 jac(const Vec4& x, const Vec2& u) const {
        Mat46 J;
        const double e = 1e-6;
        for (int j = 0; j < NX + NU; ++j) {
            Vec4 xp = x, xm = x; Vec2 up = u, um = u;
            if (j < NX) { xp(j) += e; xm(j) -= e; }
            else        { up(j - NX) += e; um(j - NX) -= e; }
            J.col(j) = (m_.step(xp, up) - m_.step(xm, um)) / (2.0 * e);
        }
        return J;
    }

    bool backward(const std::vector<Vec4>& X, const std::vector<Vec2>& U,
                  double rho, double mu, std::vector<Mat24>& K,
                  std::vector<Vec2>& d) const {
        Vec4 Vx  = Qf_ * (X[N_] - xref_);
        Mat4 Vxx = Qf_;
        double acN = lamN_ + rho * (-X[N_](3));
        if (acN > 0.0) { Vx(3) -= acN; Vxx(3, 3) += rho; }

        for (int k = N_ - 1; k >= 0; --k) {
            Mat46 J = jac(X[k], U[k]);
            Mat4  A = J.leftCols<NX>();
            Mat42 B = J.rightCols<NU>();

            Vec4 lx = Q_ * (X[k] - xref_);
            Vec2 lu = R_ * U[k];
            Mat4 lxx = Q_;
            Mat2 luu = R_;
            Mat24 lux = Mat24::Zero();

            // augmented-Lagrangian terms of the active constraints
            Vec5 ac = lam_[k] + rho * cons(X[k], U[k]);
            Vec5 act;
            for (int i = 0; i < NC; ++i) act(i) = ac(i) > 0.0 ? 1.0 : 0.0;
            Vec5 acp = ac.cwiseProduct(act);
            Mat5 Ia = (rho * act).asDiagonal();
            lx  += Cx_.transpose() * acp;
            lu  += Cu_.transpose() * acp;
            lxx += Cx_.transpose() * Ia * Cx_;
            luu += Cu_.transpose() * Ia * Cu_;
            lux += Cu_.transpose() * Ia * Cx_;

            Vec4 Qx  = lx + A.transpose() * Vx;
            Vec2 Qu  = lu + B.transpose() * Vx;
            Mat4 Qxx = lxx + A.transpose() * Vxx * A;
            Mat2 Quu = luu + B.transpose() * Vxx * B;
            Mat24 Qux = lux + B.transpose() * Vxx * A;

            Mat2 Quu_reg = Quu + mu * Mat2::Identity();
            Eigen::LLT<Mat2> llt(Quu_reg);
            if (llt.info() != Eigen::Success) return false;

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
