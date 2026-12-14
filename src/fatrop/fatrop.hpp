#pragma once
#include <vector>
#include <array>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <Eigen/Dense>
#include "bicycle_model.hpp"

namespace bicycle {

struct FATROPOptions {
    int    max_iter  = 100;
    double tol       = 1e-5;
    double sigma     = 0.1;     // mu = sigma * average complementarity
    double tau       = 0.995;   // fraction to boundary
    double a_max     = 3.0;
    double delta_max = 0.5;
    bool   verbose   = true;
};

class FATROP {
public:
    static constexpr int NC = 5;
    using Vec5  = Eigen::Matrix<double, NC, 1>;
    using Mat4  = Eigen::Matrix<double, NX, NX>;
    using Mat2  = Eigen::Matrix<double, NU, NU>;
    using Mat24 = Eigen::Matrix<double, NU, NX>;
    using Mat42 = Eigen::Matrix<double, NX, NU>;
    using Mat46 = Eigen::Matrix<double, NX, NX + NU>;
    using Mat6  = Eigen::Matrix<double, NX + NU, NX + NU>;
    using Mat54 = Eigen::Matrix<double, NC, NX>;
    using Mat52 = Eigen::Matrix<double, NC, NU>;

    FATROP(const BicycleModel& model, int N, const Mat4& Q, const Mat2& R,
           const Mat4& Qf, const Vec4& xref,
           const FATROPOptions& opt = FATROPOptions())
        : m_(model), N_(N), Q_(Q), R_(R), Qf_(Qf), xref_(xref), opt_(opt) {
        Cx_.setZero(); Cu_.setZero();
        Cu_(0, 0) =  1.0;  // a - amax
        Cu_(1, 0) = -1.0;  // -a - amax
        Cu_(2, 1) =  1.0;  // delta - dmax
        Cu_(3, 1) = -1.0;  // -delta - dmax
        Cx_(4, 3) = -1.0;  // -v
    }

    double solve(const Vec4& x0, std::vector<Vec2>& U, std::vector<Vec4>& X) {
        Iter it;
        it.U = U;
        it.X.assign(N_ + 1, Vec4::Zero());
        it.X[0] = x0;
        for (int k = 0; k < N_; ++k) it.X[k + 1] = m_.step(it.X[k], it.U[k]);
        it.lam.assign(N_ + 1, Vec4::Zero());
        it.s.resize(N_); it.z.resize(N_);
        for (int k = 0; k < N_; ++k) {
            Vec5 c = cons(it.X[k], it.U[k]);
            it.s[k] = (-c).cwiseMax(0.1);
            it.z[k] = Vec5::Ones();
        }
        it.sN = std::max(it.X[N_](3), 0.1);
        it.zN = 1.0;

        const int ncons = NC * N_ + 1;
        bool converged = false;

        for (int iter = 0; iter < opt_.max_iter; ++iter) {
            // convergence check (mu = 0)
            Res r0; residual(it, 0.0, r0);
            if (opt_.verbose)
                std::cout << std::setw(3) << iter
                          << "  cost " << std::setw(10) << baseCost(it.X, it.U)
                          << "  eq " << std::scientific << std::setprecision(1) << r0.inf_eq
                          << "  dual " << r0.inf_du
                          << "  comp " << r0.inf_comp
                          << std::fixed << std::setprecision(6) << std::endl;
            double worst = std::max(std::max(r0.inf_eq, r0.inf_du),
                                    std::max(r0.inf_c, r0.inf_comp));
            if (worst < opt_.tol) { converged = true; break; }

            double comp_sum = it.sN * it.zN;
            for (int k = 0; k < N_; ++k) comp_sum += it.s[k].dot(it.z[k]);
            double mu = std::max(opt_.sigma * comp_sum / ncons, 1e-10);

            Res res; residual(it, mu, res);

            // stage data for the LQ subproblem
            std::vector<Stage> S(N_);
            for (int k = 0; k < N_; ++k) {
                Mat46 J; std::array<Mat6, NX> H;
                derivs(it.X[k], it.U[k], J, H);
                Stage& st = S[k];
                st.A = J.leftCols<NX>();
                st.B = J.rightCols<NU>();
                Mat6 Hz = Mat6::Zero();
                for (int i = 0; i < NX; ++i) Hz -= it.lam[k + 1](i) * H[i];
                st.Hxx = Q_ + Hz.topLeftCorner<NX, NX>();
                st.Hux = Hz.bottomLeftCorner<NU, NX>();
                st.Huu = R_ + Hz.bottomRightCorner<NU, NU>();
                Vec5 sig = it.z[k].cwiseQuotient(it.s[k]);
                Vec5 w = (mu * it.s[k].cwiseInverse()) + sig.cwiseProduct(res.c[k]);
                st.Hxx += Cx_.transpose() * sig.asDiagonal() * Cx_;
                st.Hux += Cu_.transpose() * sig.asDiagonal() * Cx_;
                st.Huu += Cu_.transpose() * sig.asDiagonal() * Cu_;
                st.Hxx = 0.5 * (st.Hxx + st.Hxx.transpose());
                st.qx = Q_ * (it.X[k] - xref_) + Cx_.transpose() * w;
                st.qu = R_ * it.U[k] + Cu_.transpose() * w;
                st.b  = -res.eq[k];
            }
            double sigN = it.zN / it.sN;
            double wN = mu / it.sN + sigN * res.cN;
            Mat4 PN = Qf_; PN(3, 3) += sigN;
            Vec4 pN = Qf_ * (it.X[N_] - xref_); pN(3) -= wN;

            // Riccati recursion, with regularization retry
            std::vector<Mat24> K(N_); std::vector<Vec2> d(N_);
            std::vector<Mat4> P(N_ + 1); std::vector<Vec4> p(N_ + 1);
            double reg = 0.0;
            bool ok = riccati(S, PN, pN, reg, K, d, P, p);
            while (!ok && reg < 1e8) {
                reg = (reg == 0.0) ? 1e-6 : reg * 10.0;
                ok = riccati(S, PN, pN, reg, K, d, P, p);
            }
            if (!ok) { std::cout << "Riccati failed" << std::endl; break; }

            // forward sweep: primal step and new multipliers
            std::vector<Vec4> dX(N_ + 1, Vec4::Zero());
            std::vector<Vec2> dU(N_);
            std::vector<Vec4> lamNew(N_ + 1, Vec4::Zero());
            for (int k = 0; k < N_; ++k) {
                dU[k] = d[k] + K[k] * dX[k];
                dX[k + 1] = S[k].A * dX[k] + S[k].B * dU[k] + S[k].b;
                lamNew[k + 1] = -(P[k + 1] * dX[k + 1] + p[k + 1]);
            }

            // slack and dual steps
            std::vector<Vec5> ds(N_), dz(N_);
            double alpha = 1.0;
            for (int k = 0; k < N_; ++k) {
                Vec5 Cdw = Cx_ * dX[k] + Cu_ * dU[k];
                Vec5 sig = it.z[k].cwiseQuotient(it.s[k]);
                ds[k] = -(res.c[k] + Cdw);
                dz[k] = -res.comp[k].cwiseQuotient(it.s[k])
                        + sig.cwiseProduct(res.c[k] + Cdw);
                for (int i = 0; i < NC; ++i) {
                    if (ds[k](i) < 0) alpha = std::min(alpha, -opt_.tau * it.s[k](i) / ds[k](i));
                    if (dz[k](i) < 0) alpha = std::min(alpha, -opt_.tau * it.z[k](i) / dz[k](i));
                }
            }
            double CdwN = -dX[N_](3);
            double dsN = -(res.cN + CdwN);
            double dzN = -res.compN / it.sN + sigN * (res.cN + CdwN);
            if (dsN < 0) alpha = std::min(alpha, -opt_.tau * it.sN / dsN);
            if (dzN < 0) alpha = std::min(alpha, -opt_.tau * it.zN / dzN);

            // backtracking line search on the residual norm
            bool accepted = false;
            Iter tr = it;
            for (int ls = 0; ls < 14; ++ls) {
                for (int k = 0; k <= N_; ++k) {
                    tr.X[k] = it.X[k] + alpha * dX[k];
                    tr.lam[k] = it.lam[k] + alpha * (lamNew[k] - it.lam[k]);
                }
                for (int k = 0; k < N_; ++k) {
                    tr.U[k] = it.U[k] + alpha * dU[k];
                    tr.s[k] = it.s[k] + alpha * ds[k];
                    tr.z[k] = it.z[k] + alpha * dz[k];
                }
                tr.sN = it.sN + alpha * dsN;
                tr.zN = it.zN + alpha * dzN;
                tr.lam[0].setZero();
                Res rt; residual(tr, mu, rt);
                if (rt.merit <= (1.0 - 1e-4 * alpha) * res.merit) { accepted = true; break; }
                alpha *= 0.5;
            }
            if (!accepted) { std::cout << "Line search failed" << std::endl; break; }
            it = tr;
        }

        if (opt_.verbose)
            std::cout << (converged ? "FATROP-style IPM converged" : "Stopped without full convergence")
                      << std::endl;
        U = it.U; X = it.X;
        return baseCost(X, U);
    }

private:
    struct Iter {
        std::vector<Vec4> X, lam;
        std::vector<Vec2> U;
        std::vector<Vec5> s, z;
        double sN = 1.0, zN = 1.0;
    };
    struct Res {
        std::vector<Vec4> eq, dx;
        std::vector<Vec2> du;
        std::vector<Vec5> c, comp;
        double cN = 0, compN = 0, merit = 0;
        double inf_eq = 0, inf_c = 0, inf_du = 0, inf_comp = 0;
    };
    struct Stage {
        Mat4 A; Mat42 B; Mat4 Hxx; Mat24 Hux; Mat2 Huu;
        Vec4 qx; Vec2 qu; Vec4 b;
    };

    BicycleModel m_;
    int N_;
    Mat4 Q_; Mat2 R_; Mat4 Qf_; Vec4 xref_;
    FATROPOptions opt_;
    Mat54 Cx_; Mat52 Cu_;

    Vec5 cons(const Vec4& x, const Vec2& u) const {
        Vec5 c;
        c(0) =  u(0) - opt_.a_max;
        c(1) = -u(0) - opt_.a_max;
        c(2) =  u(1) - opt_.delta_max;
        c(3) = -u(1) - opt_.delta_max;
        c(4) = -x(3);
        return c;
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

    // Jacobian and second-derivative tensor of the discrete dynamics
    void derivs(const Vec4& x, const Vec2& u, Mat46& J,
                std::array<Mat6, NX>& H) const {
        J = jac(x, u);
        const double h = 1e-4;
        for (int j = 0; j < NX + NU; ++j) {
            Vec4 xp = x, xm = x; Vec2 up = u, um = u;
            if (j < NX) { xp(j) += h; xm(j) -= h; }
            else        { up(j - NX) += h; um(j - NX) -= h; }
            Mat46 dJ = (jac(xp, up) - jac(xm, um)) / (2.0 * h);
            for (int i = 0; i < NX; ++i) H[i].row(j) = dJ.row(i);
        }
        for (int i = 0; i < NX; ++i) H[i] = 0.5 * (H[i] + H[i].transpose()).eval();
    }

    void residual(const Iter& it, double mu, Res& r) const {
        r.eq.resize(N_); r.c.resize(N_); r.comp.resize(N_);
        r.dx.assign(N_ + 1, Vec4::Zero()); r.du.resize(N_);
        double sq = 0.0;
        r.inf_eq = r.inf_c = r.inf_du = r.inf_comp = 0.0;
        const double inf = 0.0;
        (void)inf;
        for (int k = 0; k < N_; ++k) {
            r.eq[k] = it.X[k + 1] - m_.step(it.X[k], it.U[k]);
            r.c[k]  = cons(it.X[k], it.U[k]) + it.s[k];
            r.comp[k] = (it.s[k].cwiseProduct(it.z[k]).array() - mu).matrix();
            Mat46 J = jac(it.X[k], it.U[k]);
            Mat4  A = J.leftCols<NX>();
            Mat42 B = J.rightCols<NU>();
            Vec4 dxk = Vec4::Zero();
            if (k >= 1)
                dxk = Q_ * (it.X[k] - xref_) + Cx_.transpose() * it.z[k]
                      + it.lam[k] - A.transpose() * it.lam[k + 1];
            r.dx[k] = dxk;
            r.du[k] = R_ * it.U[k] + Cu_.transpose() * it.z[k]
                      - B.transpose() * it.lam[k + 1];
            r.inf_eq   = std::max(r.inf_eq,   r.eq[k].lpNorm<Eigen::Infinity>());
            r.inf_c    = std::max(r.inf_c,    r.c[k].lpNorm<Eigen::Infinity>());
            r.inf_comp = std::max(r.inf_comp, r.comp[k].lpNorm<Eigen::Infinity>());
            r.inf_du   = std::max(r.inf_du, std::max(dxk.lpNorm<Eigen::Infinity>(),
                                                     r.du[k].lpNorm<Eigen::Infinity>()));
            sq += r.eq[k].squaredNorm() + r.c[k].squaredNorm()
                + r.comp[k].squaredNorm() + dxk.squaredNorm() + r.du[k].squaredNorm();
        }
        r.cN = -it.X[N_](3) + it.sN;
        r.compN = it.sN * it.zN - mu;
        Vec4 dN = Qf_ * (it.X[N_] - xref_) + it.lam[N_];
        dN(3) -= it.zN;
        r.dx[N_] = dN;
        r.inf_c    = std::max(r.inf_c, std::abs(r.cN));
        r.inf_comp = std::max(r.inf_comp, std::abs(r.compN));
        r.inf_du   = std::max(r.inf_du, dN.lpNorm<Eigen::Infinity>());
        sq += r.cN * r.cN + r.compN * r.compN + dN.squaredNorm();
        r.merit = std::sqrt(sq);
    }

    bool riccati(const std::vector<Stage>& S, const Mat4& PN, const Vec4& pN,
                 double reg, std::vector<Mat24>& K, std::vector<Vec2>& d,
                 std::vector<Mat4>& P, std::vector<Vec4>& p) const {
        P[N_] = PN; p[N_] = pN;
        for (int k = N_ - 1; k >= 0; --k) {
            const Stage& st = S[k];
            Vec4 pp = p[k + 1] + P[k + 1] * st.b;
            Vec4 Qx = st.qx + st.A.transpose() * pp;
            Vec2 Qu = st.qu + st.B.transpose() * pp;
            Mat4  Qxx = st.Hxx + st.A.transpose() * P[k + 1] * st.A;
            Mat2  Quu = st.Huu + st.B.transpose() * P[k + 1] * st.B + reg * Mat2::Identity();
            Mat24 Qux = st.Hux + st.B.transpose() * P[k + 1] * st.A;
            Eigen::LLT<Mat2> llt(Quu);
            if (llt.info() != Eigen::Success) return false;
            d[k] = -llt.solve(Qu);
            K[k] = -llt.solve(Qux);
            P[k] = Qxx + K[k].transpose() * Quu * K[k]
                       + K[k].transpose() * Qux + Qux.transpose() * K[k];
            P[k] = 0.5 * (P[k] + P[k].transpose());
            p[k] = Qx + K[k].transpose() * Quu * d[k]
                      + K[k].transpose() * Qu + Qux.transpose() * d[k];
        }
        return true;
    }
};

}  // namespace bicycle
