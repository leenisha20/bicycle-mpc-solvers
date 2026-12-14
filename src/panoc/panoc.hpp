#pragma once
#include <vector>
#include <deque>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <Eigen/Dense>
#include "bicycle_model.hpp"

namespace bicycle {

struct PANOCOptions {
    int    max_iter  = 1000;
    double tol       = 1e-4;   // stop when ||r|| < tol
    int    mem       = 10;     // L-BFGS memory
    double a_max     = 3.0;
    double delta_max = 0.5;
};

class PANOC {
public:
    using VecX = Eigen::VectorXd;

    PANOC(const BicycleModel& model, int N, const Eigen::Matrix4d& Q,
          const Eigen::Matrix2d& R, const Eigen::Matrix4d& Qf,
          const Vec4& xref, const PANOCOptions& opt = PANOCOptions())
        : m_(model), N_(N), Q_(Q), R_(R), Qf_(Qf), xref_(xref), opt_(opt) {}

    // u: 2N inputs [a0, d0, a1, d1, ...] (initial guess, overwritten)
    double solve(const Vec4& x0, VecX& u, std::vector<Vec4>& X) {
        u = proj(u);
        double f; VecX g;
        eval(x0, u, f, &g);

        // Lipschitz estimate of grad J by a finite difference
        double L;
        {
            VecX dir = VecX::Ones(u.size()).normalized();
            VecX u2 = u + 1e-4 * dir;
            double f2; VecX g2;
            eval(x0, u2, f2, &g2);
            L = std::max((g2 - g).norm() / 1e-4, 1e-3);
        }
        double gamma = 0.95 / L;

        std::deque<VecX> S, Y;
        VecX up, p, ut, utp, pt, gt, r;
        double fp, ft;

        for (int it = 0; it < opt_.max_iter; ++it) {
            // 1. projected gradient step with backtracking on gamma
            while (true) {
                up = proj(u - gamma * g);
                p = up - u;
                eval(x0, up, fp, nullptr);
                if (fp <= f + g.dot(p) + 0.5 * L * p.squaredNorm()
                              + 1e-12 * std::abs(f)) break;
                L *= 2.0;
                gamma = 0.95 / L;
                S.clear(); Y.clear();
                if (L > 1e12) break;
            }
            r = -p / gamma;
            double rn = r.norm();
            if (it % 20 == 0)
                std::cout << "iter " << it << "  cost " << f
                          << "  ||r|| " << rn << std::endl;
            if (rn < opt_.tol) {
                std::cout << "PANOC converged at iter " << it
                          << "  ||r|| " << rn << std::endl;
                break;
            }

            double phi = f + g.dot(p) + p.squaredNorm() / (2.0 * gamma);
            double decr = (1.0 - gamma * L) / (2.0 * gamma) * p.squaredNorm();

            // 2. L-BFGS direction
            VecX d = -lbfgs(r, S, Y, gamma);

            // 3. line search on tau
            double tau = 1.0;
            bool accepted = false;
            for (int j = 0; j < 10; ++j) {
                ut = proj(u + (1.0 - tau) * p + tau * d);
                eval(x0, ut, ft, &gt);
                utp = proj(ut - gamma * gt);
                pt = utp - ut;
                double phit = ft + gt.dot(pt) + pt.squaredNorm() / (2.0 * gamma);
                if (phit <= phi - decr) { accepted = true; break; }
                tau *= 0.5;
            }
            if (!accepted) {            // fall back to the plain gradient step
                ut = up;
                eval(x0, ut, ft, &gt);
                utp = proj(ut - gamma * gt);
            }

            // 4. update L-BFGS memory
            VecX rt = (ut - utp) / gamma;
            VecX s = ut - u, y = rt - r;
            if (s.dot(y) > 1e-10 * s.squaredNorm()) {
                S.push_back(s); Y.push_back(y);
                if ((int)S.size() > opt_.mem) { S.pop_front(); Y.pop_front(); }
            }
            u = ut; f = ft; g = gt;
        }

        // final trajectory
        X.assign(N_ + 1, Vec4::Zero());
        X[0] = x0;
        for (int k = 0; k < N_; ++k)
            X[k + 1] = m_.step(X[k], Vec2(u(2 * k), u(2 * k + 1)));
        return f;
    }

private:
    BicycleModel m_;
    int N_;
    Eigen::Matrix4d Q_; Eigen::Matrix2d R_; Eigen::Matrix4d Qf_;
    Vec4 xref_;
    PANOCOptions opt_;

    VecX proj(const VecX& u) const {
        VecX c = u;
        for (int k = 0; k < N_; ++k) {
            c(2 * k)     = std::clamp(c(2 * k),     -opt_.a_max,     opt_.a_max);
            c(2 * k + 1) = std::clamp(c(2 * k + 1), -opt_.delta_max, opt_.delta_max);
        }
        return c;
    }

    Eigen::Matrix<double, 4, 6> jac(const Vec4& x, const Vec2& u) const {
        Eigen::Matrix<double, 4, 6> J;
        const double e = 1e-6;
        for (int j = 0; j < 6; ++j) {
            Vec4 xp = x, xm = x; Vec2 up = u, um = u;
            if (j < 4) { xp(j) += e; xm(j) -= e; }
            else       { up(j - 4) += e; um(j - 4) -= e; }
            J.col(j) = (m_.step(xp, up) - m_.step(xm, um)) / (2.0 * e);
        }
        return J;
    }

    // cost f and (optionally) gradient g via adjoint sweep
    void eval(const Vec4& x0, const VecX& u, double& f, VecX* g) const {
        std::vector<Vec4> X(N_ + 1);
        X[0] = x0;
        f = 0.0;
        for (int k = 0; k < N_; ++k) {
            Vec2 uk(u(2 * k), u(2 * k + 1));
            Vec4 e = X[k] - xref_;
            f += 0.5 * e.dot(Q_ * e) + 0.5 * uk.dot(R_ * uk);
            X[k + 1] = m_.step(X[k], uk);
        }
        Vec4 eN = X[N_] - xref_;
        f += 0.5 * eN.dot(Qf_ * eN);
        if (!g) return;

        g->resize(2 * N_);
        Vec4 lam = Qf_ * eN;
        for (int k = N_ - 1; k >= 0; --k) {
            Vec2 uk(u(2 * k), u(2 * k + 1));
            Eigen::Matrix<double, 4, 6> J = jac(X[k], uk);
            Eigen::Matrix4d A = J.leftCols<4>();
            Eigen::Matrix<double, 4, 2> B = J.rightCols<2>();
            Vec2 gk = R_ * uk + B.transpose() * lam;
            g->segment<2>(2 * k) = gk;
            lam = Q_ * (X[k] - xref_) + A.transpose() * lam;
        }
    }

    // two-loop recursion: returns H*r
    VecX lbfgs(const VecX& r, const std::deque<VecX>& S,
               const std::deque<VecX>& Y, double gamma) const {
        int m = (int)S.size();
        VecX q = r;
        std::vector<double> alpha(m), rho(m);
        for (int i = m - 1; i >= 0; --i) {
            rho[i] = 1.0 / Y[i].dot(S[i]);
            alpha[i] = rho[i] * S[i].dot(q);
            q -= alpha[i] * Y[i];
        }
        double h0 = gamma;
        if (m > 0) h0 = S[m - 1].dot(Y[m - 1]) / Y[m - 1].squaredNorm();
        VecX z = h0 * q;
        for (int i = 0; i < m; ++i) {
            double beta = rho[i] * Y[i].dot(z);
            z += S[i] * (alpha[i] - beta);
        }
        return z;
    }
};

}  // namespace bicycle
