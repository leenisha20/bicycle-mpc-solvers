#pragma once
#include <vector>
#include <algorithm>
#include <cmath>
#include <Eigen/Dense>
#include "bicycle_model.hpp"

namespace bicycle {

struct SQPOptions {
    double a_max     = 3.0;
    double delta_max = 0.5;
    int    qp_max_it = 50;
    double qp_tol    = 1e-6;
};

class SQPRTI {
public:
    using VecX = Eigen::VectorXd;
    using MatX = Eigen::MatrixXd;

    SQPRTI(const BicycleModel& model, int N, const Eigen::Matrix4d& Q,
           const Eigen::Matrix2d& R, const Eigen::Matrix4d& Qf,
           const Vec4& xref, const SQPOptions& opt = SQPOptions())
        : m_(model), N_(N), Q_(Q), R_(R), Qf_(Qf), xref_(xref), opt_(opt),
          U_(VecX::Zero(2 * N)) {}

    // One SQP iteration from state x0. Returns ||du|| (step size).
    double iterate(const Vec4& x0) {
        const int n = 2 * N_;
        // 1. rollout + linearization
        std::vector<Vec4> X(N_ + 1);
        std::vector<Eigen::Matrix4d> A(N_);
        std::vector<Eigen::Matrix<double, 4, 2>> B(N_);
        X[0] = x0;
        for (int k = 0; k < N_; ++k) {
            Vec2 uk = U_.segment<2>(2 * k);
            Eigen::Matrix<double, 4, 6> J = jac(X[k], uk);
            A[k] = J.leftCols<4>();
            B[k] = J.rightCols<2>();
            X[k + 1] = m_.step(X[k], uk);
        }

        // 2. condensed prediction matrix Gamma (4N x 2N)
        MatX G = MatX::Zero(4 * N_, n);
        for (int j = 1; j <= N_; ++j) {
            for (int k = 0; k < j - 1; ++k)
                G.block<4, 2>(4 * (j - 1), 2 * k) =
                    A[j - 1] * G.block<4, 2>(4 * (j - 2), 2 * k);
            G.block<4, 2>(4 * (j - 1), 2 * (j - 1)) = B[j - 1];
        }

        // 3. Gauss-Newton Hessian and gradient
        MatX WG = G;
        VecX We(4 * N_);
        for (int j = 1; j <= N_; ++j) {
            const Eigen::Matrix4d& W = (j == N_) ? Qf_ : Q_;
            WG.middleRows<4>(4 * (j - 1)) = W * G.middleRows<4>(4 * (j - 1));
            We.segment<4>(4 * (j - 1)) = W * (X[j] - xref_);
        }
        MatX H = G.transpose() * WG;
        VecX g = G.transpose() * We;
        for (int k = 0; k < N_; ++k) {
            H.block<2, 2>(2 * k, 2 * k) += R_;
            g.segment<2>(2 * k) += R_ * U_.segment<2>(2 * k);
        }

        // 4. box QP on du
        VecX lb(n), ub(n);
        for (int k = 0; k < N_; ++k) {
            lb(2 * k)     = -opt_.a_max     - U_(2 * k);
            ub(2 * k)     =  opt_.a_max     - U_(2 * k);
            lb(2 * k + 1) = -opt_.delta_max - U_(2 * k + 1);
            ub(2 * k + 1) =  opt_.delta_max - U_(2 * k + 1);
        }
        VecX du = VecX::Zero(n);
        qp_iters_ = solveBoxQP(H, g, lb, ub, du);

        // 5. full step (no line search: this is the RTI idea)
        U_ += du;
        for (int k = 0; k < N_; ++k) {
            U_(2 * k)     = std::clamp(U_(2 * k),     -opt_.a_max,     opt_.a_max);
            U_(2 * k + 1) = std::clamp(U_(2 * k + 1), -opt_.delta_max, opt_.delta_max);
        }
        return du.norm();
    }

    // Initialization: several SQP iterations on the first state (no shifting)
    double warmup(const Vec4& x0, int n_iter) {
        double s = 0.0;
        for (int i = 0; i < n_iter; ++i) s = iterate(x0);
        return s;
    }

    // One RTI step: one SQP iteration, return u_0, shift the plan forward
    Vec2 control(const Vec4& x0) {
        iterate(x0);
        Vec2 u0 = U_.segment<2>(0);
        for (int k = 0; k < N_ - 1; ++k) U_.segment<2>(2 * k) = U_.segment<2>(2 * (k + 1));
        return u0;
    }

    int lastQPIters() const { return qp_iters_; }

private:
    BicycleModel m_;
    int N_;
    Eigen::Matrix4d Q_; Eigen::Matrix2d R_; Eigen::Matrix4d Qf_;
    Vec4 xref_;
    SQPOptions opt_;
    VecX U_;
    int qp_iters_ = 0;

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

    // Projected Newton for: min 0.5 z'Hz + g'z  s.t. lb <= z <= ub  (H > 0)
    int solveBoxQP(const MatX& H, const VecX& g, const VecX& lb,
                   const VecX& ub, VecX& z) const {
        const int n = (int)g.size();
        auto proj = [&](const VecX& v) { return v.cwiseMax(lb).cwiseMin(ub).eval(); };
        auto fobj = [&](const VecX& v) { return 0.5 * v.dot(H * v) + g.dot(v); };
        const double Lf = H.norm();   // Frobenius norm >= largest eigenvalue
        z = proj(z);

        for (int it = 0; it < opt_.qp_max_it; ++it) {
            VecX gr = H * z + g;
            VecX pg = proj(z - gr) - z;
            if (pg.norm() < opt_.qp_tol) return it;

            // free set: not stuck on a bound with the gradient pushing outward
            const double eps = 1e-9;
            std::vector<int> F;
            for (int i = 0; i < n; ++i) {
                bool atL = z(i) <= lb(i) + eps && gr(i) > 0;
                bool atU = z(i) >= ub(i) - eps && gr(i) < 0;
                if (!atL && !atU) F.push_back(i);
            }
            if (F.empty()) return it;

            const int nf = (int)F.size();
            MatX HFF(nf, nf);
            VecX rhs(nf);
            for (int a = 0; a < nf; ++a) {
                rhs(a) = -gr(F[a]);
                for (int b = 0; b < nf; ++b) HFF(a, b) = H(F[a], F[b]);
            }
            VecX dF = HFF.ldlt().solve(rhs);
            VecX d = VecX::Zero(n);
            for (int a = 0; a < nf; ++a) d(F[a]) = dF(a);

            // projected line search on the Newton direction
            double f0 = fobj(z), alpha = 1.0;
            bool ok = false;
            for (int j = 0; j < 25; ++j) {
                VecX zn = proj(z + alpha * d);
                if (fobj(zn) <= f0 + 1e-4 * gr.dot(zn - z)) { z = zn; ok = true; break; }
                alpha *= 0.5;
            }
            if (!ok) z = proj(z - gr / Lf);   // safe gradient fallback
        }
        return opt_.qp_max_it;
    }
};

}  // namespace bicycle
