#pragma once
#include <vector>
#include <Eigen/Dense>
#include "IpTNLP.hpp"
#include "bicycle_model.hpp"

namespace bicycle {

class BicycleNLP : public Ipopt::TNLP {
public:
    using Index = Ipopt::Index;
    using Number = Ipopt::Number;

    BicycleNLP(const BicycleModel& m, int N, const Eigen::Matrix4d& Q,
               const Eigen::Matrix2d& R, const Eigen::Matrix4d& Qf,
               const Vec4& xinit, const Vec4& xref)
        : m_(m), N_(N), Q_(Q), R_(R), Qf_(Qf), xinit_(xinit), xref_(xref) {}

    std::vector<double> sol;  // solution z

    bool get_nlp_info(Index& n, Index& m, Index& nnz_jac_g, Index& nnz_h_lag,
                      IndexStyleEnum& style) override {
        n = 4 * (N_ + 1) + 2 * N_;
        m = 4 * (N_ + 1);
        nnz_jac_g = 4 + 28 * N_;
        nnz_h_lag = 0;
        style = C_STYLE;
        return true;
    }

    bool get_bounds_info(Index n, Number* xl, Number* xu, Index m,
                         Number* gl, Number* gu) override {
        for (int k = 0; k <= N_; ++k) {
            for (int i = 0; i < 4; ++i) { xl[xi(k) + i] = -1e20; xu[xi(k) + i] = 1e20; }
            xl[xi(k) + 3] = 0.0;   // v >= 0
            xu[xi(k) + 3] = 10.0;  // v <= 10
        }
        for (int k = 0; k < N_; ++k) {
            xl[ui(k)]     = -3.0; xu[ui(k)]     = 3.0;   // acceleration
            xl[ui(k) + 1] = -0.5; xu[ui(k) + 1] = 0.5;   // steering
        }
        for (int i = 0; i < m; ++i) { gl[i] = 0.0; gu[i] = 0.0; }  // equalities
        return true;
    }

    bool get_starting_point(Index n, bool init_x, Number* x, bool init_z,
                            Number*, Number*, Index, bool init_lambda,
                            Number*) override {
        // Guess: roll out with zero inputs
        Vec4 s = xinit_;
        for (int k = 0; k <= N_; ++k) {
            for (int i = 0; i < 4; ++i) x[xi(k) + i] = s(i);
            if (k < N_) { x[ui(k)] = 0.0; x[ui(k) + 1] = 0.0; s = m_.step(s, Vec2::Zero()); }
        }
        return true;
    }

    bool eval_f(Index n, const Number* x, bool, Number& f) override {
        f = 0.0;
        for (int k = 0; k < N_; ++k) {
            Vec4 e = X(x, k) - xref_;
            Vec2 u = U(x, k);
            f += 0.5 * e.dot(Q_ * e) + 0.5 * u.dot(R_ * u);
        }
        Vec4 e = X(x, N_) - xref_;
        f += 0.5 * e.dot(Qf_ * e);
        return true;
    }

    bool eval_grad_f(Index n, const Number* x, bool, Number* g) override {
        for (int i = 0; i < n; ++i) g[i] = 0.0;
        for (int k = 0; k < N_; ++k) {
            Vec4 gx = Q_ * (X(x, k) - xref_);
            Vec2 gu = R_ * U(x, k);
            for (int i = 0; i < 4; ++i) g[xi(k) + i] = gx(i);
            for (int i = 0; i < 2; ++i) g[ui(k) + i] = gu(i);
        }
        Vec4 gx = Qf_ * (X(x, N_) - xref_);
        for (int i = 0; i < 4; ++i) g[xi(N_) + i] = gx(i);
        return true;
    }

    bool eval_g(Index n, const Number* x, bool, Index m, Number* g) override {
        Vec4 c0 = X(x, 0) - xinit_;
        for (int i = 0; i < 4; ++i) g[i] = c0(i);
        for (int k = 0; k < N_; ++k) {
            Vec4 c = X(x, k + 1) - m_.step(X(x, k), U(x, k));
            for (int i = 0; i < 4; ++i) g[4 * (k + 1) + i] = c(i);
        }
        return true;
    }

    bool eval_jac_g(Index n, const Number* x, bool, Index m, Index nele,
                    Index* iRow, Index* jCol, Number* values) override {
        Index idx = 0;
        auto put = [&](Index r, Index c, Number v) {
            if (values) values[idx] = v; else { iRow[idx] = r; jCol[idx] = c; }
            ++idx;
        };
        for (int i = 0; i < 4; ++i) put(i, xi(0) + i, 1.0);
        for (int k = 0; k < N_; ++k) {
            Eigen::Matrix<double, 4, 6> J = Eigen::Matrix<double, 4, 6>::Zero();
            if (values) J = jac(X(x, k), U(x, k));
            int r = 4 * (k + 1);
            for (int i = 0; i < 4; ++i) put(r + i, xi(k + 1) + i, 1.0);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) put(r + i, xi(k) + j, -J(i, j));
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j) put(r + i, ui(k) + j, -J(i, 4 + j));
        }
        return true;
    }

    // Not used: we run with limited-memory (quasi-Newton) Hessian
    bool eval_h(Index, const Number*, bool, Number, Index, const Number*, bool,
                Index, Index*, Index*, Number*) override { return false; }

    void finalize_solution(Ipopt::SolverReturn, Index n, const Number* x,
                           const Number*, const Number*, Index, const Number*,
                           const Number*, Number, const Ipopt::IpoptData*,
                           Ipopt::IpoptCalculatedQuantities*) override {
        sol.assign(x, x + n);
    }

private:
    BicycleModel m_; int N_;
    Eigen::Matrix4d Q_; Eigen::Matrix2d R_; Eigen::Matrix4d Qf_;
    Vec4 xinit_, xref_;

    int xi(int k) const { return 4 * k; }
    int ui(int k) const { return 4 * (N_ + 1) + 2 * k; }
    Vec4 X(const Number* x, int k) const { return Eigen::Map<const Vec4>(x + xi(k)); }
    Vec2 U(const Number* x, int k) const { return Eigen::Map<const Vec2>(x + ui(k)); }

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
};

}  // namespace bicycle
