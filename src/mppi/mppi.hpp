#pragma once
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <Eigen/Dense>
#include "bicycle_model.hpp"

namespace bicycle {

struct MPPIOptions {
    int    K          = 2000;   // number of sampled trajectories
    double lambda     = 10.0;   // temperature
    double sigma_a    = 1.0;    // noise std for acceleration
    double sigma_d    = 0.2;    // noise std for steering
    double a_max      = 3.0;    // |a| limit [m/s^2]
    double delta_max  = 0.5;    // |delta| limit [rad]
    double v_neg_pen  = 1000.0; // penalty weight for v < 0
    int    n_iter     = 1;      // MPPI iterations per control call
};

class MPPI {
public:
    MPPI(const BicycleModel& model, int N,
         const Eigen::Matrix4d& Q, const Eigen::Matrix2d& R,
         const Eigen::Matrix4d& Qf, const Vec4& xref,
         const MPPIOptions& opt = MPPIOptions(), unsigned seed = 1)
        : m_(model), N_(N), Q_(Q), R_(R), Qf_(Qf), xref_(xref),
          opt_(opt), rng_(seed), U_(N, Vec2::Zero()) {}

    // One MPC step: improves the sequence, returns the first input,
    // then shifts the sequence forward (warm start).
    Vec2 control(const Vec4& x0) {
        for (int it = 0; it < opt_.n_iter; ++it) update(x0);
        Vec2 u0 = U_[0];
        for (int k = 0; k < N_ - 1; ++k) U_[k] = U_[k + 1];
        U_[N_ - 1] = U_[N_ - 2];
        return u0;
    }

    // Predicted trajectory under the current nominal sequence
    std::vector<Vec4> predict(const Vec4& x0) const {
        std::vector<Vec4> X(N_ + 1);
        X[0] = x0;
        for (int k = 0; k < N_; ++k) X[k + 1] = m_.step(X[k], U_[k]);
        return X;
    }

private:
    BicycleModel m_;
    int N_;
    Eigen::Matrix4d Q_; Eigen::Matrix2d R_; Eigen::Matrix4d Qf_;
    Vec4 xref_;
    MPPIOptions opt_;
    std::mt19937 rng_;
    std::vector<Vec2> U_;

    Vec2 clampU(const Vec2& u) const {
        Vec2 c = u;
        c(0) = std::clamp(c(0), -opt_.a_max, opt_.a_max);
        c(1) = std::clamp(c(1), -opt_.delta_max, opt_.delta_max);
        return c;
    }

    double stageCost(const Vec4& x, const Vec2& u) const {
        Vec4 e = x - xref_;
        double c = 0.5 * e.dot(Q_ * e) + 0.5 * u.dot(R_ * u);
        if (x(3) < 0.0) c += opt_.v_neg_pen * x(3) * x(3);
        return c;
    }

    void update(const Vec4& x0) {
        const int K = opt_.K;
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<std::vector<Vec2>> eps(K, std::vector<Vec2>(N_));
        std::vector<double> S(K, 0.0);

        for (int i = 0; i < K; ++i) {
            Vec4 x = x0;
            double s = 0.0;
            for (int k = 0; k < N_; ++k) {
                Vec2 noise(opt_.sigma_a * nd(rng_), opt_.sigma_d * nd(rng_));
                Vec2 v = clampU(U_[k] + noise);
                eps[i][k] = v - U_[k];      // effective (clamped) perturbation
                s += stageCost(x, v);
                x = m_.step(x, v);
            }
            Vec4 e = x - xref_;
            s += 0.5 * e.dot(Qf_ * e);
            S[i] = s;
        }

        double Smin = *std::min_element(S.begin(), S.end());
        std::vector<double> w(K);
        double eta = 0.0;
        for (int i = 0; i < K; ++i) {
            w[i] = std::exp(-(S[i] - Smin) / opt_.lambda);
            eta += w[i];
        }
        for (int i = 0; i < K; ++i) w[i] /= eta;

        for (int k = 0; k < N_; ++k) {
            Vec2 du = Vec2::Zero();
            for (int i = 0; i < K; ++i) du += w[i] * eps[i][k];
            U_[k] = clampU(U_[k] + du);
        }
    }
};

}  // namespace bicycle
