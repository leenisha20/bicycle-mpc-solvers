#include <iostream>
#include "bicycle_model.hpp"

int main() {
    bicycle::BicycleModel model;
    bicycle::Vec4 x(0.0, 0.0, 0.0, 5.0);  // start at origin, heading 0, 5 m/s
    bicycle::Vec2 u(0.0, 0.1);            // no accel, steer 0.1 rad

    for (int k = 0; k < 40; ++k) x = model.step(x, u);

    std::cout << "After 2 s: X=" << x(0) << " Y=" << x(1)
              << " psi=" << x(2) << " v=" << x(3) << std::endl;
}
