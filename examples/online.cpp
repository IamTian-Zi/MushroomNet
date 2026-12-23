#include "mushroomnet/mushroom_body.hpp"

#include <cmath>
#include <iostream>

int main() {
    using namespace mushroomnet;
    Config config{8, 8, 1, 3, 2};
    config.adaptive_k = false;
    MushroomBody memory(config, Indices{0, 1, 2, 3, 4, 5, 6, 7});
    memory.learn({1, 0, 1, 0, 0, 1, 0, 0}, 0);
    memory.learn({0, 1, 0, 1, 0, 0, 1, 0}, 1);
    const auto scores = memory.predict({1, 0, 1, 0, 0, 0, 1, 0});
    std::cout << "Class scores: " << scores[0] << ", " << scores[1] << '\n';
    return std::abs(scores[0] - 2.0 / 3) < 1e-12 &&
           std::abs(scores[1] - 1.0 / 3) < 1e-12 ? 0 : 1;
}
