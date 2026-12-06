#include "../../src/cpp/sheet_normal/normal.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

// Reusing one prepared patch must not retain a previous query's position or
// validity, and replacing the image must replace all gradients and the floor.
int main()
{
    using namespace vcr::sheet_normal;
    std::vector<uint8_t> image(width * width * width);
    CpuWorkspace workspace;
    CpuPatch patch;
    const float centers[][4] = {{48,48,48,1}, {48.25f,47.5f,49,1},
                                {49,48,47,0}, {47,49.25f,48.5f,1}, {48,48,48,1}};
    for (int flat = 0; flat < 2; ++flat) {
        for (int z = 0; z < width; ++z)
            for (int y = 0; y < width; ++y)
                for (int x = 0; x < width; ++x)
                    image[(z * width + y) * width + x] = flat ? 43 :
                        static_cast<uint8_t>(120 + 70 * std::sin(.3 * (x + .5*y + .2*z)));
        workspace.prepare(image.data(), patch);
        for (const auto& center : centers) {
            float prepared[4], direct[4];
            patch.evaluate(center, prepared);
            // cpu() only accepts centers in [48,51); a fresh patch covers the rest.
            CpuWorkspace freshWorkspace;
            CpuPatch fresh;
            freshWorkspace.prepare(image.data(), fresh);
            fresh.evaluate(center, direct);
            if (std::memcmp(prepared, direct, sizeof direct) != 0) {
                std::cerr << "Prepared patch differs from direct evaluation\n";
                return 1;
            }
            // Also verify optimized evaluate() matches the direct per-site contribution() loop.
            if (center[3]) {
                double ref_normal[3]{}, ref_gap = 0;
                bool ref_valid = true;
                for (int pass = 0; pass < 4 && ref_valid; ++pass) {
                    double sums[7]{};
                    for (int i = 0; i < count; ++i)
                        contribution(i, patch.gradients.get() + (pass ? 3 * count : 0),
                                     center, ref_normal, patch.floor, pass != 0, sums);
                    ref_valid = principal(sums, ref_normal, ref_gap);
                }
                float ref_out[4] = {};
                if (ref_valid) {
                    for (int j = 0; j < 3; ++j) ref_out[j] = float(ref_normal[j]);
                    ref_out[3] = float(ref_gap);
                }
                for (int j = 0; j < 4; ++j) {
                    if (std::abs(prepared[j] - ref_out[j]) > 1e-6f) {
                        std::cerr << "Optimized evaluate() drifted from contribution() reference: "
                                  << prepared[j] << " vs " << ref_out[j] << "\n";
                        return 4;
                    }
                }
            }
            if ((flat || !center[3]) && prepared[3] != 0) return 2;
            if (!flat && center[3] && prepared[3] <= 0) return 3;
        }
    }
    // Gate-adjacent low-contrast, near-isotropic eigengap, and far-slab spike stress tests:
    // verify both validity mask agreement and normal/gap parity against unpruned contribution().
    for (int mode = 0; mode < 3; ++mode) {
        for (int z = 0; z < width; ++z)
            for (int y = 0; y < width; ++y)
                for (int x = 0; x < width; ++x) {
                    uint8_t v = 100;
                    if (mode == 0) {
                        // Ultra-low-contrast 1-step sheet (tests low-SNR floor & values[2] gate).
                        v = static_cast<uint8_t>(100 + (std::sin(.25 * (x + .3 * y + .15 * z)) > 0 ? 1 : 0));
                    } else if (mode == 1) {
                        // Near-isotropic 2-axis texture (tests close lambda2 ~= lambda1 near eigengap gate).
                        v = static_cast<uint8_t>(128 + 20 * std::sin(.3 * x) + 19 * std::sin(.3 * y));
                    } else {
                        // Faint central sheet with high-contrast boundary spikes outside |along| > 36.5.
                        v = static_cast<uint8_t>(120 + 2 * std::sin(.3 * x));
                        if (x < 6 || x >= width - 6) v = (x & 1) ? 250 : 5;
                    }
                    image[(z * width + y) * width + x] = v;
                }
        workspace.prepare(image.data(), patch);
        for (const auto& center : centers) {
            if (!center[3]) continue;
            float prepared[4];
            patch.evaluate(center, prepared);
            double ref_normal[3]{}, ref_gap = 0;
            bool ref_valid = true;
            for (int pass = 0; pass < 4 && ref_valid; ++pass) {
                double sums[7]{};
                for (int i = 0; i < count; ++i)
                    contribution(i, patch.gradients.get() + (pass ? 3 * count : 0),
                                 center, ref_normal, patch.floor, pass != 0, sums);
                ref_valid = principal(sums, ref_normal, ref_gap);
            }
            const bool prep_valid = prepared[3] > 0.f;
            if (prep_valid != ref_valid) {
                std::cerr << "Validity mask mismatch on stress mode " << mode << "\n";
                return 5;
            }
            if (ref_valid) {
                const float ref_out[4] = {float(ref_normal[0]), float(ref_normal[1]),
                                          float(ref_normal[2]), float(ref_gap)};
                for (int j = 0; j < 4; ++j) {
                    if (std::abs(prepared[j] - ref_out[j]) > 1e-6f) {
                        std::cerr << "Stress mode " << mode << " drifted: "
                                  << prepared[j] << " vs " << ref_out[j] << "\n";
                        return 6;
                    }
                }
            }
        }
    }
}
