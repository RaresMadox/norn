#pragma once

#include "norn/CoreTypes.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace norn {

struct FrameDifferencerConfig {
    int sampleColumns = 32;
    int sampleRows = 18;

    // Per-sample luma delta. Values around 12-24 suppress tiny cursor blink,
    // subpixel antialiasing, and compression noise while still catching real page changes.
    std::uint8_t perSampleThreshold = 18;

    // Fraction of sampled points that must exceed perSampleThreshold.
    // Raising this avoids repeated inference from small animations; lowering it reacts faster
    // to localized changes such as a newly loaded image or a small explicit panel.
    double changedSampleRatioThreshold = 0.08;
};

class FrameDifferencer {
public:
    FrameDifferencer() = default;
    explicit FrameDifferencer(FrameDifferencerConfig config);

    DifferenceResult evaluate(const CapturedFrame& frame);
    void reset();

    [[nodiscard]] const FrameDifferencerConfig& config() const noexcept { return config_; }
    void setConfig(FrameDifferencerConfig config);

private:
    struct FrameSignature {
        HWND hwnd = nullptr;
        std::uint32_t processId = 0;
        int width = 0;
        int height = 0;
        PixelFormat pixelFormat = PixelFormat::Unknown;
    };

    [[nodiscard]] static bool isSupportedFrame(const CapturedFrame& frame) noexcept;
    [[nodiscard]] static FrameSignature signatureFor(const CapturedFrame& frame) noexcept;
    [[nodiscard]] static bool sameSignature(const FrameSignature& left, const FrameSignature& right) noexcept;

    [[nodiscard]] std::vector<std::uint8_t> sampleLumaGrid(const CapturedFrame& frame) const;
    [[nodiscard]] DifferenceResult compareSamples(const std::vector<std::uint8_t>& current) const;

    FrameDifferencerConfig config_{};
    std::optional<FrameSignature> previousSignature_;
    std::vector<std::uint8_t> previousSamples_;
};

} // namespace norn
