#include "norn/FrameDifferencer.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace norn {
namespace {

constexpr int BytesPerPixel = 4;

std::uint8_t lumaFromPixel(const std::uint8_t* pixel, PixelFormat format) noexcept
{
    std::uint8_t red = 0;
    std::uint8_t green = 0;
    std::uint8_t blue = 0;

    if (format == PixelFormat::Bgra8Unorm) {
        blue = pixel[0];
        green = pixel[1];
        red = pixel[2];
    } else {
        red = pixel[0];
        green = pixel[1];
        blue = pixel[2];
    }

    return static_cast<std::uint8_t>((77 * red + 150 * green + 29 * blue) >> 8);
}

FrameDifferencerConfig normalizedConfig(FrameDifferencerConfig config) noexcept
{
    config.sampleColumns = std::clamp(config.sampleColumns, 4, 128);
    config.sampleRows = std::clamp(config.sampleRows, 4, 128);
    config.changedSampleRatioThreshold = std::clamp(config.changedSampleRatioThreshold, 0.0, 1.0);
    return config;
}

} // namespace

FrameDifferencer::FrameDifferencer(FrameDifferencerConfig config)
    : config_(normalizedConfig(config))
{
}

DifferenceResult FrameDifferencer::evaluate(const CapturedFrame& frame)
{
    if (!isSupportedFrame(frame)) {
        reset();
        return DifferenceResult{DifferenceDecision::InsufficientHistory, 1.0, true};
    }

    const auto currentSignature = signatureFor(frame);
    const auto currentSamples = sampleLumaGrid(frame);
    if (currentSamples.empty()) {
        reset();
        return DifferenceResult{DifferenceDecision::InsufficientHistory, 1.0, true};
    }

    if (!previousSignature_.has_value() ||
        !sameSignature(*previousSignature_, currentSignature) ||
        previousSamples_.size() != currentSamples.size()) {
        previousSignature_ = currentSignature;
        previousSamples_ = currentSamples;
        return DifferenceResult{DifferenceDecision::InsufficientHistory, 1.0, true};
    }

    const auto result = compareSamples(currentSamples);
    previousSignature_ = currentSignature;
    previousSamples_ = currentSamples;
    return result;
}

void FrameDifferencer::reset()
{
    previousSignature_.reset();
    previousSamples_.clear();
}

void FrameDifferencer::setConfig(FrameDifferencerConfig config)
{
    config_ = normalizedConfig(config);
    reset();
}

bool FrameDifferencer::isSupportedFrame(const CapturedFrame& frame) noexcept
{
    const auto rowPitch = frame.rowPitchBytes != 0
        ? frame.rowPitchBytes
        : static_cast<std::uint32_t>(frame.width * BytesPerPixel);

    return frame.width > 0 &&
        frame.height > 0 &&
        rowPitch >= static_cast<std::uint32_t>(frame.width * BytesPerPixel) &&
        frame.pixels.size() >= static_cast<std::size_t>(rowPitch) * frame.height &&
        (frame.pixelFormat == PixelFormat::Bgra8Unorm || frame.pixelFormat == PixelFormat::Rgba8Unorm);
}

FrameDifferencer::FrameSignature FrameDifferencer::signatureFor(const CapturedFrame& frame) noexcept
{
    return FrameSignature{
        frame.sourceWindow.hwnd,
        frame.sourceWindow.processId,
        frame.width,
        frame.height,
        frame.pixelFormat,
    };
}

bool FrameDifferencer::sameSignature(const FrameSignature& left, const FrameSignature& right) noexcept
{
    return left.hwnd == right.hwnd &&
        left.processId == right.processId &&
        left.width == right.width &&
        left.height == right.height &&
        left.pixelFormat == right.pixelFormat;
}

std::vector<std::uint8_t> FrameDifferencer::sampleLumaGrid(const CapturedFrame& frame) const
{
    const auto columns = std::min(config_.sampleColumns, frame.width);
    const auto rows = std::min(config_.sampleRows, frame.height);
    const auto rowPitch = frame.rowPitchBytes != 0
        ? frame.rowPitchBytes
        : static_cast<std::uint32_t>(frame.width * BytesPerPixel);

    std::vector<std::uint8_t> samples;
    samples.reserve(static_cast<std::size_t>(columns) * rows);

    for (int row = 0; row < rows; ++row) {
        const int y = std::min((row * frame.height + frame.height / 2) / rows, frame.height - 1);
        for (int column = 0; column < columns; ++column) {
            const int x = std::min((column * frame.width + frame.width / 2) / columns, frame.width - 1);
            const auto offset = static_cast<std::size_t>(y) * rowPitch + static_cast<std::size_t>(x) * BytesPerPixel;
            samples.push_back(lumaFromPixel(frame.pixels.data() + offset, frame.pixelFormat));
        }
    }

    return samples;
}

DifferenceResult FrameDifferencer::compareSamples(const std::vector<std::uint8_t>& current) const
{
    int changedSamples = 0;
    for (std::size_t i = 0; i < current.size(); ++i) {
        const int delta = std::abs(static_cast<int>(current[i]) - static_cast<int>(previousSamples_[i]));
        if (delta >= config_.perSampleThreshold) {
            ++changedSamples;
        }
    }

    const double changeRatio = current.empty()
        ? 1.0
        : static_cast<double>(changedSamples) / static_cast<double>(current.size());
    const bool changed = changeRatio >= config_.changedSampleRatioThreshold;

    return DifferenceResult{
        changed ? DifferenceDecision::Changed : DifferenceDecision::Unchanged,
        changeRatio,
        changed,
    };
}

} // namespace norn
