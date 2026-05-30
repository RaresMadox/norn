#include "norn/ImagePreprocessor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace norn {
namespace {

constexpr int Channels = 3;
constexpr int BytesPerPixel = 4;

ImagePreprocessorConfig normalizedConfig(ImagePreprocessorConfig config)
{
    config.targetWidth = std::max(1, config.targetWidth);
    config.targetHeight = std::max(1, config.targetHeight);
    for (auto& value : config.standardDeviation) {
        if (value == 0.0F) {
            value = 1.0F;
        }
    }
    return config;
}

std::int64_t checkedElementCount(const ImagePreprocessorConfig& config)
{
    return static_cast<std::int64_t>(config.targetWidth) *
        static_cast<std::int64_t>(config.targetHeight) *
        Channels;
}

} // namespace

ImagePreprocessor::ImagePreprocessor()
    : config_(normalizedConfig({}))
{
}

ImagePreprocessor::ImagePreprocessor(int targetWidth, int targetHeight)
    : config_(normalizedConfig(ImagePreprocessorConfig{targetWidth, targetHeight}))
{
}

ImagePreprocessor::ImagePreprocessor(ImagePreprocessorConfig config)
    : config_(normalizedConfig(config))
{
}

ImageTensor ImagePreprocessor::preprocess(const CapturedFrame& frame) const
{
    if (!isSupportedFrame(frame)) {
        throw std::invalid_argument("ImagePreprocessor requires a non-empty BGRA or RGBA frame");
    }

    ImageTensor tensor{};
    tensor.width = config_.targetWidth;
    tensor.height = config_.targetHeight;
    tensor.channels = Channels;
    tensor.layout = config_.layout;
    tensor.sourceWindow = frame.sourceWindow;
    tensor.sourceCapturedAt = frame.capturedAt;
    tensor.shape = config_.layout == TensorLayout::Nchw
        ? std::vector<std::int64_t>{1, Channels, config_.targetHeight, config_.targetWidth}
        : std::vector<std::int64_t>{1, config_.targetHeight, config_.targetWidth, Channels};
    tensor.values.assign(static_cast<std::size_t>(checkedElementCount(config_)), 0.0F);

    const float scaleX = frame.width > 1 && config_.targetWidth > 1
        ? static_cast<float>(frame.width - 1) / static_cast<float>(config_.targetWidth - 1)
        : 0.0F;
    const float scaleY = frame.height > 1 && config_.targetHeight > 1
        ? static_cast<float>(frame.height - 1) / static_cast<float>(config_.targetHeight - 1)
        : 0.0F;

    for (int y = 0; y < config_.targetHeight; ++y) {
        const float sourceY = config_.targetHeight > 1 ? static_cast<float>(y) * scaleY : 0.0F;
        for (int x = 0; x < config_.targetWidth; ++x) {
            const float sourceX = config_.targetWidth > 1 ? static_cast<float>(x) * scaleX : 0.0F;
            for (int channel = 0; channel < Channels; ++channel) {
                const float value = sampleNormalizedChannel(frame, sourceX, sourceY, channel);
                const std::size_t index = config_.layout == TensorLayout::Nchw
                    ? static_cast<std::size_t>(channel * config_.targetHeight * config_.targetWidth + y * config_.targetWidth + x)
                    : static_cast<std::size_t>((y * config_.targetWidth + x) * Channels + channel);
                tensor.values[index] = value;
            }
        }
    }

    return tensor;
}

void ImagePreprocessor::setConfig(ImagePreprocessorConfig config)
{
    config_ = normalizedConfig(config);
}

bool ImagePreprocessor::isSupportedFrame(const CapturedFrame& frame) noexcept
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

float ImagePreprocessor::sampleNormalizedChannel(const CapturedFrame& frame, float sourceX, float sourceY, int channel) const
{
    const auto rowPitch = frame.rowPitchBytes != 0
        ? frame.rowPitchBytes
        : static_cast<std::uint32_t>(frame.width * BytesPerPixel);

    const int x0 = std::clamp(static_cast<int>(std::floor(sourceX)), 0, frame.width - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor(sourceY)), 0, frame.height - 1);
    const int x1 = std::min(x0 + 1, frame.width - 1);
    const int y1 = std::min(y0 + 1, frame.height - 1);
    const float tx = sourceX - static_cast<float>(x0);
    const float ty = sourceY - static_cast<float>(y0);

    const auto channelOffset = [format = frame.pixelFormat](int rgbChannel) {
        if (format == PixelFormat::Bgra8Unorm) {
            return rgbChannel == 0 ? 2 : rgbChannel == 1 ? 1 : 0;
        }
        return rgbChannel;
    };

    const int sourceChannel = channelOffset(channel);
    const auto read = [&](int x, int y) {
        const auto offset = static_cast<std::size_t>(y) * rowPitch +
            static_cast<std::size_t>(x) * BytesPerPixel +
            static_cast<std::size_t>(sourceChannel);
        return static_cast<float>(frame.pixels[offset]) / 255.0F;
    };

    const float top = read(x0, y0) * (1.0F - tx) + read(x1, y0) * tx;
    const float bottom = read(x0, y1) * (1.0F - tx) + read(x1, y1) * tx;
    const float value = top * (1.0F - ty) + bottom * ty;
    return (value - config_.mean[static_cast<std::size_t>(channel)]) /
        config_.standardDeviation[static_cast<std::size_t>(channel)];
}

} // namespace norn
