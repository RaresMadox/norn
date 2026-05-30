#pragma once

#include "norn/CoreTypes.h"

#include <array>

namespace norn {

struct ImagePreprocessorConfig {
    int targetWidth = 224;
    int targetHeight = 224;
    TensorLayout layout = TensorLayout::Nchw;
    std::array<float, 3> mean = {0.485F, 0.456F, 0.406F};
    std::array<float, 3> standardDeviation = {0.229F, 0.224F, 0.225F};
};

class ImagePreprocessor {
public:
    ImagePreprocessor();
    ImagePreprocessor(int targetWidth, int targetHeight);
    explicit ImagePreprocessor(ImagePreprocessorConfig config);

    [[nodiscard]] ImageTensor preprocess(const CapturedFrame& frame) const;
    [[nodiscard]] const ImagePreprocessorConfig& config() const noexcept { return config_; }
    void setConfig(ImagePreprocessorConfig config);

private:
    [[nodiscard]] static bool isSupportedFrame(const CapturedFrame& frame) noexcept;
    [[nodiscard]] float sampleNormalizedChannel(const CapturedFrame& frame, float sourceX, float sourceY, int channel) const;

    ImagePreprocessorConfig config_{};
};

} // namespace norn
