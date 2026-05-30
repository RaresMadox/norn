#pragma once

#include "norn/CoreTypes.h"
#include "norn/ImagePreprocessor.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace norn {

enum class RegionDetectorOutputFormat {
    SimpleRows,
    YoloV8Raw,
};

struct RegionDetectorOutputContract {
    std::wstring inputName;
    std::wstring outputName;
    std::vector<std::int64_t> expectedInputShape = {1, 3, 640, 640};
    TensorLayout expectedLayout = TensorLayout::Nchw;
    ImagePreprocessorConfig preprocessing{
        640,
        640,
        TensorLayout::Nchw,
        {0.0F, 0.0F, 0.0F},
        {1.0F, 1.0F, 1.0F},
    };

    // Generic detector row contract: [xMin, yMin, xMax, yMax, confidence, classIndex].
    // Configure this to match the selected regional detector; do not assume these defaults
    // are correct for an arbitrary model.
    std::size_t valuesPerDetection = 6;
    std::size_t xMinIndex = 0;
    std::size_t yMinIndex = 1;
    std::size_t xMaxIndex = 2;
    std::size_t yMaxIndex = 3;
    std::size_t confidenceIndex = 4;
    std::size_t classIndex = 5;
    bool boxesAreNormalized = true;
    RegionDetectorOutputFormat outputFormat = RegionDetectorOutputFormat::SimpleRows;
};

struct RegionDetectorConfig {
    bool enabled = false;
    std::filesystem::path modelPath;
    RegionDetectorOutputContract contract{};
    std::vector<RegionLabel> labelByClassIndex;
    float explicitConfidenceThreshold = 0.60F;
    float suggestiveConfidenceThreshold = 0.70F;
    bool blockSuggestiveRegions = false;
    float nmsIouThreshold = 0.45F;
    int directMlDeviceId = 0;
};

class RegionDetector {
public:
    RegionDetector();
    explicit RegionDetector(RegionDetectorConfig config);
    ~RegionDetector();

    RegionDetector(const RegionDetector&) = delete;
    RegionDetector& operator=(const RegionDetector&) = delete;
    RegionDetector(RegionDetector&&) noexcept;
    RegionDetector& operator=(RegionDetector&&) noexcept;

    bool load(RegionDetectorConfig config) noexcept;
    void unload() noexcept;

    [[nodiscard]] bool loaded() const noexcept;
    [[nodiscard]] const RegionDetectorConfig& config() const noexcept { return config_; }
    [[nodiscard]] RegionDetectionResult detect(const CapturedFrame& frame) const;

private:
    struct Impl;

    [[nodiscard]] static std::string narrow(std::wstring_view text);
    [[nodiscard]] static std::wstring widen(std::string_view text);
    [[nodiscard]] static float intersectionOverUnion(const NormalizedBoundingBox& left, const NormalizedBoundingBox& right) noexcept;
    [[nodiscard]] static NormalizedBoundingBox clampBox(NormalizedBoundingBox box) noexcept;

    [[nodiscard]] bool validateTensor(const ImageTensor& tensor) const;
    [[nodiscard]] std::string resolvedInputName() const;
    [[nodiscard]] std::string resolvedOutputName() const;
    [[nodiscard]] std::vector<DetectedRegion> applyNms(std::vector<DetectedRegion> regions) const;
    [[nodiscard]] std::optional<DetectedRegion> parseDetectionRow(const float* row, std::size_t count, int frameWidth, int frameHeight) const;
    [[nodiscard]] std::vector<DetectedRegion> parseSimpleRowsOutput(const float* values, std::size_t elementCount, int frameWidth, int frameHeight) const;
    [[nodiscard]] std::vector<DetectedRegion> parseYoloV8RawOutput(const float* values, const std::vector<std::int64_t>& outputShape) const;
    [[nodiscard]] std::optional<DetectedRegion> makeRegionForClass(std::size_t classId, float confidence, NormalizedBoundingBox box) const;

    void discoverDefaultNames();
    void logStartupDiagnostics() const;

    RegionDetectorConfig config_{};
    ImagePreprocessor preprocessor_;
    std::unique_ptr<Impl> impl_;
};

} // namespace norn
