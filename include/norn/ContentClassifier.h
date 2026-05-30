#pragma once

#include "norn/CoreTypes.h"
#include "norn/ImagePreprocessor.h"

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace norn {

struct BlockingPolicy {
    bool explicitBlockingEnabled = true;
    bool suggestiveBlockingEnabled = true;
    double explicitThreshold = 0.80;
    double suggestiveThreshold = 0.85;
};

struct ModelLabelMapping {
    std::vector<std::wstring> labels = {L"drawings", L"hentai", L"neutral", L"porn", L"sexy"};
    std::vector<std::size_t> safeIndices = {0, 2};
    std::vector<std::size_t> suggestiveIndices = {4};
    std::vector<std::size_t> explicitIndices = {1, 3};
    bool outputIsLogits = false;
};

struct ModelTensorContract {
    std::wstring inputName;
    std::wstring outputName;
    std::vector<std::int64_t> expectedInputShape = {1, 3, 224, 224};
    TensorLayout expectedLayout = TensorLayout::Nchw;
    ImagePreprocessorConfig preprocessing{};
};

struct ContentClassifierConfig {
    std::filesystem::path modelPath;
    ModelTensorContract tensorContract{};
    ModelLabelMapping labelMapping{};
    BlockingPolicy blockingPolicy{};
    int directMlDeviceId = 0;
};

class ContentClassifier {
public:
    ContentClassifier();
    explicit ContentClassifier(ContentClassifierConfig config);
    ~ContentClassifier();

    ContentClassifier(const ContentClassifier&) = delete;
    ContentClassifier& operator=(const ContentClassifier&) = delete;
    ContentClassifier(ContentClassifier&&) noexcept;
    ContentClassifier& operator=(ContentClassifier&&) noexcept;

    bool load(ContentClassifierConfig config) noexcept;
    void unload() noexcept;

    [[nodiscard]] bool loaded() const noexcept;
    [[nodiscard]] const ContentClassifierConfig& config() const noexcept { return config_; }
    [[nodiscard]] ClassificationResult classify(const ImageTensor& tensor) const;

private:
    struct Impl;

    [[nodiscard]] static std::string narrow(std::wstring_view text);
    [[nodiscard]] static std::wstring widen(std::string_view text);
    [[nodiscard]] static std::vector<double> softmax(const float* values, std::size_t count);

    static void logShape(const std::vector<std::int64_t>& shape);
    static void logValues(std::wstring_view label, const std::vector<double>& values);

    [[nodiscard]] bool validateTensor(const ImageTensor& tensor) const;
    [[nodiscard]] std::string resolvedInputName() const;
    [[nodiscard]] std::string resolvedOutputName() const;
    [[nodiscard]] ClassificationResult resultFromScores(
        const ImageTensor& tensor,
        std::vector<double> rawOutputValues,
        std::vector<double> scores) const;

    void logStartupDiagnostics() const;
    void discoverDefaultNames();

    ContentClassifierConfig config_{};
    std::unique_ptr<Impl> impl_;
};

} // namespace norn
