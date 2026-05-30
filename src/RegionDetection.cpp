#include "norn/RegionDetection.h"

#if defined(NORN_HAS_ONNXRUNTIME)

#include <dml_provider_factory.h>
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace norn {
namespace {

Ort::Env& regionEnvironment()
{
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "norn-region-detector");
    return env;
}

std::wstring labelName(RegionLabel label)
{
    return label == RegionLabel::Explicit ? L"explicit" : L"suggestive";
}

bool sameShape(const std::vector<std::int64_t>& expected, const std::vector<std::int64_t>& actual)
{
    if (expected.size() != actual.size()) {
        return false;
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] >= 0 && expected[i] != actual[i]) {
            return false;
        }
    }
    return true;
}

void logShape(const std::vector<std::int64_t>& shape)
{
    std::wcout << L"[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            std::wcout << L",";
        }
        std::wcout << shape[i];
    }
    std::wcout << L"]";
}

std::wstring outputFormatName(RegionDetectorOutputFormat format)
{
    return format == RegionDetectorOutputFormat::YoloV8Raw ? L"YoloV8Raw" : L"SimpleRows";
}

} // namespace

struct RegionDetector::Impl {
    std::unique_ptr<Ort::Session> session;
    std::string discoveredInputName;
    std::string discoveredOutputName;
};

RegionDetector::RegionDetector() = default;

RegionDetector::RegionDetector(RegionDetectorConfig config)
{
    if (!load(std::move(config))) {
        throw std::runtime_error("Failed to load regional detector");
    }
}

RegionDetector::~RegionDetector() = default;
RegionDetector::RegionDetector(RegionDetector&&) noexcept = default;
RegionDetector& RegionDetector::operator=(RegionDetector&&) noexcept = default;

bool RegionDetector::loaded() const noexcept
{
    return impl_ != nullptr && impl_->session != nullptr;
}

bool RegionDetector::load(RegionDetectorConfig config) noexcept
{
    unload();
    config_ = std::move(config);
    preprocessor_.setConfig(config_.contract.preprocessing);

    if (!config_.enabled) {
        std::wcout << L"[RegionDetector] Disabled; regional detection will not run.\n";
        return false;
    }

    std::wcout << L"[RegionDetector] Model path: "
               << (config_.modelPath.empty() ? L"<none>" : config_.modelPath.wstring()) << L"\n";
    std::wcout << L"[RegionDetector] Contract: outputFormat="
               << outputFormatName(config_.contract.outputFormat)
               << L" boxesNormalized="
               << (config_.contract.boxesAreNormalized ? L"yes" : L"no") << L"\n";

    std::error_code existsError;
    const bool exists = !config_.modelPath.empty() && std::filesystem::exists(config_.modelPath, existsError);
    if (!exists) {
        std::wcerr << L"[RegionDetector] Model not loaded: no regional model file configured or found.\n";
        return false;
    }

    if (config_.labelByClassIndex.empty()) {
        std::wcerr << L"[RegionDetector] Model not loaded: labelByClassIndex is empty. Configure the selected model's real label order.\n";
        return false;
    }

    try {
        (void)regionEnvironment();
        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        options.DisableMemPattern();
        Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(options, config_.directMlDeviceId));

        auto impl = std::make_unique<Impl>();
        impl->session = std::make_unique<Ort::Session>(regionEnvironment(), config_.modelPath.c_str(), options);
        impl_ = std::move(impl);
        discoverDefaultNames();
        logStartupDiagnostics();
        return true;
    } catch (const std::exception& error) {
        std::wcerr << L"[RegionDetector] DirectML session initialization failed: " << error.what() << L"\n";
        unload();
        return false;
    }
}

void RegionDetector::unload() noexcept
{
    impl_.reset();
}

RegionDetectionResult RegionDetector::detect(const CapturedFrame& frame) const
{
    RegionDetectionResult result{};
    result.sourceWindow = frame.sourceWindow;
    result.sourceCapturedAt = frame.capturedAt;

    if (!loaded()) {
        std::wcerr << L"[RegionDetector] Model not loaded: returning no regions.\n";
        return result;
    }

    const auto tensor = preprocessor_.preprocess(frame);
    if (!validateTensor(tensor)) {
        std::wcerr << L"[RegionDetector] Invalid detector tensor shape.\n";
        return result;
    }

    auto memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto inputTensor = Ort::Value::CreateTensor<float>(
        memoryInfo,
        const_cast<float*>(tensor.values.data()),
        tensor.values.size(),
        tensor.shape.data(),
        tensor.shape.size());

    const auto inputName = resolvedInputName();
    const auto outputName = resolvedOutputName();
    const char* inputNames[] = {inputName.c_str()};
    const char* outputNames[] = {outputName.c_str()};

    auto outputs = impl_->session->Run(
        Ort::RunOptions{nullptr},
        inputNames,
        &inputTensor,
        1,
        outputNames,
        1);

    if (outputs.empty() || !outputs[0].IsTensor()) {
        std::wcerr << L"[RegionDetector] Inference failed: model did not return tensor output.\n";
        return result;
    }

    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    const auto outputShape = info.GetShape();
    const auto elementCount = info.GetElementCount();
    const auto* values = outputs[0].GetTensorData<float>();
    if (values == nullptr || elementCount == 0) {
        std::wcerr << L"[RegionDetector] Inference failed: output has too few values.\n";
        return result;
    }

    std::vector<DetectedRegion> regions = config_.contract.outputFormat == RegionDetectorOutputFormat::YoloV8Raw
        ? parseYoloV8RawOutput(values, outputShape)
        : parseSimpleRowsOutput(values, elementCount, frame.width, frame.height);

    result.regions = applyNms(std::move(regions));
    std::wcout << L"[RegionDetector] target=" << frame.sourceWindow.executableName
               << L" detections=" << result.regions.size() << L"\n";
    for (const auto& region : result.regions) {
        std::wcout << L"[RegionDetector] " << labelName(region.label)
                   << L" confidence=" << region.confidence
                   << L" normalizedBox=[" << region.box.xMin << L"," << region.box.yMin
                   << L"," << region.box.xMax << L"," << region.box.yMax << L"]\n";
    }

    return result;
}

std::string RegionDetector::narrow(std::wstring_view text)
{
    std::string result;
    result.reserve(text.size());
    for (wchar_t ch : text) {
        result.push_back(ch <= 0x7f ? static_cast<char>(ch) : '?');
    }
    return result;
}

std::wstring RegionDetector::widen(std::string_view text)
{
    std::wstring result;
    result.reserve(text.size());
    for (char ch : text) {
        result.push_back(static_cast<unsigned char>(ch));
    }
    return result;
}

float RegionDetector::intersectionOverUnion(const NormalizedBoundingBox& left, const NormalizedBoundingBox& right) noexcept
{
    const float x1 = std::max(left.xMin, right.xMin);
    const float y1 = std::max(left.yMin, right.yMin);
    const float x2 = std::min(left.xMax, right.xMax);
    const float y2 = std::min(left.yMax, right.yMax);
    const float intersection = std::max(0.0F, x2 - x1) * std::max(0.0F, y2 - y1);
    const float leftArea = std::max(0.0F, left.xMax - left.xMin) * std::max(0.0F, left.yMax - left.yMin);
    const float rightArea = std::max(0.0F, right.xMax - right.xMin) * std::max(0.0F, right.yMax - right.yMin);
    const float denominator = leftArea + rightArea - intersection;
    return denominator > 0.0F ? intersection / denominator : 0.0F;
}

NormalizedBoundingBox RegionDetector::clampBox(NormalizedBoundingBox box) noexcept
{
    box.xMin = std::clamp(box.xMin, 0.0F, 1.0F);
    box.yMin = std::clamp(box.yMin, 0.0F, 1.0F);
    box.xMax = std::clamp(box.xMax, 0.0F, 1.0F);
    box.yMax = std::clamp(box.yMax, 0.0F, 1.0F);
    return box;
}

bool RegionDetector::validateTensor(const ImageTensor& tensor) const
{
    if (tensor.values.empty() || tensor.layout != config_.contract.expectedLayout) {
        return false;
    }
    if (!sameShape(config_.contract.expectedInputShape, tensor.shape)) {
        return false;
    }

    const auto expectedElements = std::accumulate(
        tensor.shape.begin(),
        tensor.shape.end(),
        std::int64_t{1},
        [](std::int64_t left, std::int64_t right) {
            return right > 0 ? left * right : left;
        });
    return expectedElements > 0 && tensor.values.size() == static_cast<std::size_t>(expectedElements);
}

std::string RegionDetector::resolvedInputName() const
{
    if (!config_.contract.inputName.empty()) {
        return narrow(config_.contract.inputName);
    }
    if (impl_ != nullptr && !impl_->discoveredInputName.empty()) {
        return impl_->discoveredInputName;
    }
    throw std::runtime_error("No regional detector input name configured or discoverable");
}

std::string RegionDetector::resolvedOutputName() const
{
    if (!config_.contract.outputName.empty()) {
        return narrow(config_.contract.outputName);
    }
    if (impl_ != nullptr && !impl_->discoveredOutputName.empty()) {
        return impl_->discoveredOutputName;
    }
    throw std::runtime_error("No regional detector output name configured or discoverable");
}

std::vector<DetectedRegion> RegionDetector::applyNms(std::vector<DetectedRegion> regions) const
{
    std::sort(regions.begin(), regions.end(), [](const DetectedRegion& left, const DetectedRegion& right) {
        return left.confidence > right.confidence;
    });

    std::vector<DetectedRegion> kept;
    for (const auto& region : regions) {
        bool suppress = false;
        for (const auto& existing : kept) {
            if (existing.label == region.label &&
                intersectionOverUnion(existing.box, region.box) >= config_.nmsIouThreshold) {
                suppress = true;
                break;
            }
        }
        if (!suppress) {
            kept.push_back(region);
        }
    }
    return kept;
}

std::optional<DetectedRegion> RegionDetector::parseDetectionRow(const float* row, std::size_t count, int frameWidth, int frameHeight) const
{
    const auto maxIndex = std::max({
        config_.contract.xMinIndex,
        config_.contract.yMinIndex,
        config_.contract.xMaxIndex,
        config_.contract.yMaxIndex,
        config_.contract.confidenceIndex,
        config_.contract.classIndex,
    });
    if (maxIndex >= count) {
        return std::nullopt;
    }

    const auto classId = static_cast<std::size_t>(std::lround(row[config_.contract.classIndex]));
    if (classId >= config_.labelByClassIndex.size()) {
        return std::nullopt;
    }

    NormalizedBoundingBox box{
        row[config_.contract.xMinIndex],
        row[config_.contract.yMinIndex],
        row[config_.contract.xMaxIndex],
        row[config_.contract.yMaxIndex],
    };
    if (!config_.contract.boxesAreNormalized) {
        box.xMin /= static_cast<float>(std::max(1, frameWidth));
        box.xMax /= static_cast<float>(std::max(1, frameWidth));
        box.yMin /= static_cast<float>(std::max(1, frameHeight));
        box.yMax /= static_cast<float>(std::max(1, frameHeight));
    }

    if (box.xMin > box.xMax) {
        std::swap(box.xMin, box.xMax);
    }
    if (box.yMin > box.yMax) {
        std::swap(box.yMin, box.yMax);
    }
    box = clampBox(box);
    if (box.xMax <= box.xMin || box.yMax <= box.yMin) {
        return std::nullopt;
    }

    return makeRegionForClass(classId, row[config_.contract.confidenceIndex], box);
}

std::vector<DetectedRegion> RegionDetector::parseSimpleRowsOutput(
    const float* values,
    std::size_t elementCount,
    int frameWidth,
    int frameHeight) const
{
    std::vector<DetectedRegion> regions;
    if (elementCount < config_.contract.valuesPerDetection) {
        std::wcerr << L"[RegionDetector] Inference failed: output has too few values for SimpleRows.\n";
        return regions;
    }

    const auto rowWidth = config_.contract.valuesPerDetection;
    const auto rows = elementCount / rowWidth;
    std::size_t candidates = 0;
    for (std::size_t row = 0; row < rows; ++row) {
        if (auto parsed = parseDetectionRow(values + row * rowWidth, rowWidth, frameWidth, frameHeight)) {
            ++candidates;
            regions.push_back(*parsed);
        }
    }
    std::wcout << L"[RegionDetector] outputFormat=SimpleRows rows=" << rows
               << L" candidates=" << candidates << L"\n";
    return regions;
}

std::vector<DetectedRegion> RegionDetector::parseYoloV8RawOutput(
    const float* values,
    const std::vector<std::int64_t>& outputShape) const
{
    std::vector<DetectedRegion> regions;
    if (outputShape.size() != 3 || outputShape[0] != 1 || outputShape[1] < 5 || outputShape[2] <= 0) {
        std::wcerr << L"[RegionDetector] Invalid YOLOv8 output shape: ";
        logShape(outputShape);
        std::wcerr << L"\n";
        return regions;
    }

    const auto channels = static_cast<std::size_t>(outputShape[1]);
    const auto anchors = static_cast<std::size_t>(outputShape[2]);
    const auto classCount = channels - 4;
    const auto modelWidth = static_cast<float>(std::max(1, config_.contract.preprocessing.targetWidth));
    const auto modelHeight = static_cast<float>(std::max(1, config_.contract.preprocessing.targetHeight));
    const auto mappedClassCount = std::min(classCount, config_.labelByClassIndex.size());
    std::size_t candidates = 0;

    for (std::size_t anchor = 0; anchor < anchors; ++anchor) {
        std::size_t bestClass = 0;
        float bestConfidence = 0.0F;
        for (std::size_t classIndex = 0; classIndex < mappedClassCount; ++classIndex) {
            const float confidence = values[(4 + classIndex) * anchors + anchor];
            if (confidence > bestConfidence) {
                bestConfidence = confidence;
                bestClass = classIndex;
            }
        }

        const float centerX = values[0 * anchors + anchor];
        const float centerY = values[1 * anchors + anchor];
        const float width = values[2 * anchors + anchor];
        const float height = values[3 * anchors + anchor];
        NormalizedBoundingBox box{
            (centerX - width * 0.5F) / modelWidth,
            (centerY - height * 0.5F) / modelHeight,
            (centerX + width * 0.5F) / modelWidth,
            (centerY + height * 0.5F) / modelHeight,
        };
        box = clampBox(box);
        if (box.xMax <= box.xMin || box.yMax <= box.yMin) {
            continue;
        }

        if (auto region = makeRegionForClass(bestClass, bestConfidence, box)) {
            ++candidates;
            regions.push_back(*region);
        }
    }

    std::wcout << L"[RegionDetector] outputFormat=YoloV8Raw anchors=" << anchors
               << L" classes=" << classCount
               << L" mappedClasses=" << mappedClassCount
               << L" candidates=" << candidates << L"\n";
    return regions;
}

std::optional<DetectedRegion> RegionDetector::makeRegionForClass(
    std::size_t classId,
    float confidence,
    NormalizedBoundingBox box) const
{
    if (classId >= config_.labelByClassIndex.size()) {
        return std::nullopt;
    }

    const RegionLabel label = config_.labelByClassIndex[classId];
    const float threshold = label == RegionLabel::Explicit
        ? config_.explicitConfidenceThreshold
        : config_.suggestiveConfidenceThreshold;
    if (label == RegionLabel::Suggestive && !config_.blockSuggestiveRegions) {
        return std::nullopt;
    }
    if (confidence < threshold) {
        return std::nullopt;
    }
    return DetectedRegion{label, confidence, clampBox(box)};
}

void RegionDetector::discoverDefaultNames()
{
    if (!loaded()) {
        return;
    }

    Ort::AllocatorWithDefaultOptions allocator;
    if (config_.contract.inputName.empty() && impl_->session->GetInputCount() > 0) {
        auto name = impl_->session->GetInputNameAllocated(0, allocator);
        impl_->discoveredInputName = name.get();
    }
    if (config_.contract.outputName.empty() && impl_->session->GetOutputCount() > 0) {
        auto name = impl_->session->GetOutputNameAllocated(0, allocator);
        impl_->discoveredOutputName = name.get();
    }
}

void RegionDetector::logStartupDiagnostics() const
{
    if (!loaded()) {
        return;
    }

    Ort::AllocatorWithDefaultOptions allocator;
    std::wcout << L"[RegionDetector] DirectML session ready.\n";
    std::wcout << L"[RegionDetector] Input contract: name="
               << (config_.contract.inputName.empty() ? widen(impl_->discoveredInputName) : config_.contract.inputName)
               << L" shape=";
    logShape(config_.contract.expectedInputShape);
    std::wcout << L" outputFormat=" << outputFormatName(config_.contract.outputFormat) << L"\n";

    std::wcout << L"[RegionDetector] Model input nodes:\n";
    for (std::size_t i = 0; i < impl_->session->GetInputCount(); ++i) {
        auto name = impl_->session->GetInputNameAllocated(i, allocator);
        const auto info = impl_->session->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo();
        std::wcout << L"  input[" << i << L"] name=" << widen(name.get()) << L" shape=";
        logShape(info.GetShape());
        std::wcout << L"\n";
    }

    std::wcout << L"[RegionDetector] Model output nodes:\n";
    for (std::size_t i = 0; i < impl_->session->GetOutputCount(); ++i) {
        auto name = impl_->session->GetOutputNameAllocated(i, allocator);
        const auto info = impl_->session->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo();
        std::wcout << L"  output[" << i << L"] name=" << widen(name.get()) << L" shape=";
        logShape(info.GetShape());
        std::wcout << L"\n";
    }
}

} // namespace norn

#else

#include <iostream>
#include <stdexcept>
#include <utility>

namespace norn {

struct RegionDetector::Impl {
};

RegionDetector::RegionDetector() = default;
RegionDetector::RegionDetector(RegionDetectorConfig config)
{
    if (!load(std::move(config))) {
        throw std::runtime_error("Failed to load regional detector");
    }
}
RegionDetector::~RegionDetector() = default;
RegionDetector::RegionDetector(RegionDetector&&) noexcept = default;
RegionDetector& RegionDetector::operator=(RegionDetector&&) noexcept = default;

bool RegionDetector::load(RegionDetectorConfig config) noexcept
{
    config_ = std::move(config);
    std::wcerr << L"[RegionDetector] Model not loaded: binary was built without ONNX Runtime support.\n";
    return false;
}

void RegionDetector::unload() noexcept
{
    impl_.reset();
}

bool RegionDetector::loaded() const noexcept
{
    return false;
}

RegionDetectionResult RegionDetector::detect(const CapturedFrame& frame) const
{
    RegionDetectionResult result{};
    result.sourceWindow = frame.sourceWindow;
    result.sourceCapturedAt = frame.capturedAt;
    return result;
}

std::string RegionDetector::narrow(std::wstring_view text)
{
    std::string result;
    for (wchar_t ch : text) {
        result.push_back(ch <= 0x7f ? static_cast<char>(ch) : '?');
    }
    return result;
}

std::wstring RegionDetector::widen(std::string_view text)
{
    std::wstring result;
    for (char ch : text) {
        result.push_back(static_cast<unsigned char>(ch));
    }
    return result;
}

float RegionDetector::intersectionOverUnion(const NormalizedBoundingBox&, const NormalizedBoundingBox&) noexcept
{
    return 0.0F;
}

NormalizedBoundingBox RegionDetector::clampBox(NormalizedBoundingBox box) noexcept
{
    return box;
}

bool RegionDetector::validateTensor(const ImageTensor&) const
{
    return false;
}

std::string RegionDetector::resolvedInputName() const
{
    return {};
}

std::string RegionDetector::resolvedOutputName() const
{
    return {};
}

std::vector<DetectedRegion> RegionDetector::applyNms(std::vector<DetectedRegion> regions) const
{
    return regions;
}

std::optional<DetectedRegion> RegionDetector::parseDetectionRow(const float*, std::size_t, int, int) const
{
    return std::nullopt;
}

std::vector<DetectedRegion> RegionDetector::parseSimpleRowsOutput(const float*, std::size_t, int, int) const
{
    return {};
}

std::vector<DetectedRegion> RegionDetector::parseYoloV8RawOutput(const float*, const std::vector<std::int64_t>&) const
{
    return {};
}

std::optional<DetectedRegion> RegionDetector::makeRegionForClass(std::size_t, float, NormalizedBoundingBox) const
{
    return std::nullopt;
}

void RegionDetector::discoverDefaultNames()
{
}

void RegionDetector::logStartupDiagnostics() const
{
}

} // namespace norn

#endif
