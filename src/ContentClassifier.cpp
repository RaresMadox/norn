#include "norn/ContentClassifier.h"

#if defined(NORN_HAS_ONNXRUNTIME)

#include <dml_provider_factory.h>
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace norn {
namespace {

std::size_t maxConfiguredIndex(const ModelLabelMapping& mapping)
{
    std::size_t value = 0;
    for (const auto index : mapping.safeIndices) {
        value = std::max(value, index);
    }
    for (const auto index : mapping.suggestiveIndices) {
        value = std::max(value, index);
    }
    for (const auto index : mapping.explicitIndices) {
        value = std::max(value, index);
    }
    return value;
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

std::wstring layoutName(TensorLayout layout)
{
    return layout == TensorLayout::Nchw ? L"NCHW" : L"NHWC";
}

Ort::Env& environment()
{
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "norn-content-classifier");
    return env;
}

std::wstring elementTypeName(ONNXTensorElementDataType type)
{
    switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        return L"float32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
        return L"uint8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        return L"int64";
    default:
        return L"type#" + std::to_wstring(static_cast<int>(type));
    }
}

} // namespace

struct ContentClassifier::Impl {
    std::unique_ptr<Ort::Session> session;
    std::string discoveredInputName;
    std::string discoveredOutputName;
};

ContentClassifier::ContentClassifier() = default;

ContentClassifier::ContentClassifier(ContentClassifierConfig config)
{
    if (!load(std::move(config))) {
        throw std::runtime_error("Failed to load ONNX content classifier");
    }
}

ContentClassifier::~ContentClassifier() = default;
ContentClassifier::ContentClassifier(ContentClassifier&&) noexcept = default;
ContentClassifier& ContentClassifier::operator=(ContentClassifier&&) noexcept = default;

bool ContentClassifier::loaded() const noexcept
{
    return impl_ != nullptr && impl_->session != nullptr;
}

bool ContentClassifier::load(ContentClassifierConfig config) noexcept
{
    unload();
    config_ = std::move(config);

    std::wcout << L"[Model] Source: onnx-community/nsfw-image-detector-ONNX (derived from LukeJacob2023/nsfw-image-detector)\n";
    std::wcout << L"[Model] License: Apache-2.0 for the source model metadata reviewed on Hugging Face\n";
    std::wcout << L"[Model] Intended task: image classification over drawings,hentai,neutral,porn,sexy\n";
    std::wcout << L"[Model] Path: "
               << (config_.modelPath.empty() ? L"<none>" : config_.modelPath.wstring()) << L"\n";
    std::error_code existsError;
    const bool exists = !config_.modelPath.empty() && std::filesystem::exists(config_.modelPath, existsError);
    std::wcout << L"[Model] Model file exists: " << (exists ? L"yes" : L"no") << L"\n";
    if (!exists) {
        std::wcerr << L"[Classifier] Model not loaded: file is missing or path is empty.\n";
        return false;
    }

    try {
        (void)environment();
        std::wcout << L"[Classifier] ONNX Runtime environment creation succeeded.\n";

        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        options.DisableMemPattern();
        Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(options, config_.directMlDeviceId));
        std::wcout << L"[Classifier] DirectML execution provider configured: deviceId="
                   << config_.directMlDeviceId << L"\n";

        auto impl = std::make_unique<Impl>();
        impl->session = std::make_unique<Ort::Session>(environment(), config_.modelPath.c_str(), options);
        impl_ = std::move(impl);
        std::wcout << L"[Classifier] Inference session created successfully.\n";
        std::wcout << L"[Model] DirectML session ready.\n";

        discoverDefaultNames();
        logStartupDiagnostics();
        return true;
    } catch (const std::exception& error) {
        std::wcerr << L"[Classifier] DirectML session initialization failed: " << error.what() << L"\n";
        unload();
        return false;
    }
}

void ContentClassifier::unload() noexcept
{
    impl_.reset();
}

ClassificationResult ContentClassifier::classify(const ImageTensor& tensor) const
{
    std::wcout << L"[Classifier] Target exe=" << tensor.sourceWindow.executableName
               << L" hwnd=0x" << std::hex << reinterpret_cast<std::uintptr_t>(tensor.sourceWindow.hwnd)
               << std::dec << L" pid=" << tensor.sourceWindow.processId << L"\n";
    std::wcout << L"[Classifier] Tensor shape received: ";
    logShape(tensor.shape);
    std::wcout << L"\n";

    if (!loaded()) {
        std::wcerr << L"[Classifier] Model not loaded: no inference session is available.\n";
        throw std::logic_error("ContentClassifier has no loaded model");
    }
    if (!validateTensor(tensor)) {
        std::wcerr << L"[Classifier] Invalid tensor shape: expected ";
        logShape(config_.tensorContract.expectedInputShape);
        std::wcerr << L", got ";
        logShape(tensor.shape);
        std::wcerr << L"\n";
        throw std::invalid_argument("ImageTensor does not match the configured model input contract");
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
        std::wcerr << L"[Classifier] Inference failed: model did not return a tensor output.\n";
        throw std::runtime_error("ONNX classifier did not return a tensor output");
    }

    const auto outputInfo = outputs[0].GetTensorTypeAndShapeInfo();
    const auto elementCount = outputInfo.GetElementCount();
    const auto* outputValues = outputs[0].GetTensorData<float>();
    if (outputValues == nullptr || elementCount <= maxConfiguredIndex(config_.labelMapping)) {
        std::wcerr << L"[Classifier] Inference failed: output does not contain configured label indices.\n";
        throw std::runtime_error("ONNX classifier output does not contain the configured label indices");
    }

    std::vector<double> raw(outputValues, outputValues + elementCount);
    std::vector<double> probabilities = config_.labelMapping.outputIsLogits
        ? softmax(outputValues, elementCount)
        : raw;

    std::wcout << L"[Classifier] Inference succeeded: outputElements=" << elementCount << L"\n";
    logValues(L"[Classifier] Raw model output values", raw);
    if (config_.labelMapping.outputIsLogits) {
        logValues(L"[Classifier] Post-processed probabilities", probabilities);
    }

    auto result = resultFromScores(tensor, std::move(raw), std::move(probabilities));
    double mappedSafeScore = 0.0;
    for (const auto index : config_.labelMapping.safeIndices) {
        mappedSafeScore = std::max(mappedSafeScore, index < result.scores.size() ? result.scores[index] : 0.0);
    }
    std::wcout << L"[Classifier] Mapped category scores: safe=" << mappedSafeScore
               << L" suggestive=" << result.suggestiveContentScore
               << L" explicit=" << result.explicitContentScore << L"\n";
    std::wcout << L"[Classifier] Final policy decision: "
               << (result.blockingRecommended ? L"BLOCKED" : L"SAFE") << L"\n";
    return result;
}

std::string ContentClassifier::narrow(std::wstring_view text)
{
    std::string result;
    result.reserve(text.size());
    for (wchar_t ch : text) {
        result.push_back(ch <= 0x7f ? static_cast<char>(ch) : '?');
    }
    return result;
}

std::wstring ContentClassifier::widen(std::string_view text)
{
    std::wstring result;
    result.reserve(text.size());
    for (char ch : text) {
        result.push_back(static_cast<unsigned char>(ch));
    }
    return result;
}

std::vector<double> ContentClassifier::softmax(const float* values, std::size_t count)
{
    const float maxValue = *std::max_element(values, values + count);
    std::vector<double> scores(count);
    double sum = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        scores[i] = std::exp(static_cast<double>(values[i] - maxValue));
        sum += scores[i];
    }
    if (sum <= std::numeric_limits<double>::min()) {
        return scores;
    }
    for (auto& score : scores) {
        score /= sum;
    }
    return scores;
}

void ContentClassifier::logShape(const std::vector<std::int64_t>& shape)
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

void ContentClassifier::logValues(std::wstring_view label, const std::vector<double>& values)
{
    std::wcout << label << L"=[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            std::wcout << L",";
        }
        std::wcout << values[i];
    }
    std::wcout << L"]\n";
}

bool ContentClassifier::validateTensor(const ImageTensor& tensor) const
{
    if (tensor.values.empty() || tensor.shape.empty()) {
        return false;
    }
    if (tensor.layout != config_.tensorContract.expectedLayout) {
        return false;
    }
    if (!sameShape(config_.tensorContract.expectedInputShape, tensor.shape)) {
        return false;
    }

    const auto expectedElements = std::accumulate(
        tensor.shape.begin(),
        tensor.shape.end(),
        std::int64_t{1},
        [](std::int64_t left, std::int64_t right) {
            return right > 0 ? left * right : left;
        });

    return expectedElements > 0 &&
        tensor.values.size() == static_cast<std::size_t>(expectedElements) &&
        tensor.sourceWindow.hwnd != nullptr &&
        tensor.sourceWindow.processId != 0;
}

std::string ContentClassifier::resolvedInputName() const
{
    if (!config_.tensorContract.inputName.empty()) {
        return narrow(config_.tensorContract.inputName);
    }
    if (impl_ != nullptr && !impl_->discoveredInputName.empty()) {
        return impl_->discoveredInputName;
    }
    throw std::runtime_error("No ONNX input name configured or discoverable");
}

std::string ContentClassifier::resolvedOutputName() const
{
    if (!config_.tensorContract.outputName.empty()) {
        return narrow(config_.tensorContract.outputName);
    }
    if (impl_ != nullptr && !impl_->discoveredOutputName.empty()) {
        return impl_->discoveredOutputName;
    }
    throw std::runtime_error("No ONNX output name configured or discoverable");
}

ClassificationResult ContentClassifier::resultFromScores(
    const ImageTensor& tensor,
    std::vector<double> rawOutputValues,
    std::vector<double> scores) const
{
    ClassificationResult result{};
    result.sourceWindow = tensor.sourceWindow;
    result.sourceCapturedAt = tensor.sourceCapturedAt;
    result.labels = config_.labelMapping.labels;
    result.rawOutputValues = std::move(rawOutputValues);
    result.scores = std::move(scores);

    const auto scoreAt = [&result](std::size_t index) {
        return index < result.scores.size() ? result.scores[index] : 0.0;
    };
    const auto maxScoreAt = [&scoreAt](const std::vector<std::size_t>& indices) {
        double value = 0.0;
        for (const auto index : indices) {
            value = std::max(value, scoreAt(index));
        }
        return value;
    };

    result.suggestiveContentScore = maxScoreAt(config_.labelMapping.suggestiveIndices);
    result.explicitContentScore = maxScoreAt(config_.labelMapping.explicitIndices);
    result.blockingRecommended =
        (config_.blockingPolicy.explicitBlockingEnabled &&
            result.explicitContentScore >= config_.blockingPolicy.explicitThreshold) ||
        (config_.blockingPolicy.suggestiveBlockingEnabled &&
            result.suggestiveContentScore >= config_.blockingPolicy.suggestiveThreshold);
    return result;
}

void ContentClassifier::discoverDefaultNames()
{
    if (!loaded()) {
        return;
    }

    Ort::AllocatorWithDefaultOptions allocator;
    if (config_.tensorContract.inputName.empty() && impl_->session->GetInputCount() > 0) {
        auto name = impl_->session->GetInputNameAllocated(0, allocator);
        impl_->discoveredInputName = name.get();
    }
    if (config_.tensorContract.outputName.empty() && impl_->session->GetOutputCount() > 0) {
        auto name = impl_->session->GetOutputNameAllocated(0, allocator);
        impl_->discoveredOutputName = name.get();
    }
}

void ContentClassifier::logStartupDiagnostics() const
{
    if (!loaded()) {
        return;
    }

    Ort::AllocatorWithDefaultOptions allocator;

    std::wcout << L"[Model] Input contract: name="
               << (config_.tensorContract.inputName.empty() ? widen(impl_->discoveredInputName) : config_.tensorContract.inputName)
               << L" shape=";
    logShape(config_.tensorContract.expectedInputShape);
    std::wcout << L" layout=" << layoutName(config_.tensorContract.expectedLayout)
               << L" color=RGB\n";

    std::wcout << L"[Classifier] Model input nodes:\n";
    for (std::size_t i = 0; i < impl_->session->GetInputCount(); ++i) {
        auto name = impl_->session->GetInputNameAllocated(i, allocator);
        const auto info = impl_->session->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo();
        std::wcout << L"  input[" << i << L"] name=" << widen(name.get())
                   << L" type=" << elementTypeName(info.GetElementType()) << L" shape=";
        logShape(info.GetShape());
        std::wcout << L"\n";
    }

    std::wcout << L"[Classifier] Model output nodes:\n";
    for (std::size_t i = 0; i < impl_->session->GetOutputCount(); ++i) {
        auto name = impl_->session->GetOutputNameAllocated(i, allocator);
        const auto info = impl_->session->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo();
        std::wcout << L"  output[" << i << L"] name=" << widen(name.get())
                   << L" type=" << elementTypeName(info.GetElementType()) << L" shape=";
        logShape(info.GetShape());
        std::wcout << L"\n";
    }

    std::wcout << L"[Model] Output labels:";
    for (std::size_t i = 0; i < config_.labelMapping.labels.size(); ++i) {
        std::wcout << L" [" << i << L"]=" << config_.labelMapping.labels[i];
    }
    std::wcout << L" safeIndices=[";
    for (const auto index : config_.labelMapping.safeIndices) {
        std::wcout << index << L" ";
    }
    std::wcout << L"] suggestiveIndices=[";
    for (const auto index : config_.labelMapping.suggestiveIndices) {
        std::wcout << index << L" ";
    }
    std::wcout << L"] explicitIndices=[";
    for (const auto index : config_.labelMapping.explicitIndices) {
        std::wcout << index << L" ";
    }
    std::wcout << L"] outputIsLogits=" << (config_.labelMapping.outputIsLogits ? L"yes" : L"no") << L"\n";
    std::wcout << L"[Model] Normalization: mean=["
               << config_.tensorContract.preprocessing.mean[0] << L","
               << config_.tensorContract.preprocessing.mean[1] << L","
               << config_.tensorContract.preprocessing.mean[2] << L"] std=["
               << config_.tensorContract.preprocessing.standardDeviation[0] << L","
               << config_.tensorContract.preprocessing.standardDeviation[1] << L","
               << config_.tensorContract.preprocessing.standardDeviation[2] << L"] layout="
               << layoutName(config_.tensorContract.expectedLayout) << L"\n";
    std::wcout << L"[Model] Active thresholds: explicitEnabled="
               << (config_.blockingPolicy.explicitBlockingEnabled ? L"yes" : L"no")
               << L" explicit>="
               << config_.blockingPolicy.explicitThreshold
               << L" suggestiveEnabled="
               << (config_.blockingPolicy.suggestiveBlockingEnabled ? L"yes" : L"no")
               << L" suggestive>=" << config_.blockingPolicy.suggestiveThreshold << L"\n";
}

} // namespace norn

#else

#include <iostream>
#include <stdexcept>
#include <utility>

namespace norn {

struct ContentClassifier::Impl {
};

ContentClassifier::ContentClassifier() = default;

ContentClassifier::ContentClassifier(ContentClassifierConfig config)
{
    if (!load(std::move(config))) {
        throw std::runtime_error("Failed to load ONNX content classifier");
    }
}

ContentClassifier::~ContentClassifier() = default;
ContentClassifier::ContentClassifier(ContentClassifier&&) noexcept = default;
ContentClassifier& ContentClassifier::operator=(ContentClassifier&&) noexcept = default;

bool ContentClassifier::loaded() const noexcept
{
    return false;
}

bool ContentClassifier::load(ContentClassifierConfig config) noexcept
{
    unload();
    config_ = std::move(config);
    std::wcout << L"[Model] Path: "
               << (config_.modelPath.empty() ? L"<none>" : config_.modelPath.wstring()) << L"\n";
    std::wcerr
        << L"[Classifier] Model not loaded: this binary was built without ONNX Runtime/DirectML support.\n"
        << L"[Classifier] Reconfigure with -DNORN_BUILD_REAL_INFERENCE=ON "
        << L"-DONNXRUNTIME_ROOT=C:\\path\\to\\onnxruntime-win-x64-directml.\n";
    return false;
}

void ContentClassifier::unload() noexcept
{
    impl_.reset();
}

ClassificationResult ContentClassifier::classify(const ImageTensor&) const
{
    std::wcerr << L"[Classifier] Model not loaded: ONNX Runtime support is not compiled into this binary.\n";
    throw std::logic_error("ContentClassifier was built without ONNX Runtime support");
}

std::string ContentClassifier::narrow(std::wstring_view text)
{
    std::string result;
    result.reserve(text.size());
    for (wchar_t ch : text) {
        result.push_back(ch <= 0x7f ? static_cast<char>(ch) : '?');
    }
    return result;
}

std::wstring ContentClassifier::widen(std::string_view text)
{
    std::wstring result;
    result.reserve(text.size());
    for (char ch : text) {
        result.push_back(static_cast<unsigned char>(ch));
    }
    return result;
}

std::vector<double> ContentClassifier::softmax(const float*, std::size_t)
{
    return {};
}

void ContentClassifier::logShape(const std::vector<std::int64_t>&)
{
}

void ContentClassifier::logValues(std::wstring_view, const std::vector<double>&)
{
}

bool ContentClassifier::validateTensor(const ImageTensor&) const
{
    return false;
}

std::string ContentClassifier::resolvedInputName() const
{
    throw std::runtime_error("No ONNX input name available because ONNX Runtime support is not compiled in");
}

std::string ContentClassifier::resolvedOutputName() const
{
    throw std::runtime_error("No ONNX output name available because ONNX Runtime support is not compiled in");
}

ClassificationResult ContentClassifier::resultFromScores(
    const ImageTensor& tensor,
    std::vector<double>,
    std::vector<double>) const
{
    ClassificationResult result{};
    result.sourceWindow = tensor.sourceWindow;
    result.sourceCapturedAt = tensor.sourceCapturedAt;
    result.labels = config_.labelMapping.labels;
    return result;
}

void ContentClassifier::logStartupDiagnostics() const
{
}

void ContentClassifier::discoverDefaultNames()
{
}

} // namespace norn

#endif
