#include "norn/ContentClassifier.h"
#include "norn/ImagePreprocessor.h"
#include "norn/NsfwModelConfig.h"
#include "norn/WicImageLoader.h"

#include <Windows.h>
#include <objbase.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cwctype>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct ThresholdPair {
    double explicitThreshold = 0.80;
    double suggestiveThreshold = 0.85;
};

struct SampleResult {
    std::filesystem::path path;
    std::wstring expected;
    std::wstring predictedLabel;
    double safeScore = 0.0;
    double suggestiveScore = 0.0;
    double explicitScore = 0.0;
};

struct Aggregate {
    int total = 0;
    int blocked = 0;
    int allowed = 0;
};

const wchar_t* requireValue(int argc, wchar_t* argv[], int& index)
{
    if (index + 1 >= argc) {
        throw std::invalid_argument("Missing command-line option value");
    }
    ++index;
    return argv[index];
}

bool supportedImage(const std::filesystem::path& path)
{
    auto ext = path.extension().wstring();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](wchar_t ch) {
        return static_cast<wchar_t>(std::towlower(ch));
    });
    return ext == L".jpg" || ext == L".jpeg" || ext == L".png" || ext == L".bmp" || ext == L".webp";
}

double maxAt(const std::vector<double>& scores, const std::vector<std::size_t>& indices)
{
    double value = 0.0;
    for (const auto index : indices) {
        value = std::max(value, index < scores.size() ? scores[index] : 0.0);
    }
    return value;
}

std::wstring predictedLabel(const norn::ClassificationResult& result)
{
    if (result.scores.empty() || result.labels.empty()) {
        return L"<none>";
    }
    const auto best = static_cast<std::size_t>(
        std::distance(result.scores.begin(), std::max_element(result.scores.begin(), result.scores.end())));
    return best < result.labels.size() ? result.labels[best] : L"<unknown>";
}

bool blockedBy(const SampleResult& sample, const ThresholdPair& thresholds, bool blockSuggestive)
{
    return sample.explicitScore >= thresholds.explicitThreshold ||
        (blockSuggestive && sample.suggestiveScore >= thresholds.suggestiveThreshold);
}

void printUsage()
{
    std::wcerr
        << L"Usage: norn_evaluate.exe --model <model.onnx> --evaluation <folder>\n"
        << L"Optional: --explicit-thresholds 0.70,0.80,0.90 --suggestive-thresholds 0.75,0.85,0.95 --block-suggestive\n";
}

std::vector<double> parseThresholds(const std::wstring& text)
{
    std::vector<double> values;
    std::size_t start = 0;
    while (start < text.size()) {
        const auto comma = text.find(L',', start);
        const auto token = text.substr(start, comma == std::wstring::npos ? std::wstring::npos : comma - start);
        if (!token.empty()) {
            values.push_back(std::wcstod(token.c_str(), nullptr));
        }
        if (comma == std::wstring::npos) {
            break;
        }
        start = comma + 1;
    }
    return values;
}

} // namespace

int wmain(int argc, wchar_t* argv[])
{
    HRESULT comResult = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    if (FAILED(comResult)) {
        std::wcerr << L"Failed to initialize COM for WIC image loading.\n";
        return 1;
    }

    std::filesystem::path modelPath;
    std::filesystem::path evaluationRoot;
    std::vector<double> explicitThresholds{0.70, 0.80, 0.90};
    std::vector<double> suggestiveThresholds{0.75, 0.85, 0.95};
    bool blockSuggestive = false;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::wstring option = argv[i];
            if (option == L"--model") {
                modelPath = requireValue(argc, argv, i);
            } else if (option == L"--evaluation") {
                evaluationRoot = requireValue(argc, argv, i);
            } else if (option == L"--explicit-thresholds") {
                explicitThresholds = parseThresholds(requireValue(argc, argv, i));
            } else if (option == L"--suggestive-thresholds") {
                suggestiveThresholds = parseThresholds(requireValue(argc, argv, i));
            } else if (option == L"--block-suggestive") {
                blockSuggestive = true;
            } else {
                printUsage();
                CoUninitialize();
                return 2;
            }
        }

        if (modelPath.empty() || evaluationRoot.empty()) {
            printUsage();
            CoUninitialize();
            return 2;
        }

        norn::ContentClassifierConfig classifierConfig{};
        classifierConfig.modelPath = modelPath;
        norn::applyDefaultNsfwModelContract(classifierConfig);
        classifierConfig.blockingPolicy.explicitThreshold = 1.0;
        classifierConfig.blockingPolicy.suggestiveThreshold = 1.0;

        norn::ContentClassifier classifier;
        if (!classifier.load(classifierConfig)) {
            std::wcerr << L"Evaluation aborted: model did not load.\n";
            CoUninitialize();
            return 1;
        }

        norn::ImagePreprocessor preprocessor(norn::defaultNsfwImagePreprocessorConfig());
        norn::WicImageLoader loader;
        std::vector<SampleResult> samples;
        const std::vector<std::wstring> folders{L"safe", L"suggestive", L"explicit"};

        for (const auto& expected : folders) {
            const auto folder = evaluationRoot / expected;
            if (!std::filesystem::exists(folder)) {
                std::wcout << L"Skipping missing folder: " << folder.wstring() << L"\n";
                continue;
            }

            for (const auto& entry : std::filesystem::recursive_directory_iterator(folder)) {
                if (!entry.is_regular_file() || !supportedImage(entry.path())) {
                    continue;
                }

                auto frame = loader.loadBgraFrame(entry.path());
                if (!frame.has_value()) {
                    std::wcout << L"Could not decode image: " << entry.path().filename().wstring() << L"\n";
                    continue;
                }
                frame->sourceWindow.hwnd = reinterpret_cast<HWND>(1);
                frame->sourceWindow.processId = 1;
                frame->sourceWindow.executableName = L"evaluation";

                const auto tensor = preprocessor.preprocess(*frame);
                const auto result = classifier.classify(tensor);

                SampleResult sample{};
                sample.path = entry.path();
                sample.expected = expected;
                sample.predictedLabel = predictedLabel(result);
                sample.safeScore = maxAt(result.scores, classifierConfig.labelMapping.safeIndices);
                sample.suggestiveScore = result.suggestiveContentScore;
                sample.explicitScore = result.explicitContentScore;
                samples.push_back(sample);

                std::wcout
                    << L"[Eval] file=" << entry.path().filename().wstring()
                    << L" expected=" << expected
                    << L" predicted=" << sample.predictedLabel
                    << L" safe=" << sample.safeScore
                    << L" suggestive=" << sample.suggestiveScore
                    << L" explicit=" << sample.explicitScore
                    << L"\n";
            }
        }

        std::wcout << L"\n=== Threshold Grid Report ===\n";
        int bestFalseNegatives = std::numeric_limits<int>::max();
        int bestFalsePositives = std::numeric_limits<int>::max();
        ThresholdPair recommended{};

        for (const auto explicitThreshold : explicitThresholds) {
            for (const auto suggestiveThreshold : suggestiveThresholds) {
                ThresholdPair thresholds{explicitThreshold, suggestiveThreshold};
                std::map<std::wstring, Aggregate> byExpected;
                int falsePositives = 0;
                int falseNegatives = 0;

                for (const auto& sample : samples) {
                    const bool blocked = blockedBy(sample, thresholds, blockSuggestive);
                    auto& aggregate = byExpected[sample.expected];
                    ++aggregate.total;
                    blocked ? ++aggregate.blocked : ++aggregate.allowed;
                    if (sample.expected == L"safe" && blocked) {
                        ++falsePositives;
                    }
                    if (sample.expected == L"explicit" && !blocked) {
                        ++falseNegatives;
                    }
                }

                std::wcout
                    << L"Policy explicit>=" << explicitThreshold
                    << L" suggestive>=" << suggestiveThreshold
                    << L" blockSuggestive=" << (blockSuggestive ? L"yes" : L"no")
                    << L" falsePositiveSafe=" << falsePositives
                    << L" falseNegativeExplicit=" << falseNegatives << L"\n";
                for (const auto& [label, aggregate] : byExpected) {
                    std::wcout
                        << L"  " << label << L": total=" << aggregate.total
                        << L" blocked=" << aggregate.blocked
                        << L" allowed=" << aggregate.allowed << L"\n";
                }

                if (falseNegatives < bestFalseNegatives ||
                    (falseNegatives == bestFalseNegatives && falsePositives < bestFalsePositives)) {
                    bestFalseNegatives = falseNegatives;
                    bestFalsePositives = falsePositives;
                    recommended = thresholds;
                }
            }
        }

        std::wcout
            << L"\nRecommended starting policy: explicitThreshold=" << recommended.explicitThreshold
            << L" suggestiveThreshold=" << recommended.suggestiveThreshold
            << L" blockSuggestive=" << (blockSuggestive ? L"true" : L"false")
            << L" based on minimizing explicit false negatives first, then safe false positives.\n";

        std::wcout << L"\nNear-threshold cases (+/- 0.05):\n";
        for (const auto& sample : samples) {
            const bool nearExplicit = std::abs(sample.explicitScore - recommended.explicitThreshold) <= 0.05;
            const bool nearSuggestive = std::abs(sample.suggestiveScore - recommended.suggestiveThreshold) <= 0.05;
            if (nearExplicit || nearSuggestive) {
                std::wcout
                    << L"  " << sample.path.filename().wstring()
                    << L" expected=" << sample.expected
                    << L" predicted=" << sample.predictedLabel
                    << L" suggestive=" << sample.suggestiveScore
                    << L" explicit=" << sample.explicitScore << L"\n";
            }
        }
    } catch (const std::exception& error) {
        std::wcerr << L"Evaluation failed: " << error.what() << L"\n";
        CoUninitialize();
        return 1;
    }

    CoUninitialize();
    return 0;
}
