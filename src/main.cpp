#include "norn/MonitoringController.h"
#include "norn/NsfwModelConfig.h"

#include <Windows.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void printUsage()
{
    std::wcerr
        << L"Usage: norn.exe --model <model.onnx> [options]\n"
        << L"Options:\n"
        << L"  --capture-ms <ms>                 Minimum 50; default 1000\n"
        << L"  --foreground-ms <ms>              50..1000; default 100\n"
        << L"  --change-ratio <0..1>             Default 0.08\n"
        << L"  --sample-cols <n>                 Default 32\n"
        << L"  --sample-rows <n>                 Default 18\n"
        << L"  --whitelist <chrome.exe,...>      Override monitored executables\n"
        << L"  --input-name <name>\n"
        << L"  --output-name <name>\n"
        << L"  --logits                          Apply softmax to output logits\n"
        << L"  --explicit-threshold <score>      Default 0.80\n"
        << L"  --suggestive-threshold <score>    Default 0.85\n"
        << L"  --disable-explicit-blocking\n"
        << L"  --disable-suggestive-blocking\n"
        << L"  --consecutive-positive <n>        Default 1\n"
        << L"  --explicit-immediate-threshold <s> Default 0.95\n"
        << L"  --suggestive-consecutive <n>      Default 1\n"
        << L"  --apply-overlay                   Enable blocking overlay; default is LogOnly\n"
        << L"  --region-model <model.onnx>       Optional regional detector for selective boxes\n"
        << L"  --regional-primary                Run regional detector before global classifier\n"
        << L"  --async-regional-detector         Run regional detector on a worker thread\n"
        << L"  --region-input-name <name>\n"
        << L"  --region-output-name <name>\n"
        << L"  --region-output-format <simple-rows|yolov8>\n"
        << L"  --region-input-size <px>          Sets regional detector width and height\n"
        << L"  --region-labels <explicit,...>    Detector class order; values: explicit,suggestive\n"
        << L"  --region-explicit-threshold <s>   Default 0.60\n"
        << L"  --region-suggestive-threshold <s> Default 0.70\n"
        << L"  --region-block-suggestive         Enable suggestive regional boxes\n"
        << L"  --region-nms-iou <s>              Default 0.45\n"
        << L"  --region-box-padding <s>          Fractional padding around boxes; default 0.03\n"
        << L"  --region-merge-iou <s>            Merge boxes at IoU; default 0.70\n"
        << L"  --region-sticky-ms <ms>           Keep last regional boxes after brief detector misses; default 500\n"
        << L"  --disable-scroll-tracking\n"
        << L"  --scroll-tracking-grid <cols>x<rows> Default 24x24\n"
        << L"  --scroll-tracking-max-offset <rows> Default 8\n"
        << L"  --scroll-tracking-confidence <0..1> Default 0.18\n"
        << L"  --max-region-age-ms <ms>          Default 1500\n"
        << L"  --safe-clearing-policy <clear-on-safe>\n"
        << L"  --always-run-regional-detector    Diagnostic: run regional detector even when global classifier is safe\n"
        << L"  --regional-fallback <full-window|hide-nothing>\n"
        << L"  --disable-selective-regions       Use full-window fallback only\n";
}

std::vector<std::wstring> splitCommaList(const std::wstring& value)
{
    std::vector<std::wstring> items;
    std::wstringstream stream(value);
    std::wstring item;
    while (std::getline(stream, item, L',')) {
        if (!item.empty()) {
            items.push_back(item);
        }
    }
    return items;
}

std::vector<norn::RegionLabel> parseRegionLabels(const std::wstring& value)
{
    std::vector<norn::RegionLabel> labels;
    for (const auto& item : splitCommaList(value)) {
        if (item == L"explicit") {
            labels.push_back(norn::RegionLabel::Explicit);
        } else if (item == L"suggestive") {
            labels.push_back(norn::RegionLabel::Suggestive);
        } else {
            throw std::invalid_argument("Unknown region label; expected explicit or suggestive");
        }
    }
    return labels;
}

std::pair<int, int> parseGridSize(const std::wstring& value)
{
    const auto separator = value.find(L'x');
    if (separator == std::wstring::npos) {
        throw std::invalid_argument("Grid size must be formatted as <cols>x<rows>");
    }
    const int columns = static_cast<int>(std::wcstol(value.substr(0, separator).c_str(), nullptr, 10));
    const int rows = static_cast<int>(std::wcstol(value.substr(separator + 1).c_str(), nullptr, 10));
    return {columns, rows};
}

const wchar_t* requireValue(int argc, wchar_t* argv[], int& index)
{
    if (index + 1 >= argc) {
        throw std::invalid_argument("Missing command-line option value");
    }
    ++index;
    return argv[index];
}

} // namespace

int wmain(int argc, wchar_t* argv[])
{
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    norn::MonitoringControllerConfig config{};
    config.preprocessor = norn::defaultNsfwImagePreprocessorConfig();
    norn::applyDefaultNsfwModelContract(config.classifier);
    config.classifier.blockingPolicy.explicitBlockingEnabled = true;
    config.classifier.blockingPolicy.suggestiveBlockingEnabled = true;
    config.classifier.blockingPolicy.explicitThreshold = 0.80;
    config.classifier.blockingPolicy.suggestiveThreshold = 0.85;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::wstring option = argv[i];
            if (option == L"--model") {
                config.classifier.modelPath = std::filesystem::path(requireValue(argc, argv, i));
            } else if (option == L"--capture-ms") {
                config.captureInterval = std::chrono::milliseconds(std::wcstol(requireValue(argc, argv, i), nullptr, 10));
            } else if (option == L"--foreground-ms") {
                config.foregroundPollInterval = std::chrono::milliseconds(std::wcstol(requireValue(argc, argv, i), nullptr, 10));
            } else if (option == L"--change-ratio") {
                config.differencer.changedSampleRatioThreshold = std::wcstod(requireValue(argc, argv, i), nullptr);
            } else if (option == L"--sample-cols") {
                config.differencer.sampleColumns = static_cast<int>(std::wcstol(requireValue(argc, argv, i), nullptr, 10));
            } else if (option == L"--sample-rows") {
                config.differencer.sampleRows = static_cast<int>(std::wcstol(requireValue(argc, argv, i), nullptr, 10));
            } else if (option == L"--whitelist") {
                config.appMonitor.monitoredExecutables = splitCommaList(requireValue(argc, argv, i));
            } else if (option == L"--input-name") {
                config.classifier.tensorContract.inputName = requireValue(argc, argv, i);
            } else if (option == L"--output-name") {
                config.classifier.tensorContract.outputName = requireValue(argc, argv, i);
            } else if (option == L"--logits") {
                config.classifier.labelMapping.outputIsLogits = true;
            } else if (option == L"--explicit-threshold") {
                config.classifier.blockingPolicy.explicitThreshold = std::wcstod(requireValue(argc, argv, i), nullptr);
            } else if (option == L"--suggestive-threshold") {
                config.classifier.blockingPolicy.suggestiveThreshold = std::wcstod(requireValue(argc, argv, i), nullptr);
            } else if (option == L"--disable-explicit-blocking") {
                config.classifier.blockingPolicy.explicitBlockingEnabled = false;
            } else if (option == L"--disable-suggestive-blocking") {
                config.classifier.blockingPolicy.suggestiveBlockingEnabled = false;
            } else if (option == L"--consecutive-positive") {
                config.consecutivePositiveRequired = static_cast<int>(std::wcstol(requireValue(argc, argv, i), nullptr, 10));
            } else if (option == L"--explicit-immediate-threshold") {
                config.explicitImmediateBlockThreshold = std::wcstod(requireValue(argc, argv, i), nullptr);
            } else if (option == L"--suggestive-consecutive") {
                config.suggestiveConsecutiveRequired = static_cast<int>(std::wcstol(requireValue(argc, argv, i), nullptr, 10));
            } else if (option == L"--apply-overlay") {
                config.detectionMode = norn::DetectionMode::ApplyOverlay;
            } else if (option == L"--region-model") {
                config.regionDetector.enabled = true;
                config.regionDetector.modelPath = std::filesystem::path(requireValue(argc, argv, i));
            } else if (option == L"--regional-primary") {
                config.regionalDetectorPrimary = true;
            } else if (option == L"--async-regional-detector") {
                config.asyncRegionalDetector = true;
            } else if (option == L"--region-input-name") {
                config.regionDetector.contract.inputName = requireValue(argc, argv, i);
            } else if (option == L"--region-output-name") {
                config.regionDetector.contract.outputName = requireValue(argc, argv, i);
            } else if (option == L"--region-output-format") {
                const std::wstring value = requireValue(argc, argv, i);
                if (value == L"simple-rows") {
                    config.regionDetector.contract.outputFormat = norn::RegionDetectorOutputFormat::SimpleRows;
                } else if (value == L"yolov8") {
                    config.regionDetector.contract.outputFormat = norn::RegionDetectorOutputFormat::YoloV8Raw;
                } else {
                    throw std::invalid_argument("Unknown regional output format; expected simple-rows or yolov8");
                }
            } else if (option == L"--region-input-size") {
                const int size = static_cast<int>(std::wcstol(requireValue(argc, argv, i), nullptr, 10));
                config.regionDetector.contract.expectedInputShape = {1, 3, size, size};
                config.regionDetector.contract.preprocessing.targetWidth = size;
                config.regionDetector.contract.preprocessing.targetHeight = size;
            } else if (option == L"--region-labels") {
                config.regionDetector.labelByClassIndex = parseRegionLabels(requireValue(argc, argv, i));
            } else if (option == L"--region-explicit-threshold") {
                config.regionDetector.explicitConfidenceThreshold = static_cast<float>(std::wcstod(requireValue(argc, argv, i), nullptr));
            } else if (option == L"--region-suggestive-threshold") {
                config.regionDetector.suggestiveConfidenceThreshold = static_cast<float>(std::wcstod(requireValue(argc, argv, i), nullptr));
            } else if (option == L"--region-block-suggestive") {
                config.regionDetector.blockSuggestiveRegions = true;
            } else if (option == L"--region-nms-iou") {
                config.regionDetector.nmsIouThreshold = static_cast<float>(std::wcstod(requireValue(argc, argv, i), nullptr));
            } else if (option == L"--region-box-padding") {
                config.regionalBoxPaddingPercent = std::wcstod(requireValue(argc, argv, i), nullptr);
            } else if (option == L"--region-merge-iou") {
                config.regionalMergeIouThreshold = std::wcstod(requireValue(argc, argv, i), nullptr);
            } else if (option == L"--region-sticky-ms") {
                config.regionalStickyDuration = std::chrono::milliseconds(std::wcstol(requireValue(argc, argv, i), nullptr, 10));
            } else if (option == L"--disable-scroll-tracking") {
                config.scrollTrackingEnabled = false;
            } else if (option == L"--scroll-tracking-grid") {
                const auto [columns, rows] = parseGridSize(requireValue(argc, argv, i));
                config.scrollTrackingSampleColumns = columns;
                config.scrollTrackingSampleRows = rows;
            } else if (option == L"--scroll-tracking-max-offset") {
                config.scrollTrackingMaxOffsetRows = static_cast<int>(std::wcstol(requireValue(argc, argv, i), nullptr, 10));
            } else if (option == L"--scroll-tracking-confidence") {
                config.scrollTrackingMinConfidence = std::wcstod(requireValue(argc, argv, i), nullptr);
            } else if (option == L"--max-region-age-ms") {
                config.maxRegionalResultAge = std::chrono::milliseconds(std::wcstol(requireValue(argc, argv, i), nullptr, 10));
            } else if (option == L"--safe-clearing-policy") {
                const std::wstring value = requireValue(argc, argv, i);
                if (value != L"clear-on-safe") {
                    throw std::invalid_argument("Unknown safe clearing policy; expected clear-on-safe");
                }
                config.safeResultClearingPolicy = norn::SafeResultClearingPolicy::ClearOnConfirmedSafe;
            } else if (option == L"--always-run-regional-detector") {
                config.alwaysRunRegionalDetector = true;
            } else if (option == L"--regional-fallback") {
                const std::wstring value = requireValue(argc, argv, i);
                if (value == L"full-window") {
                    config.regionalFallbackPolicy = norn::RegionalFallbackPolicy::BlockFullWindow;
                } else if (value == L"hide-nothing") {
                    config.regionalFallbackPolicy = norn::RegionalFallbackPolicy::HideNothing;
                } else {
                    throw std::invalid_argument("Unknown regional fallback; expected full-window or hide-nothing");
                }
            } else if (option == L"--disable-selective-regions") {
                config.selectiveRegionalCensoringEnabled = false;
            } else if (!option.empty() && option[0] != L'-' && config.classifier.modelPath.empty()) {
                config.classifier.modelPath = std::filesystem::path(option);
            } else {
                printUsage();
                return 2;
            }
        }

        if (config.classifier.modelPath.empty()) {
            printUsage();
            return 2;
        }

        config.captureInterval = std::max(config.captureInterval, std::chrono::milliseconds(50));
        config.foregroundPollInterval = std::clamp(
            config.foregroundPollInterval,
            std::chrono::milliseconds(50),
            std::chrono::milliseconds(1000));
        config.consecutivePositiveRequired = std::max(1, config.consecutivePositiveRequired);
        config.suggestiveConsecutiveRequired = std::max(1, config.suggestiveConsecutiveRequired);
        config.explicitImmediateBlockThreshold = std::clamp(config.explicitImmediateBlockThreshold, 0.0, 1.0);
        config.regionalBoxPaddingPercent = std::clamp(config.regionalBoxPaddingPercent, 0.0, 1.0);
        config.regionalMergeIouThreshold = std::clamp(config.regionalMergeIouThreshold, 0.0, 1.0);
        config.regionalStickyDuration = std::max(config.regionalStickyDuration, std::chrono::milliseconds(0));
        config.scrollTrackingSampleColumns = std::clamp(config.scrollTrackingSampleColumns, 4, 128);
        config.scrollTrackingSampleRows = std::clamp(config.scrollTrackingSampleRows, 4, 128);
        config.scrollTrackingMaxOffsetRows = std::clamp(config.scrollTrackingMaxOffsetRows, 1, 64);
        config.scrollTrackingMinConfidence = std::clamp(config.scrollTrackingMinConfidence, 0.0, 1.0);
        config.maxRegionalResultAge = std::max(config.maxRegionalResultAge, std::chrono::milliseconds(1));
        config.regionDetector.contract.preprocessing.targetWidth =
            std::max(1, config.regionDetector.contract.preprocessing.targetWidth);
        config.regionDetector.contract.preprocessing.targetHeight =
            std::max(1, config.regionDetector.contract.preprocessing.targetHeight);
        if (config.regionDetector.contract.expectedInputShape.size() == 4) {
            config.regionDetector.contract.expectedInputShape[2] =
                config.regionDetector.contract.preprocessing.targetHeight;
            config.regionDetector.contract.expectedInputShape[3] =
                config.regionDetector.contract.preprocessing.targetWidth;
        }

        norn::MonitoringController controller(config);
        std::wcout << L"[Policy] DetectionMode="
                   << (config.detectionMode == norn::DetectionMode::ApplyOverlay ? L"ApplyOverlay" : L"LogOnly")
                   << L"\n";
        controller.start();

        std::wcout
            << L"Norn real-inference diagnostic harness running.\n"
            << L"Focus a whitelisted app and change visible content. Escape shuts down.\n";

        while (!controller.shutdownRequested()) {
            Sleep(100);
        }

        controller.stop();
        const auto metrics = controller.metrics();
        std::wcout
            << L"Metrics: polls=" << metrics.foregroundPolls
            << L" captureAttempts=" << metrics.captureAttempts
            << L" capturedFrames=" << metrics.capturedFrames
            << L" skippedUnchanged=" << metrics.skippedUnchangedFrames
            << L" inferenceRequests=" << metrics.inferenceRequests
            << L" blocked=" << metrics.blockedResults
            << L" safe=" << metrics.safeResults
            << L" recoverableFailures=" << metrics.recoverableFailures
            << L"\n";
    } catch (const std::exception& error) {
        std::wcerr << L"Startup failed: " << error.what() << L"\n";
        return 1;
    }

    return 0;
}
