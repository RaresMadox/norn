#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace norn {

using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;

struct Rect {
    int left = 0;
    int top = 0;
    int right = 0;
    int bottom = 0;

    [[nodiscard]] int width() const noexcept { return right - left; }
    [[nodiscard]] int height() const noexcept { return bottom - top; }
    [[nodiscard]] bool empty() const noexcept { return width() <= 0 || height() <= 0; }
};

struct WindowIdentity {
    HWND hwnd = nullptr;
    std::uint32_t processId = 0;
    std::wstring executableName;
};

enum class ForegroundWindowStatus {
    NoForegroundWindow,
    WindowDestroyed,
    ProcessIdUnavailable,
    ProcessInaccessible,
    MissingImageName,
    Minimized,
    UnmonitoredExecutable,
    Eligible,
};

struct ForegroundWindowObservation {
    WindowIdentity identity;
    Rect bounds;
    ForegroundWindowStatus status = ForegroundWindowStatus::NoForegroundWindow;
    bool minimized = false;
    bool eligibleForMonitoring = false;
};

enum class PixelFormat {
    Unknown,
    Bgra8Unorm,
    Rgba8Unorm,
    Rgb8Unorm,
};

struct CapturedFrame {
    WindowIdentity sourceWindow;
    int width = 0;
    int height = 0;
    std::uint32_t rowPitchBytes = 0;
    PixelFormat pixelFormat = PixelFormat::Unknown;
    Rect duplicatedOutputBounds;
    Rect capturedDesktopBounds;
    Rect capturedOutputRelativeBounds;
    std::vector<std::uint8_t> pixels;
    TimePoint capturedAt{};
};

enum class CaptureStatus {
    Ok,
    NotMonitored,
    RateLimited,
    TemporarilyUnavailable,
    AccessLost,
    UnsupportedFormat,
    NotImplemented,
};

struct CaptureResult {
    CaptureStatus status = CaptureStatus::NotImplemented;
    std::optional<CapturedFrame> frame;
};

enum class DifferenceDecision {
    Changed,
    Unchanged,
    InsufficientHistory,
};

struct DifferenceResult {
    DifferenceDecision decision = DifferenceDecision::InsufficientHistory;
    double changeRatio = 0.0;
    bool inferenceRecommended = true;
};

enum class TensorLayout {
    Nchw,
    Nhwc,
};

struct ImageTensor {
    std::vector<float> values;
    std::vector<std::int64_t> shape;
    WindowIdentity sourceWindow;
    TimePoint sourceCapturedAt{};
    int width = 0;
    int height = 0;
    int channels = 0;
    TensorLayout layout = TensorLayout::Nchw;
};

struct ClassificationResult {
    WindowIdentity sourceWindow;
    TimePoint sourceCapturedAt{};
    std::vector<std::wstring> labels;
    std::vector<double> rawOutputValues;
    std::vector<double> scores;
    double explicitContentScore = 0.0;
    double suggestiveContentScore = 0.0;
    bool blockingRecommended = false;
};

enum class RegionLabel {
    Suggestive,
    Explicit,
};

struct NormalizedBoundingBox {
    float xMin = 0.0F;
    float yMin = 0.0F;
    float xMax = 0.0F;
    float yMax = 0.0F;
};

struct DetectedRegion {
    RegionLabel label = RegionLabel::Explicit;
    float confidence = 0.0F;
    NormalizedBoundingBox box;
};

struct RegionDetectionResult {
    WindowIdentity sourceWindow;
    TimePoint sourceCapturedAt{};
    std::vector<DetectedRegion> regions;
};

enum class RegionalFallbackPolicy {
    HideNothing,
    BlockFullWindow,
};

enum class PipelineState {
    IdleForegroundNotMonitored,
    ActiveWaitingForCapture,
    CapturedUnchanged,
    ClassifiedSafe,
    ClassifiedBlocked,
    RecoveringFromCaptureFailure,
};

} // namespace norn
