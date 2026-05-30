#pragma once

#include "norn/AppMonitor.h"
#include "norn/ContentClassifier.h"
#include "norn/DxgiScreenCapturer.h"
#include "norn/FrameDifferencer.h"
#include "norn/ImagePreprocessor.h"
#include "norn/RegionDetection.h"
#include "norn/SelectiveOverlayWindow.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <thread>

namespace norn {

enum class DetectionMode {
    LogOnly,
    ApplyOverlay,
};

enum class SafeResultClearingPolicy {
    ClearOnConfirmedSafe,
};

struct MonitoringControllerConfig {
    AppMonitorConfig appMonitor{};
    std::chrono::milliseconds foregroundPollInterval{100};
    std::chrono::milliseconds captureInterval{1000};
    FrameDifferencerConfig differencer{};
    ImagePreprocessorConfig preprocessor{};
    ContentClassifierConfig classifier{};
    bool selectiveRegionalCensoringEnabled = true;
    bool regionalDetectorPrimary = false;
    bool asyncRegionalDetector = false;
    RegionDetectorConfig regionDetector{};
    RegionalFallbackPolicy regionalFallbackPolicy = RegionalFallbackPolicy::BlockFullWindow;
    DetectionMode detectionMode = DetectionMode::LogOnly;
    int consecutivePositiveRequired = 1;
    bool alwaysRunRegionalDetector = false;
    double explicitImmediateBlockThreshold = 0.95;
    int suggestiveConsecutiveRequired = 1;
    double regionalBoxPaddingPercent = 0.03;
    double regionalMergeIouThreshold = 0.70;
    std::chrono::milliseconds regionalStickyDuration{500};
    bool scrollTrackingEnabled = true;
    int scrollTrackingSampleColumns = 24;
    int scrollTrackingSampleRows = 24;
    int scrollTrackingMaxOffsetRows = 8;
    double scrollTrackingMinConfidence = 0.18;
    SafeResultClearingPolicy safeResultClearingPolicy = SafeResultClearingPolicy::ClearOnConfirmedSafe;
    std::chrono::milliseconds maxRegionalResultAge{1500};
};

struct MonitoringMetrics {
    std::uint64_t foregroundPolls = 0;
    std::uint64_t captureAttempts = 0;
    std::uint64_t capturedFrames = 0;
    std::uint64_t skippedUnchangedFrames = 0;
    std::uint64_t inferenceRequests = 0;
    std::uint64_t blockedResults = 0;
    std::uint64_t safeResults = 0;
    std::uint64_t recoverableFailures = 0;
};

class MonitoringController {
public:
    explicit MonitoringController(MonitoringControllerConfig config);
    ~MonitoringController();

    MonitoringController(const MonitoringController&) = delete;
    MonitoringController& operator=(const MonitoringController&) = delete;
    MonitoringController(MonitoringController&&) = delete;
    MonitoringController& operator=(MonitoringController&&) = delete;

    void start();
    void stop();

    [[nodiscard]] bool shutdownRequested() const noexcept { return shutdownRequested_.load(); }
    [[nodiscard]] PipelineState state() const;
    [[nodiscard]] MonitoringMetrics metrics() const;

private:
    struct RegionalAsyncResult {
        CapturedFrame frame;
        RegionDetectionResult detection;
    };

    enum class PreviousDecision {
        None,
        Safe,
        Blocked,
    };

    void run(std::stop_token stopToken);
    void runRegionalWorker(std::stop_token stopToken);
    void setState(PipelineState state);
    void incrementRecoverableFailure();
    void processOnce();
    void resetTargetState();
    void applyUnchangedFramePolicy(const ForegroundWindowObservation& foreground);
    void applyResult(const ForegroundWindowObservation& foreground, const CapturedFrame& frame, const ClassificationResult& result);
    [[nodiscard]] std::optional<std::vector<Rect>> detectRegionalOverlayRects(const ForegroundWindowObservation& foreground, const CapturedFrame& frame);
    [[nodiscard]] std::optional<std::vector<Rect>> overlayRectsFromRegionalDetection(
        const ForegroundWindowObservation& foreground,
        const CapturedFrame& frame,
        const RegionDetectionResult& detection);
    bool applyRegionalPrimaryResult(const ForegroundWindowObservation& foreground, const CapturedFrame& frame);
    bool applyCompletedRegionalResult(const ForegroundWindowObservation& foreground);
    void enqueueRegionalDetection(CapturedFrame frame);
    bool showOverlayRectsOrSticky(const ForegroundWindowObservation& foreground, std::vector<Rect> overlayRects, bool displayBlocked);
    void logForegroundTransition(const ForegroundWindowObservation& foreground);
    void hideOverlay();
    void preserveBlockedOverlay(const ForegroundWindowObservation& foreground);
    void clearOverlayState();
    void showOrPersistOverlay(const ForegroundWindowObservation& foreground, std::vector<Rect> rectangles);
    void updateScrollTracking(const ForegroundWindowObservation& foreground, const CapturedFrame& frame);
    void resetScrollTracking();

    [[nodiscard]] static bool keyPressedEdge(int virtualKey, bool& previousDown) noexcept;
    [[nodiscard]] static bool sameTarget(const WindowIdentity& left, const WindowIdentity& right) noexcept;
    [[nodiscard]] static bool sameTarget(const ForegroundWindowObservation& observation, const ImageTensor& tensor) noexcept;
    [[nodiscard]] static bool sameTarget(const ForegroundWindowObservation& observation, const ClassificationResult& result) noexcept;
    [[nodiscard]] static bool sameTimestamp(TimePoint left, TimePoint right) noexcept;
    [[nodiscard]] static double rectIntersectionOverUnion(const Rect& left, const Rect& right) noexcept;
    [[nodiscard]] static Rect paddedRect(const Rect& rect, int maxWidth, int maxHeight, double paddingPercent) noexcept;
    [[nodiscard]] static std::vector<Rect> mergeStronglyOverlappingRects(std::vector<Rect> rectangles, double iouThreshold);
    [[nodiscard]] static std::vector<std::uint8_t> sampleLumaGrid(const CapturedFrame& frame, int columns, int rows);
    [[nodiscard]] static int estimateVerticalOffsetRows(
        const std::vector<std::uint8_t>& previous,
        const std::vector<std::uint8_t>& current,
        int columns,
        int rows,
        int maxOffsetRows,
        double minConfidence);
    static void shiftPersistedRects(std::vector<Rect>& rectangles, int deltaY, int maxHeight);

    MonitoringControllerConfig config_;
    AppMonitor appMonitor_;
    SelectiveOverlayWindow overlay_;
    DxgiScreenCapturer capturer_;
    FrameDifferencer differencer_;
    ImagePreprocessor preprocessor_;
    ContentClassifier classifier_;
    RegionDetector regionDetector_;

    std::jthread worker_;
    std::jthread regionalWorker_;
    std::mutex regionalMutex_;
    std::condition_variable_any regionalCv_;
    std::optional<CapturedFrame> pendingRegionalFrame_;
    std::optional<RegionalAsyncResult> completedRegionalResult_;
    mutable std::mutex stateMutex_;
    mutable std::mutex metricsMutex_;
    PipelineState state_ = PipelineState::IdleForegroundNotMonitored;
    MonitoringMetrics metrics_{};
    TimePoint nextCaptureAt_{};
    std::optional<WindowIdentity> activeTarget_;
    PreviousDecision previousDecision_ = PreviousDecision::None;
    int consecutivePositiveCount_ = 0;
    int consecutiveSuggestiveCount_ = 0;
    std::vector<Rect> persistedOverlayRects_;
    std::optional<WindowIdentity> persistedOverlayTarget_;
    TimePoint persistedOverlayCapturedAt_{};
    std::optional<WindowIdentity> scrollTrackingTarget_;
    int scrollTrackingFrameWidth_ = 0;
    int scrollTrackingFrameHeight_ = 0;
    std::vector<std::uint8_t> previousScrollSamples_;
    std::atomic_bool shutdownRequested_ = false;
    bool escapeWasDown_ = false;
    bool lastEligibilityKnown_ = false;
    bool lastEligible_ = false;
    WindowIdentity lastLoggedTarget_{};
};

} // namespace norn
