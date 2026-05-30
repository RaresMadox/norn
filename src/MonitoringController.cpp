#include "norn/MonitoringController.h"

#include <Windows.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <utility>

namespace norn {
namespace {

constexpr int BytesPerPixel = 4;

std::wstring targetName(const ForegroundWindowObservation& foreground)
{
    return foreground.identity.executableName.empty() ? L"<unknown>" : foreground.identity.executableName;
}

void logTensorSummary(const ImageTensor& tensor)
{
    auto [minIt, maxIt] = std::minmax_element(tensor.values.begin(), tensor.values.end());
    const float minValue = minIt == tensor.values.end() ? 0.0F : *minIt;
    const float maxValue = maxIt == tensor.values.end() ? 0.0F : *maxIt;

    std::wcout << L"[Preprocessor] Tensor ready: shape=[";
    for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
        if (i != 0) {
            std::wcout << L",";
        }
        std::wcout << tensor.shape[i];
    }
    std::wcout
        << L"] values=" << tensor.values.size()
        << L" range=[" << minValue << L"," << maxValue << L"]\n";
}

std::uint8_t lumaFromPixel(const std::uint8_t* pixel, PixelFormat format) noexcept
{
    std::uint8_t red = 0;
    std::uint8_t green = 0;
    std::uint8_t blue = 0;

    if (format == PixelFormat::Bgra8Unorm) {
        blue = pixel[0];
        green = pixel[1];
        red = pixel[2];
    } else {
        red = pixel[0];
        green = pixel[1];
        blue = pixel[2];
    }

    return static_cast<std::uint8_t>((77 * red + 150 * green + 29 * blue) >> 8);
}

} // namespace

MonitoringController::MonitoringController(MonitoringControllerConfig config)
    : config_(std::move(config))
    , appMonitor_(config_.appMonitor)
    , differencer_(config_.differencer)
    , preprocessor_(config_.preprocessor)
{
    capturer_.setMinimumCaptureInterval(config_.captureInterval);
    if (!classifier_.load(config_.classifier)) {
        std::wcerr << L"[Classifier] Model not loaded: detection is inactive until configuration is fixed.\n";
    }
    if (config_.selectiveRegionalCensoringEnabled && !regionDetector_.load(config_.regionDetector)) {
        std::wcerr << L"[RegionDetector] Regional model not loaded; fallback policy will be used for global blocked frames.\n";
    }
}

MonitoringController::~MonitoringController()
{
    stop();
}

void MonitoringController::start()
{
    if (worker_.joinable()) {
        return;
    }

    nextCaptureAt_ = Clock::now();
    if (config_.asyncRegionalDetector && config_.regionalDetectorPrimary && regionDetector_.loaded()) {
        regionalWorker_ = std::jthread([this](std::stop_token stopToken) {
            runRegionalWorker(std::move(stopToken));
        });
    }
    worker_ = std::jthread([this](std::stop_token stopToken) {
        run(std::move(stopToken));
    });
}

void MonitoringController::stop()
{
    if (worker_.joinable()) {
        worker_.request_stop();
        worker_.join();
    }
    if (regionalWorker_.joinable()) {
        regionalWorker_.request_stop();
        regionalCv_.notify_all();
        regionalWorker_.join();
    }
    overlay_.hide();
    resetTargetState();
    setState(PipelineState::IdleForegroundNotMonitored);
}

PipelineState MonitoringController::state() const
{
    std::scoped_lock lock(stateMutex_);
    return state_;
}

MonitoringMetrics MonitoringController::metrics() const
{
    std::scoped_lock lock(metricsMutex_);
    return metrics_;
}

void MonitoringController::run(std::stop_token stopToken)
{
    std::wcout << L"Controls: Escape=quit.\n";
    while (!stopToken.stop_requested() && !shutdownRequested_.load()) {
        try {
            processOnce();
        } catch (const std::exception& error) {
            std::wcerr << L"[Controller] Pipeline error: " << error.what() << L"\n";
            clearOverlayState();
            differencer_.reset();
            capturer_.resetAfterFailure();
            incrementRecoverableFailure();
            setState(PipelineState::RecoveringFromCaptureFailure);
        }

        std::this_thread::sleep_for(config_.foregroundPollInterval);
    }

    clearOverlayState();
    std::wcout << L"[Controller] Monitoring loop exiting cleanly.\n";
}

void MonitoringController::runRegionalWorker(std::stop_token stopToken)
{
    while (!stopToken.stop_requested()) {
        std::optional<CapturedFrame> frame;
        {
            std::unique_lock lock(regionalMutex_);
            regionalCv_.wait(lock, stopToken, [this] {
                return pendingRegionalFrame_.has_value();
            });
            if (stopToken.stop_requested()) {
                break;
            }
            frame = std::move(pendingRegionalFrame_);
            pendingRegionalFrame_.reset();
        }

        if (!frame.has_value()) {
            continue;
        }

        try {
            auto detection = regionDetector_.detect(*frame);
            std::scoped_lock lock(regionalMutex_);
            completedRegionalResult_ = RegionalAsyncResult{std::move(*frame), std::move(detection)};
        } catch (const std::exception& error) {
            std::wcerr << L"[RegionDetector] Async inference failed: " << error.what() << L"\n";
        }
    }
}

void MonitoringController::setState(PipelineState state)
{
    std::scoped_lock lock(stateMutex_);
    if (state_ != state) {
        std::wcout << L"[Controller] Pipeline state changed: "
                   << static_cast<int>(state_) << L" -> " << static_cast<int>(state) << L"\n";
    }
    state_ = state;
}

void MonitoringController::incrementRecoverableFailure()
{
    std::scoped_lock lock(metricsMutex_);
    ++metrics_.recoverableFailures;
}

void MonitoringController::processOnce()
{
    if (keyPressedEdge(VK_ESCAPE, escapeWasDown_)) {
        shutdownRequested_.store(true);
        std::wcout << L"[Controller] Escape pressed; shutdown requested.\n";
        return;
    }

    {
        std::scoped_lock lock(metricsMutex_);
        ++metrics_.foregroundPolls;
    }

    const auto foreground = appMonitor_.observeForegroundWindow();
    logForegroundTransition(foreground);

    if (!foreground.eligibleForMonitoring) {
        clearOverlayState();
        resetScrollTracking();
        differencer_.reset();
        resetTargetState();
        setState(PipelineState::IdleForegroundNotMonitored);
        return;
    }

    if (!activeTarget_.has_value() || !sameTarget(*activeTarget_, foreground.identity)) {
        clearOverlayState();
        resetScrollTracking();
        differencer_.reset();
        {
            std::scoped_lock lock(regionalMutex_);
            pendingRegionalFrame_.reset();
            completedRegionalResult_.reset();
        }
        activeTarget_ = foreground.identity;
        previousDecision_ = PreviousDecision::None;
        consecutivePositiveCount_ = 0;
        consecutiveSuggestiveCount_ = 0;
        nextCaptureAt_ = Clock::now();
        std::wcout << L"[Controller] Eligible target changed; previous classification state reset.\n";
    }

    if (applyCompletedRegionalResult(foreground)) {
        setState(PipelineState::ClassifiedBlocked);
    }

    const auto now = Clock::now();
    if (now < nextCaptureAt_) {
        preserveBlockedOverlay(foreground);
        setState(PipelineState::ActiveWaitingForCapture);
        return;
    }
    nextCaptureAt_ = now + config_.captureInterval;

    {
        std::scoped_lock lock(metricsMutex_);
        ++metrics_.captureAttempts;
    }

    std::wcout << L"[Capture] Attempt for " << targetName(foreground) << L"\n";
    auto capture = capturer_.captureWindowRegion(foreground);
    if (capture.status == CaptureStatus::RateLimited) {
        setState(PipelineState::ActiveWaitingForCapture);
        return;
    }

    if (capture.status != CaptureStatus::Ok || !capture.frame.has_value()) {
        clearOverlayState();
        resetScrollTracking();
        differencer_.reset();
        capturer_.resetAfterFailure();
        incrementRecoverableFailure();
        setState(PipelineState::RecoveringFromCaptureFailure);
        std::wcout << L"[Capture] Recoverable failure; resources reset.\n";
        return;
    }

    {
        std::scoped_lock lock(metricsMutex_);
        ++metrics_.capturedFrames;
    }

    const auto& frame = *capture.frame;
    std::wcout
        << L"[Capture] Cropped frame: " << frame.width << L"x" << frame.height
        << L" rowPitch=" << frame.rowPitchBytes
        << L" desktopCrop=(" << frame.capturedDesktopBounds.left << L"," << frame.capturedDesktopBounds.top
        << L"," << frame.capturedDesktopBounds.right << L"," << frame.capturedDesktopBounds.bottom << L")\n";

    const auto difference = differencer_.evaluate(frame);
    updateScrollTracking(foreground, frame);
    std::wcout << L"[Differencer] changeRatio=" << difference.changeRatio
               << L" inference=" << (difference.inferenceRecommended ? L"yes" : L"no") << L"\n";
    if (!difference.inferenceRecommended) {
        {
            std::scoped_lock lock(metricsMutex_);
            ++metrics_.skippedUnchangedFrames;
        }
        std::wcout << L"[Differencer] Frame unchanged; preprocessing and inference skipped.\n";
        applyUnchangedFramePolicy(foreground);
        setState(PipelineState::CapturedUnchanged);
        return;
    }

    if (config_.regionalDetectorPrimary && applyRegionalPrimaryResult(foreground, frame)) {
        return;
    }

    const auto tensor = preprocessor_.preprocess(frame);
    if (!sameTarget(foreground, tensor)) {
        clearOverlayState();
        resetScrollTracking();
        resetTargetState();
        setState(PipelineState::IdleForegroundNotMonitored);
        return;
    }
    logTensorSummary(tensor);

    if (!classifier_.loaded()) {
        std::wcerr << L"[Classifier] Model not loaded: changed frame cannot be classified. Overlay action: HIDE\n";
        clearOverlayState();
        setState(PipelineState::ClassifiedSafe);
        return;
    }

    {
        std::scoped_lock lock(metricsMutex_);
        ++metrics_.inferenceRequests;
    }

    try {
        const auto result = classifier_.classify(tensor);
        const auto current = appMonitor_.observeForegroundWindow();
        if (!current.eligibleForMonitoring ||
            !sameTarget(current, result) ||
            !sameTarget(foreground.identity, current.identity) ||
            !sameTimestamp(result.sourceCapturedAt, frame.capturedAt)) {
            clearOverlayState();
            resetScrollTracking();
            resetTargetState();
            setState(PipelineState::IdleForegroundNotMonitored);
            std::wcout << L"[Controller] Stale classification ignored. Overlay action: HIDE\n";
            return;
        }
        applyResult(current, frame, result);
    } catch (const std::exception& error) {
        std::wcerr << L"[Classifier] Inference failed: " << error.what() << L". Overlay action: HIDE\n";
        clearOverlayState();
        previousDecision_ = PreviousDecision::Safe;
        setState(PipelineState::ClassifiedSafe);
    }
}

void MonitoringController::resetTargetState()
{
    {
        std::scoped_lock lock(regionalMutex_);
        pendingRegionalFrame_.reset();
        completedRegionalResult_.reset();
    }
    activeTarget_.reset();
    previousDecision_ = PreviousDecision::None;
    consecutivePositiveCount_ = 0;
    consecutiveSuggestiveCount_ = 0;
    clearOverlayState();
    resetScrollTracking();
}

void MonitoringController::applyUnchangedFramePolicy(const ForegroundWindowObservation& foreground)
{
    if (previousDecision_ == PreviousDecision::Blocked) {
        preserveBlockedOverlay(foreground);
        std::wcout << L"[Overlay] Unchanged blocked frame: "
                   << (config_.detectionMode == DetectionMode::ApplyOverlay ? L"SHOW" : L"HIDE (LogOnly; would SHOW)")
                   << L"\n";
        return;
    }

    clearOverlayState();
    std::wcout << L"[Overlay] Unchanged safe/unknown frame: HIDE\n";
}

std::optional<std::vector<Rect>> MonitoringController::detectRegionalOverlayRects(
    const ForegroundWindowObservation& foreground,
    const CapturedFrame& frame)
{
    if (config_.selectiveRegionalCensoringEnabled && regionDetector_.loaded()) {
        const auto detection = regionDetector_.detect(frame);
        return overlayRectsFromRegionalDetection(foreground, frame, detection);
    } else if (config_.selectiveRegionalCensoringEnabled) {
        std::wcout << L"[RegionDetector] Not loaded; applying fallback policy.\n";
    }

    return std::vector<Rect>{};
}

std::optional<std::vector<Rect>> MonitoringController::overlayRectsFromRegionalDetection(
    const ForegroundWindowObservation& foreground,
    const CapturedFrame& frame,
    const RegionDetectionResult& detection)
{
    const auto current = appMonitor_.observeForegroundWindow();
    const auto age = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - detection.sourceCapturedAt);
    if (!current.eligibleForMonitoring ||
        !sameTarget(current.identity, detection.sourceWindow) ||
        !sameTarget(foreground.identity, current.identity) ||
        !sameTimestamp(detection.sourceCapturedAt, frame.capturedAt) ||
        age > config_.maxRegionalResultAge) {
        clearOverlayState();
        resetScrollTracking();
        resetTargetState();
        setState(PipelineState::IdleForegroundNotMonitored);
        std::wcout << L"[Controller] Stale regional detections ignored. Overlay action: HIDE\n";
        return std::nullopt;
    }

    std::vector<DetectedRegion> gatedRegions;
    gatedRegions.reserve(detection.regions.size());
    for (const auto& region : detection.regions) {
        if (region.label == RegionLabel::Explicit &&
            region.confidence >= static_cast<float>(config_.explicitImmediateBlockThreshold)) {
            gatedRegions.push_back(region);
        } else if (region.label == RegionLabel::Suggestive &&
            consecutiveSuggestiveCount_ >= std::max(1, config_.suggestiveConsecutiveRequired)) {
            gatedRegions.push_back(region);
        } else if (region.label == RegionLabel::Explicit) {
            gatedRegions.push_back(region);
        }
    }
    auto overlayRects = regionPixelRectsForOverlay(frame, current.bounds, gatedRegions);
    for (auto& rect : overlayRects) {
        rect = paddedRect(rect, current.bounds.width(), current.bounds.height(), config_.regionalBoxPaddingPercent);
    }
    overlayRects = mergeStronglyOverlappingRects(std::move(overlayRects), config_.regionalMergeIouThreshold);
    return overlayRects;
}

bool MonitoringController::applyRegionalPrimaryResult(const ForegroundWindowObservation& foreground, const CapturedFrame& frame)
{
    if (!config_.selectiveRegionalCensoringEnabled || !regionDetector_.loaded()) {
        return false;
    }

    if (config_.asyncRegionalDetector) {
        enqueueRegionalDetection(frame);
        if (showOverlayRectsOrSticky(foreground, {}, true)) {
            previousDecision_ = PreviousDecision::Blocked;
            activeTarget_ = foreground.identity;
            setState(PipelineState::ClassifiedBlocked);
            std::wcout << L"[Policy] result=REGIONAL_ASYNC_PENDING reason=sticky-protect\n";
            std::wcout << L"[Overlay] action=SHOW\n";
            return true;
        }
        return false;
    }

    previousDecision_ = PreviousDecision::Blocked;
    activeTarget_ = foreground.identity;
    ++consecutivePositiveCount_;
    consecutiveSuggestiveCount_ = 0;

    auto overlayRects = detectRegionalOverlayRects(foreground, frame);
    if (!overlayRects.has_value()) {
        return true;
    }

    if (!overlayRects->empty()) {
        {
            std::scoped_lock lock(metricsMutex_);
            ++metrics_.blockedResults;
        }
        setState(PipelineState::ClassifiedBlocked);
        const bool displayed = showOverlayRectsOrSticky(foreground, std::move(*overlayRects), true);
        std::wcout << L"[Policy] result=REGIONAL_BLOCKED reason=regional-primary\n";
        std::wcout << L"[Overlay] action=" << (displayed ? L"SHOW" : L"HIDE") << L"\n";
        return true;
    }

    if (showOverlayRectsOrSticky(foreground, std::move(*overlayRects), true)) {
        setState(PipelineState::ClassifiedBlocked);
        std::wcout << L"[Policy] result=REGIONAL_STICKY reason=regional-primary-empty\n";
        std::wcout << L"[Overlay] action=SHOW\n";
        return true;
    }

    std::wcout << L"[Policy] result=REGIONAL_EMPTY reason=regional-primary-continue-global\n";
    return false;
}

bool MonitoringController::applyCompletedRegionalResult(const ForegroundWindowObservation& foreground)
{
    std::optional<RegionalAsyncResult> completed;
    {
        std::scoped_lock lock(regionalMutex_);
        if (!completedRegionalResult_.has_value()) {
            return false;
        }
        completed = std::move(completedRegionalResult_);
        completedRegionalResult_.reset();
    }

    if (!completed.has_value()) {
        return false;
    }

    auto overlayRects = overlayRectsFromRegionalDetection(foreground, completed->frame, completed->detection);
    if (!overlayRects.has_value()) {
        return true;
    }
    if (overlayRects->empty()) {
        return showOverlayRectsOrSticky(foreground, std::move(*overlayRects), true);
    }

    {
        std::scoped_lock lock(metricsMutex_);
        ++metrics_.blockedResults;
    }
    previousDecision_ = PreviousDecision::Blocked;
    activeTarget_ = foreground.identity;
    const bool displayed = showOverlayRectsOrSticky(foreground, std::move(*overlayRects), true);
    std::wcout << L"[Policy] result=REGIONAL_ASYNC_BLOCKED reason=completed-worker\n";
    std::wcout << L"[Overlay] action=" << (displayed ? L"SHOW" : L"HIDE") << L"\n";
    return displayed;
}

void MonitoringController::enqueueRegionalDetection(CapturedFrame frame)
{
    std::scoped_lock lock(regionalMutex_);
    pendingRegionalFrame_ = std::move(frame);
    regionalCv_.notify_one();
}

bool MonitoringController::showOverlayRectsOrSticky(
    const ForegroundWindowObservation& foreground,
    std::vector<Rect> overlayRects,
    bool displayBlocked)
{
    const auto now = Clock::now();
    const bool canReuseStickyRects =
        persistedOverlayTarget_.has_value() &&
        sameTarget(*persistedOverlayTarget_, foreground.identity) &&
        !persistedOverlayRects_.empty() &&
        std::chrono::duration_cast<std::chrono::milliseconds>(now - persistedOverlayCapturedAt_) <= config_.regionalStickyDuration;

    if (overlayRects.empty() && canReuseStickyRects) {
        overlayRects = persistedOverlayRects_;
        std::wcout << L"[Overlay] no fresh regional boxes; reusing sticky rectangles for "
                   << config_.regionalStickyDuration.count() << L"ms\n";
    }

    if (overlayRects.empty() && config_.regionalFallbackPolicy == RegionalFallbackPolicy::BlockFullWindow) {
        RECT native{};
        if (GetWindowRect(foreground.identity.hwnd, &native)) {
            const int width = native.right - native.left;
            const int height = native.bottom - native.top;
            if (width > 0 && height > 0) {
                overlayRects.push_back(Rect{0, 0, width, height});
                std::wcout << L"[Overlay] no regional boxes; fallback=BlockFullWindow\n";
            }
        }
    } else if (overlayRects.empty()) {
        std::wcout << L"[Overlay] no regional boxes; fallback=HideNothing\n";
    }

    if (displayBlocked && config_.detectionMode == DetectionMode::ApplyOverlay && !overlayRects.empty()) {
        showOrPersistOverlay(foreground, std::move(overlayRects));
        return true;
    }
    if (displayBlocked && config_.detectionMode == DetectionMode::ApplyOverlay && canReuseStickyRects) {
        overlay_.showRectangles(foreground, persistedOverlayRects_);
        return true;
    }

    clearOverlayState();
    return false;
}

void MonitoringController::applyResult(const ForegroundWindowObservation& foreground, const CapturedFrame& frame, const ClassificationResult& result)
{
    if (!sameTarget(foreground, result) || !sameTimestamp(result.sourceCapturedAt, frame.capturedAt)) {
        clearOverlayState();
        resetTargetState();
        setState(PipelineState::IdleForegroundNotMonitored);
        std::wcout << L"[Controller] Stale classification ignored. Overlay action: HIDE\n";
        return;
    }

    if (result.blockingRecommended || config_.alwaysRunRegionalDetector) {
        ++consecutivePositiveCount_;
        const bool explicitImmediate =
            result.explicitContentScore >= config_.explicitImmediateBlockThreshold;
        const bool suggestiveDominant =
            result.suggestiveContentScore >= config_.classifier.blockingPolicy.suggestiveThreshold &&
            result.explicitContentScore < config_.classifier.blockingPolicy.explicitThreshold;
        if (suggestiveDominant) {
            ++consecutiveSuggestiveCount_;
        } else {
            consecutiveSuggestiveCount_ = 0;
        }
        const bool suggestiveReady =
            !suggestiveDominant ||
            consecutiveSuggestiveCount_ >= std::max(1, config_.suggestiveConsecutiveRequired);
        const bool displayBlocked =
            config_.alwaysRunRegionalDetector ||
            explicitImmediate ||
            (suggestiveReady && consecutivePositiveCount_ >= std::max(1, config_.consecutivePositiveRequired));
        previousDecision_ = PreviousDecision::Blocked;
        activeTarget_ = foreground.identity;
        {
            std::scoped_lock lock(metricsMutex_);
            ++metrics_.blockedResults;
        }
        setState(PipelineState::ClassifiedBlocked);
        std::wcout << L"[Policy] result="
                   << (result.blockingRecommended ? L"BLOCKED" : L"SAFE+REGIONAL_DIAGNOSTIC")
                   << L" reason=threshold explicit="
                   << result.explicitContentScore << L" suggestive=" << result.suggestiveContentScore
                   << L" consecutive=" << consecutivePositiveCount_ << L"/"
                   << std::max(1, config_.consecutivePositiveRequired)
                   << L" suggestiveConsecutive=" << consecutiveSuggestiveCount_ << L"/"
                   << std::max(1, config_.suggestiveConsecutiveRequired)
                   << L" explicitImmediate=" << (explicitImmediate ? L"yes" : L"no") << L"\n";

        auto overlayRects = detectRegionalOverlayRects(foreground, frame);
        if (!overlayRects.has_value()) {
            return;
        }
        const bool displayed = showOverlayRectsOrSticky(foreground, std::move(*overlayRects), displayBlocked);

        std::wcout << L"[Overlay] action="
                   << (displayed ? L"SHOW" : L"HIDE")
                   << (config_.detectionMode == DetectionMode::LogOnly ? L" (LogOnly; would SHOW after consecutive requirement)" : L"")
                   << L"\n";
        return;
    }

    const auto safeNow = Clock::now();
    const bool keepStickySafeOverlay =
        persistedOverlayTarget_.has_value() &&
        sameTarget(*persistedOverlayTarget_, foreground.identity) &&
        !persistedOverlayRects_.empty() &&
        std::chrono::duration_cast<std::chrono::milliseconds>(safeNow - persistedOverlayCapturedAt_) <= config_.regionalStickyDuration;
    if (keepStickySafeOverlay && config_.detectionMode == DetectionMode::ApplyOverlay) {
        overlay_.showRectangles(foreground, persistedOverlayRects_);
        std::wcout << L"[Overlay] safe result pending sticky expiration; preserving rectangles for "
                   << config_.regionalStickyDuration.count() << L"ms\n";
    } else if (config_.safeResultClearingPolicy == SafeResultClearingPolicy::ClearOnConfirmedSafe) {
        clearOverlayState();
    }
    consecutivePositiveCount_ = 0;
    consecutiveSuggestiveCount_ = 0;
    previousDecision_ = PreviousDecision::Safe;
    activeTarget_ = foreground.identity;
    {
        std::scoped_lock lock(metricsMutex_);
        ++metrics_.safeResults;
    }
    setState(PipelineState::ClassifiedSafe);
    std::wcout << L"[Policy] result=SAFE reason=below-threshold explicit="
               << result.explicitContentScore << L" suggestive=" << result.suggestiveContentScore << L"\n";
    std::wcout << L"[Overlay] action=" << (keepStickySafeOverlay ? L"SHOW (sticky-safe)" : L"HIDE") << L"\n";
}

void MonitoringController::hideOverlay()
{
    clearOverlayState();
}

void MonitoringController::preserveBlockedOverlay(const ForegroundWindowObservation& foreground)
{
    if (previousDecision_ != PreviousDecision::Blocked ||
        !persistedOverlayTarget_.has_value() ||
        !sameTarget(*persistedOverlayTarget_, foreground.identity) ||
        persistedOverlayRects_.empty()) {
        clearOverlayState();
        return;
    }

    if (config_.detectionMode == DetectionMode::ApplyOverlay) {
        if (!overlay_.visible()) {
            overlay_.showRectangles(foreground, persistedOverlayRects_);
        } else {
            overlay_.updateToTarget(foreground.identity.hwnd);
        }
    } else {
        overlay_.hide();
    }
}

void MonitoringController::clearOverlayState()
{
    persistedOverlayRects_.clear();
    persistedOverlayTarget_.reset();
    persistedOverlayCapturedAt_ = {};
    overlay_.hide();
}

void MonitoringController::resetScrollTracking()
{
    scrollTrackingTarget_.reset();
    scrollTrackingFrameWidth_ = 0;
    scrollTrackingFrameHeight_ = 0;
    previousScrollSamples_.clear();
}

void MonitoringController::updateScrollTracking(const ForegroundWindowObservation& foreground, const CapturedFrame& frame)
{
    if (!config_.scrollTrackingEnabled ||
        !persistedOverlayTarget_.has_value() ||
        !sameTarget(*persistedOverlayTarget_, foreground.identity) ||
        persistedOverlayRects_.empty()) {
        previousScrollSamples_ = sampleLumaGrid(
            frame,
            config_.scrollTrackingSampleColumns,
            config_.scrollTrackingSampleRows);
        scrollTrackingTarget_ = foreground.identity;
        scrollTrackingFrameWidth_ = frame.width;
        scrollTrackingFrameHeight_ = frame.height;
        return;
    }

    const auto currentSamples = sampleLumaGrid(
        frame,
        config_.scrollTrackingSampleColumns,
        config_.scrollTrackingSampleRows);
    const int columns = std::min(std::max(4, config_.scrollTrackingSampleColumns), frame.width);
    const int rows = std::min(std::max(4, config_.scrollTrackingSampleRows), frame.height);
    if (!scrollTrackingTarget_.has_value() ||
        !sameTarget(*scrollTrackingTarget_, foreground.identity) ||
        scrollTrackingFrameWidth_ != frame.width ||
        scrollTrackingFrameHeight_ != frame.height ||
        previousScrollSamples_.size() != currentSamples.size()) {
        previousScrollSamples_ = currentSamples;
        scrollTrackingTarget_ = foreground.identity;
        scrollTrackingFrameWidth_ = frame.width;
        scrollTrackingFrameHeight_ = frame.height;
        return;
    }

    const int offsetRows = estimateVerticalOffsetRows(
        previousScrollSamples_,
        currentSamples,
        columns,
        rows,
        config_.scrollTrackingMaxOffsetRows,
        config_.scrollTrackingMinConfidence);
    if (offsetRows != 0) {
        const int deltaY = static_cast<int>(std::lround(
            static_cast<double>(offsetRows) * static_cast<double>(std::max(1, frame.height)) /
            static_cast<double>(std::max(1, rows))));
        shiftPersistedRects(persistedOverlayRects_, deltaY, frame.height);
        if (!persistedOverlayRects_.empty() && config_.detectionMode == DetectionMode::ApplyOverlay) {
            overlay_.showRectangles(foreground, persistedOverlayRects_);
            std::wcout << L"[Overlay] scroll-tracked sticky rectangles deltaY=" << deltaY << L"\n";
        }
    }

    previousScrollSamples_ = currentSamples;
    scrollTrackingTarget_ = foreground.identity;
    scrollTrackingFrameWidth_ = frame.width;
    scrollTrackingFrameHeight_ = frame.height;
}

void MonitoringController::showOrPersistOverlay(const ForegroundWindowObservation& foreground, std::vector<Rect> rectangles)
{
    persistedOverlayRects_ = rectangles;
    persistedOverlayTarget_ = foreground.identity;
    persistedOverlayCapturedAt_ = Clock::now();
    overlay_.showRectangles(foreground, std::move(rectangles));
}

void MonitoringController::logForegroundTransition(const ForegroundWindowObservation& foreground)
{
    const bool targetChanged = !sameTarget(lastLoggedTarget_, foreground.identity);
    if (lastEligibilityKnown_ && lastEligible_ == foreground.eligibleForMonitoring && !targetChanged) {
        return;
    }

    lastEligibilityKnown_ = true;
    lastEligible_ = foreground.eligibleForMonitoring;
    lastLoggedTarget_ = foreground.identity;

    std::wcout
        << L"[Foreground] exe=" << targetName(foreground)
        << L" hwnd=0x" << std::hex << reinterpret_cast<std::uintptr_t>(foreground.identity.hwnd)
        << std::dec << L" pid=" << foreground.identity.processId
        << L" eligible=" << (foreground.eligibleForMonitoring ? L"yes" : L"no") << L"\n";
    if (!foreground.eligibleForMonitoring) {
        std::wcout << L"[Controller] Monitoring suspended; no capture or classification requested.\n";
    }
}

bool MonitoringController::keyPressedEdge(int virtualKey, bool& previousDown) noexcept
{
    const bool down = (GetAsyncKeyState(virtualKey) & 0x8000) != 0;
    const bool pressed = down && !previousDown;
    previousDown = down;
    return pressed;
}

bool MonitoringController::sameTarget(const WindowIdentity& left, const WindowIdentity& right) noexcept
{
    return left.hwnd == right.hwnd && left.processId == right.processId;
}

bool MonitoringController::sameTarget(const ForegroundWindowObservation& observation, const ImageTensor& tensor) noexcept
{
    return sameTarget(observation.identity, tensor.sourceWindow);
}

bool MonitoringController::sameTarget(const ForegroundWindowObservation& observation, const ClassificationResult& result) noexcept
{
    return sameTarget(observation.identity, result.sourceWindow);
}

bool MonitoringController::sameTimestamp(TimePoint left, TimePoint right) noexcept
{
    return left == right;
}

double MonitoringController::rectIntersectionOverUnion(const Rect& left, const Rect& right) noexcept
{
    const int x1 = std::max(left.left, right.left);
    const int y1 = std::max(left.top, right.top);
    const int x2 = std::min(left.right, right.right);
    const int y2 = std::min(left.bottom, right.bottom);
    const double intersection =
        static_cast<double>(std::max(0, x2 - x1)) *
        static_cast<double>(std::max(0, y2 - y1));
    const double leftArea = static_cast<double>(std::max(0, left.width())) * static_cast<double>(std::max(0, left.height()));
    const double rightArea = static_cast<double>(std::max(0, right.width())) * static_cast<double>(std::max(0, right.height()));
    const double denominator = leftArea + rightArea - intersection;
    return denominator > std::numeric_limits<double>::epsilon() ? intersection / denominator : 0.0;
}

Rect MonitoringController::paddedRect(const Rect& rect, int maxWidth, int maxHeight, double paddingPercent) noexcept
{
    const double clampedPercent = std::clamp(paddingPercent, 0.0, 1.0);
    const int padX = static_cast<int>(std::ceil(static_cast<double>(std::max(1, rect.width())) * clampedPercent));
    const int padY = static_cast<int>(std::ceil(static_cast<double>(std::max(1, rect.height())) * clampedPercent));
    return Rect{
        std::clamp(rect.left - padX, 0, std::max(0, maxWidth)),
        std::clamp(rect.top - padY, 0, std::max(0, maxHeight)),
        std::clamp(rect.right + padX, 0, std::max(0, maxWidth)),
        std::clamp(rect.bottom + padY, 0, std::max(0, maxHeight)),
    };
}

std::vector<Rect> MonitoringController::mergeStronglyOverlappingRects(std::vector<Rect> rectangles, double iouThreshold)
{
    rectangles.erase(
        std::remove_if(rectangles.begin(), rectangles.end(), [](const Rect& rect) { return rect.empty(); }),
        rectangles.end());

    const double threshold = std::clamp(iouThreshold, 0.0, 1.0);
    bool merged = true;
    while (merged) {
        merged = false;
        for (std::size_t i = 0; i < rectangles.size() && !merged; ++i) {
            for (std::size_t j = i + 1; j < rectangles.size(); ++j) {
                if (rectIntersectionOverUnion(rectangles[i], rectangles[j]) >= threshold) {
                    rectangles[i] = Rect{
                        std::min(rectangles[i].left, rectangles[j].left),
                        std::min(rectangles[i].top, rectangles[j].top),
                        std::max(rectangles[i].right, rectangles[j].right),
                        std::max(rectangles[i].bottom, rectangles[j].bottom),
                    };
                    rectangles.erase(rectangles.begin() + static_cast<std::ptrdiff_t>(j));
                    merged = true;
                    break;
                }
            }
        }
    }
    return rectangles;
}

std::vector<std::uint8_t> MonitoringController::sampleLumaGrid(const CapturedFrame& frame, int columns, int rows)
{
    columns = std::min(std::clamp(columns, 4, 128), frame.width);
    rows = std::min(std::clamp(rows, 4, 128), frame.height);
    const auto rowPitch = frame.rowPitchBytes != 0
        ? frame.rowPitchBytes
        : static_cast<std::uint32_t>(frame.width * BytesPerPixel);
    if (frame.width <= 0 ||
        frame.height <= 0 ||
        frame.pixels.size() < static_cast<std::size_t>(rowPitch) * frame.height ||
        (frame.pixelFormat != PixelFormat::Bgra8Unorm && frame.pixelFormat != PixelFormat::Rgba8Unorm)) {
        return {};
    }

    std::vector<std::uint8_t> samples;
    samples.reserve(static_cast<std::size_t>(columns) * rows);
    for (int row = 0; row < rows; ++row) {
        const int y = std::min((row * frame.height + frame.height / 2) / rows, frame.height - 1);
        for (int column = 0; column < columns; ++column) {
            const int x = std::min((column * frame.width + frame.width / 2) / columns, frame.width - 1);
            const auto offset = static_cast<std::size_t>(y) * rowPitch + static_cast<std::size_t>(x) * BytesPerPixel;
            samples.push_back(lumaFromPixel(frame.pixels.data() + offset, frame.pixelFormat));
        }
    }
    return samples;
}

int MonitoringController::estimateVerticalOffsetRows(
    const std::vector<std::uint8_t>& previous,
    const std::vector<std::uint8_t>& current,
    int columns,
    int rows,
    int maxOffsetRows,
    double minConfidence)
{
    if (previous.size() != current.size() ||
        previous.size() != static_cast<std::size_t>(columns * rows)) {
        return 0;
    }

    maxOffsetRows = std::clamp(maxOffsetRows, 1, std::max(1, rows / 2));
    double bestScore = std::numeric_limits<double>::max();
    double zeroScore = std::numeric_limits<double>::max();
    int bestOffset = 0;

    for (int offset = -maxOffsetRows; offset <= maxOffsetRows; ++offset) {
        double score = 0.0;
        int compared = 0;
        for (int row = 0; row < rows; ++row) {
            const int previousRow = row + offset;
            if (previousRow < 0 || previousRow >= rows) {
                continue;
            }
            for (int column = 0; column < columns; ++column) {
                const auto previousIndex = static_cast<std::size_t>(previousRow * columns + column);
                const auto currentIndex = static_cast<std::size_t>(row * columns + column);
                score += std::abs(static_cast<int>(previous[previousIndex]) - static_cast<int>(current[currentIndex]));
                ++compared;
            }
        }
        if (compared == 0) {
            continue;
        }
        score /= static_cast<double>(compared);
        if (offset == 0) {
            zeroScore = score;
        }
        if (score < bestScore) {
            bestScore = score;
            bestOffset = offset;
        }
    }

    if (bestOffset == 0 || zeroScore <= 0.0) {
        return 0;
    }
    const double improvement = (zeroScore - bestScore) / std::max(1.0, zeroScore);
    return improvement >= std::clamp(minConfidence, 0.0, 1.0) ? bestOffset : 0;
}

void MonitoringController::shiftPersistedRects(std::vector<Rect>& rectangles, int deltaY, int maxHeight)
{
    for (auto& rect : rectangles) {
        rect.top += deltaY;
        rect.bottom += deltaY;
        rect.top = std::clamp(rect.top, 0, std::max(0, maxHeight));
        rect.bottom = std::clamp(rect.bottom, 0, std::max(0, maxHeight));
    }
    rectangles.erase(
        std::remove_if(rectangles.begin(), rectangles.end(), [](const Rect& rect) { return rect.empty(); }),
        rectangles.end());
}

} // namespace norn
