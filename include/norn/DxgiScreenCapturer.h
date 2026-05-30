#pragma once

#include "norn/CoreTypes.h"

#include <d3d11.h>
#include <dxgi1_2.h>
#include <wrl/client.h>

#include <chrono>
#include <optional>

namespace norn {

class DxgiScreenCapturer {
public:
    DxgiScreenCapturer() = default;
    ~DxgiScreenCapturer();

    DxgiScreenCapturer(const DxgiScreenCapturer&) = delete;
    DxgiScreenCapturer& operator=(const DxgiScreenCapturer&) = delete;
    DxgiScreenCapturer(DxgiScreenCapturer&&) = delete;
    DxgiScreenCapturer& operator=(DxgiScreenCapturer&&) = delete;

    CaptureResult captureWindowRegion(const ForegroundWindowObservation& target);
    void resetAfterFailure();
    void setMinimumCaptureInterval(std::chrono::milliseconds interval) noexcept;

    [[nodiscard]] bool initialized() const noexcept { return device_ != nullptr; }

private:
    bool ensureDevice();
    bool ensureDuplicationForWindow(const Rect& targetBounds);
    void releaseDuplicationResources();

    [[nodiscard]] std::optional<Rect> currentWindowRect(HWND hwnd) const;
    [[nodiscard]] std::optional<Rect> intersectionWithOutput(const Rect& targetBounds) const;

    Microsoft::WRL::ComPtr<ID3D11Device> device_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
    Microsoft::WRL::ComPtr<IDXGIOutputDuplication> duplication_;
    Microsoft::WRL::ComPtr<IDXGIOutput1> duplicatedOutput_;
    Rect duplicatedOutputBounds_{};
    int duplicatedFrameWidth_ = 0;
    int duplicatedFrameHeight_ = 0;
    DXGI_FORMAT duplicatedFormat_ = DXGI_FORMAT_UNKNOWN;
    std::optional<TimePoint> lastCaptureAttempt_;
    std::chrono::milliseconds minimumCaptureInterval_{1000};
};

} // namespace norn
