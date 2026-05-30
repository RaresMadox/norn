#pragma once

#include "norn/CoreTypes.h"

namespace norn {

class OverlayWindow {
public:
    OverlayWindow() = default;
    ~OverlayWindow();

    OverlayWindow(const OverlayWindow&) = delete;
    OverlayWindow& operator=(const OverlayWindow&) = delete;
    OverlayWindow(OverlayWindow&&) = delete;
    OverlayWindow& operator=(OverlayWindow&&) = delete;

    bool initialize();
    void shutdown();

    bool showOver(HWND targetHwnd);
    bool showOver(const ForegroundWindowObservation& target);
    bool updateToTarget(HWND targetHwnd);
    void hide();

    [[nodiscard]] bool initialized() const noexcept { return hwnd_ != nullptr; }
    [[nodiscard]] bool visible() const noexcept;
    [[nodiscard]] Rect currentBounds() const noexcept { return bounds_; }

private:
    static constexpr const wchar_t* WindowClassName = L"Norn.BlackOverlayWindow";

    static LRESULT CALLBACK windowProc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam);
    static bool registerWindowClass(HINSTANCE instance);
    static Rect rectFromNative(const RECT& rect) noexcept;
    static bool targetWindowUsable(HWND targetHwnd) noexcept;

    HWND hwnd_ = nullptr;
    HINSTANCE instance_ = nullptr;
    HWND targetHwnd_ = nullptr;
    bool visible_ = false;
    Rect bounds_{};
};

} // namespace norn
