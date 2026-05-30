#pragma once

#include "norn/CoreTypes.h"

#include <vector>

namespace norn {

class SelectiveOverlayWindow {
public:
    SelectiveOverlayWindow() = default;
    ~SelectiveOverlayWindow();

    SelectiveOverlayWindow(const SelectiveOverlayWindow&) = delete;
    SelectiveOverlayWindow& operator=(const SelectiveOverlayWindow&) = delete;
    SelectiveOverlayWindow(SelectiveOverlayWindow&&) = delete;
    SelectiveOverlayWindow& operator=(SelectiveOverlayWindow&&) = delete;

    bool initialize();
    void shutdown();

    bool showRectangles(HWND targetHwnd, std::vector<Rect> rectangles);
    bool showRectangles(const ForegroundWindowObservation& target, std::vector<Rect> rectangles);
    bool showFullWindow(HWND targetHwnd);
    bool updateToTarget(HWND targetHwnd);
    void hide();

    [[nodiscard]] bool initialized() const noexcept { return hwnd_ != nullptr; }
    [[nodiscard]] bool visible() const noexcept;
    [[nodiscard]] const std::vector<Rect>& rectangles() const noexcept { return rectangles_; }

private:
    static constexpr const wchar_t* WindowClassName = L"Norn.SelectiveOverlayWindow";
    static constexpr COLORREF TransparentColor = RGB(255, 0, 255);

    static LRESULT CALLBACK windowProc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam);
    static bool registerWindowClass(HINSTANCE instance);
    static Rect rectFromNative(const RECT& rect) noexcept;
    static RECT nativeRect(const Rect& rect) noexcept;
    static bool targetWindowUsable(HWND targetHwnd) noexcept;

    void paint(HDC dc);

    HWND hwnd_ = nullptr;
    HINSTANCE instance_ = nullptr;
    HWND targetHwnd_ = nullptr;
    bool visible_ = false;
    Rect bounds_{};
    std::vector<Rect> rectangles_;
};

[[nodiscard]] std::vector<Rect> regionPixelRectsForOverlay(
    const CapturedFrame& frame,
    const Rect& targetWindowBounds,
    const std::vector<DetectedRegion>& regions);

} // namespace norn
