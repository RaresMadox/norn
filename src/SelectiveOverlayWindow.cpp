#include "norn/SelectiveOverlayWindow.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <utility>

namespace norn {
namespace {

int clampInt(int value, int minValue, int maxValue) noexcept
{
    return std::max(minValue, std::min(value, maxValue));
}

} // namespace

SelectiveOverlayWindow::~SelectiveOverlayWindow()
{
    shutdown();
}

bool SelectiveOverlayWindow::initialize()
{
    if (hwnd_ != nullptr) {
        return true;
    }

    instance_ = GetModuleHandleW(nullptr);
    if (instance_ == nullptr || !registerWindowClass(instance_)) {
        return false;
    }

    constexpr DWORD exStyle =
        WS_EX_TOPMOST |
        WS_EX_LAYERED |
        WS_EX_TRANSPARENT |
        WS_EX_TOOLWINDOW |
        WS_EX_NOACTIVATE;

    hwnd_ = CreateWindowExW(
        exStyle,
        WindowClassName,
        L"Norn Selective Overlay",
        WS_POPUP,
        0,
        0,
        1,
        1,
        nullptr,
        nullptr,
        instance_,
        this);

    if (hwnd_ == nullptr) {
        return false;
    }

    SetLayeredWindowAttributes(hwnd_, TransparentColor, 255, LWA_COLORKEY);
    ShowWindow(hwnd_, SW_HIDE);
    return true;
}

void SelectiveOverlayWindow::shutdown()
{
    if (hwnd_ != nullptr) {
        DestroyWindow(hwnd_);
        hwnd_ = nullptr;
    }

    targetHwnd_ = nullptr;
    visible_ = false;
    bounds_ = {};
    rectangles_.clear();
}

bool SelectiveOverlayWindow::showRectangles(HWND targetHwnd, std::vector<Rect> rectangles)
{
    if (rectangles.empty()) {
        hide();
        return false;
    }

    if (!initialize() || !updateToTarget(targetHwnd)) {
        return false;
    }

    rectangles_.clear();
    for (const auto& rect : rectangles) {
        const Rect clipped{
            clampInt(rect.left, 0, bounds_.width()),
            clampInt(rect.top, 0, bounds_.height()),
            clampInt(rect.right, 0, bounds_.width()),
            clampInt(rect.bottom, 0, bounds_.height()),
        };
        if (!clipped.empty()) {
            rectangles_.push_back(clipped);
        }
    }

    if (rectangles_.empty()) {
        hide();
        return false;
    }

    SetWindowPos(
        hwnd_,
        HWND_TOPMOST,
        bounds_.left,
        bounds_.top,
        bounds_.width(),
        bounds_.height(),
        SWP_NOACTIVATE | SWP_SHOWWINDOW);

    ShowWindow(hwnd_, SW_SHOWNOACTIVATE);
    visible_ = true;
    targetHwnd_ = targetHwnd;
    InvalidateRect(hwnd_, nullptr, TRUE);
    UpdateWindow(hwnd_);
    std::wcout << L"[Overlay] drawing " << rectangles_.size() << L" censor rectangles\n";
    return true;
}

bool SelectiveOverlayWindow::showRectangles(const ForegroundWindowObservation& target, std::vector<Rect> rectangles)
{
    if (!target.eligibleForMonitoring) {
        hide();
        return false;
    }

    return showRectangles(target.identity.hwnd, std::move(rectangles));
}

bool SelectiveOverlayWindow::showFullWindow(HWND targetHwnd)
{
    if (!updateToTarget(targetHwnd)) {
        return false;
    }

    return showRectangles(targetHwnd, {Rect{0, 0, bounds_.width(), bounds_.height()}});
}

bool SelectiveOverlayWindow::updateToTarget(HWND targetHwnd)
{
    if (hwnd_ == nullptr && !initialize()) {
        return false;
    }

    if (!targetWindowUsable(targetHwnd)) {
        hide();
        return false;
    }

    RECT native{};
    if (!GetWindowRect(targetHwnd, &native)) {
        hide();
        return false;
    }

    const Rect newBounds = rectFromNative(native);
    if (newBounds.empty()) {
        hide();
        return false;
    }

    bounds_ = newBounds;
    targetHwnd_ = targetHwnd;

    if (visible_) {
        SetWindowPos(
            hwnd_,
            HWND_TOPMOST,
            bounds_.left,
            bounds_.top,
            bounds_.width(),
            bounds_.height(),
            SWP_NOACTIVATE | SWP_SHOWWINDOW);
        InvalidateRect(hwnd_, nullptr, TRUE);
    }

    return true;
}

void SelectiveOverlayWindow::hide()
{
    if (hwnd_ != nullptr) {
        ShowWindow(hwnd_, SW_HIDE);
    }

    targetHwnd_ = nullptr;
    visible_ = false;
    bounds_ = {};
    rectangles_.clear();
}

bool SelectiveOverlayWindow::visible() const noexcept
{
    return visible_ && hwnd_ != nullptr && IsWindowVisible(hwnd_) != FALSE;
}

void SelectiveOverlayWindow::paint(HDC dc)
{
    RECT client{};
    GetClientRect(hwnd_, &client);
    HBRUSH transparentBrush = CreateSolidBrush(TransparentColor);
    FillRect(dc, &client, transparentBrush);
    DeleteObject(transparentBrush);

    HBRUSH blackBrush = static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
    for (const auto& rect : rectangles_) {
        RECT native = nativeRect(rect);
        FillRect(dc, &native, blackBrush);
    }
}

LRESULT CALLBACK SelectiveOverlayWindow::windowProc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam)
{
    auto* self = reinterpret_cast<SelectiveOverlayWindow*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (message == WM_NCCREATE) {
        auto* create = reinterpret_cast<CREATESTRUCTW*>(lparam);
        self = reinterpret_cast<SelectiveOverlayWindow*>(create->lpCreateParams);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    }

    switch (message) {
    case WM_NCHITTEST:
        return HTTRANSPARENT;
    case WM_MOUSEACTIVATE:
        return MA_NOACTIVATE;
    case WM_ERASEBKGND:
        if (self != nullptr) {
            self->paint(reinterpret_cast<HDC>(wparam));
            return 1;
        }
        break;
    case WM_PAINT:
        if (self != nullptr) {
            PAINTSTRUCT paint{};
            const HDC dc = BeginPaint(hwnd, &paint);
            self->paint(dc);
            EndPaint(hwnd, &paint);
            return 0;
        }
        break;
    default:
        break;
    }

    return DefWindowProcW(hwnd, message, wparam, lparam);
}

bool SelectiveOverlayWindow::registerWindowClass(HINSTANCE instance)
{
    WNDCLASSEXW windowClass{};
    windowClass.cbSize = sizeof(windowClass);
    windowClass.lpfnWndProc = &SelectiveOverlayWindow::windowProc;
    windowClass.hInstance = instance;
    windowClass.hbrBackground = nullptr;
    windowClass.lpszClassName = WindowClassName;

    if (RegisterClassExW(&windowClass) != 0) {
        return true;
    }

    return GetLastError() == ERROR_CLASS_ALREADY_EXISTS;
}

Rect SelectiveOverlayWindow::rectFromNative(const RECT& rect) noexcept
{
    return Rect{rect.left, rect.top, rect.right, rect.bottom};
}

RECT SelectiveOverlayWindow::nativeRect(const Rect& rect) noexcept
{
    return RECT{rect.left, rect.top, rect.right, rect.bottom};
}

bool SelectiveOverlayWindow::targetWindowUsable(HWND targetHwnd) noexcept
{
    return targetHwnd != nullptr &&
        IsWindow(targetHwnd) != FALSE &&
        IsWindowVisible(targetHwnd) != FALSE &&
        IsIconic(targetHwnd) == FALSE;
}

std::vector<Rect> regionPixelRectsForOverlay(
    const CapturedFrame& frame,
    const Rect& targetWindowBounds,
    const std::vector<DetectedRegion>& regions)
{
    std::vector<Rect> rectangles;
    rectangles.reserve(regions.size());

    for (const auto& region : regions) {
        const int desktopLeft = frame.capturedDesktopBounds.left +
            static_cast<int>(std::floor(region.box.xMin * static_cast<float>(frame.width)));
        const int desktopTop = frame.capturedDesktopBounds.top +
            static_cast<int>(std::floor(region.box.yMin * static_cast<float>(frame.height)));
        const int desktopRight = frame.capturedDesktopBounds.left +
            static_cast<int>(std::ceil(region.box.xMax * static_cast<float>(frame.width)));
        const int desktopBottom = frame.capturedDesktopBounds.top +
            static_cast<int>(std::ceil(region.box.yMax * static_cast<float>(frame.height)));

        Rect overlayRect{
            desktopLeft - targetWindowBounds.left,
            desktopTop - targetWindowBounds.top,
            desktopRight - targetWindowBounds.left,
            desktopBottom - targetWindowBounds.top,
        };

        std::wcout << L"[Overlay] pixelRect=["
                   << overlayRect.left << L"," << overlayRect.top << L","
                   << overlayRect.right << L"," << overlayRect.bottom << L"]\n";

        if (!overlayRect.empty()) {
            rectangles.push_back(overlayRect);
        }
    }

    return rectangles;
}

} // namespace norn
