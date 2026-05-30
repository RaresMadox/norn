#include "norn/OverlayWindow.h"

namespace norn {

OverlayWindow::~OverlayWindow()
{
    shutdown();
}

bool OverlayWindow::initialize()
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
        L"Norn Overlay",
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

    SetLayeredWindowAttributes(hwnd_, 0, 255, LWA_ALPHA);
    ShowWindow(hwnd_, SW_HIDE);
    return true;
}

void OverlayWindow::shutdown()
{
    if (hwnd_ != nullptr) {
        DestroyWindow(hwnd_);
        hwnd_ = nullptr;
    }

    targetHwnd_ = nullptr;
    visible_ = false;
    bounds_ = {};
}

bool OverlayWindow::showOver(HWND targetHwnd)
{
    if (!initialize()) {
        return false;
    }

    if (!updateToTarget(targetHwnd)) {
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
    return true;
}

bool OverlayWindow::showOver(const ForegroundWindowObservation& target)
{
    if (!target.eligibleForMonitoring) {
        hide();
        return false;
    }

    return showOver(target.identity.hwnd);
}

bool OverlayWindow::updateToTarget(HWND targetHwnd)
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
    }

    return true;
}

void OverlayWindow::hide()
{
    if (hwnd_ != nullptr) {
        ShowWindow(hwnd_, SW_HIDE);
    }

    targetHwnd_ = nullptr;
    visible_ = false;
    bounds_ = {};
}

bool OverlayWindow::visible() const noexcept
{
    return visible_ && hwnd_ != nullptr && IsWindowVisible(hwnd_) != FALSE;
}

LRESULT CALLBACK OverlayWindow::windowProc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam)
{
    switch (message) {
    case WM_NCHITTEST:
        return HTTRANSPARENT;
    case WM_MOUSEACTIVATE:
        return MA_NOACTIVATE;
    case WM_ERASEBKGND: {
        RECT rect{};
        GetClientRect(hwnd, &rect);
        FillRect(reinterpret_cast<HDC>(wparam), &rect, static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
        return 1;
    }
    case WM_PAINT: {
        PAINTSTRUCT paint{};
        const HDC dc = BeginPaint(hwnd, &paint);
        RECT rect{};
        GetClientRect(hwnd, &rect);
        FillRect(dc, &rect, static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
        EndPaint(hwnd, &paint);
        return 0;
    }
    default:
        return DefWindowProcW(hwnd, message, wparam, lparam);
    }
}

bool OverlayWindow::registerWindowClass(HINSTANCE instance)
{
    WNDCLASSEXW windowClass{};
    windowClass.cbSize = sizeof(windowClass);
    windowClass.lpfnWndProc = &OverlayWindow::windowProc;
    windowClass.hInstance = instance;
    windowClass.hbrBackground = static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
    windowClass.lpszClassName = WindowClassName;

    if (RegisterClassExW(&windowClass) != 0) {
        return true;
    }

    return GetLastError() == ERROR_CLASS_ALREADY_EXISTS;
}

Rect OverlayWindow::rectFromNative(const RECT& rect) noexcept
{
    return Rect{
        rect.left,
        rect.top,
        rect.right,
        rect.bottom,
    };
}

bool OverlayWindow::targetWindowUsable(HWND targetHwnd) noexcept
{
    return targetHwnd != nullptr &&
        IsWindow(targetHwnd) != FALSE &&
        IsWindowVisible(targetHwnd) != FALSE &&
        IsIconic(targetHwnd) == FALSE;
}

} // namespace norn
