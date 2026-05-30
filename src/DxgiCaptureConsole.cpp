#include "norn/AppMonitor.h"
#include "norn/DxgiScreenCapturer.h"

#include <Windows.h>

#include <chrono>
#include <iostream>
#include <string_view>
#include <thread>

namespace {

std::wstring_view statusName(norn::CaptureStatus status)
{
    switch (status) {
    case norn::CaptureStatus::Ok:
        return L"ok";
    case norn::CaptureStatus::NotMonitored:
        return L"not monitored";
    case norn::CaptureStatus::RateLimited:
        return L"rate limited";
    case norn::CaptureStatus::TemporarilyUnavailable:
        return L"temporarily unavailable";
    case norn::CaptureStatus::AccessLost:
        return L"access lost";
    case norn::CaptureStatus::UnsupportedFormat:
        return L"unsupported format";
    case norn::CaptureStatus::NotImplemented:
        return L"not implemented";
    }

    return L"unknown";
}

} // namespace

int wmain()
{
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    norn::AppMonitor monitor;
    norn::DxgiScreenCapturer capturer;

    std::wcout << L"DXGI capture test. Capture is attempted at most once per second.\n";
    std::wcout << L"Focus a whitelisted app. Press Ctrl+C to stop.\n";

    while (true) {
        const auto foreground = monitor.observeForegroundWindow();
        if (!foreground.eligibleForMonitoring) {
            std::wcout << L"foreground not monitored\n";
            std::this_thread::sleep_for(std::chrono::seconds(1));
            continue;
        }

        auto result = capturer.captureWindowRegion(foreground);
        if (result.status == norn::CaptureStatus::Ok && result.frame.has_value()) {
            const auto& frame = *result.frame;
            std::wcout
                << L"captured "
                << frame.width << L"x" << frame.height
                << L" rowPitch=" << frame.rowPitchBytes
                << L" bytes=" << frame.pixels.size()
                << L" desktopCrop=("
                << frame.capturedDesktopBounds.left << L"," << frame.capturedDesktopBounds.top
                << L"," << frame.capturedDesktopBounds.right << L"," << frame.capturedDesktopBounds.bottom
                << L") outputCrop=("
                << frame.capturedOutputRelativeBounds.left << L"," << frame.capturedOutputRelativeBounds.top
                << L"," << frame.capturedOutputRelativeBounds.right << L"," << frame.capturedOutputRelativeBounds.bottom
                << L")"
                << L" exe=" << frame.sourceWindow.executableName
                << L"\n";
        } else {
            std::wcout << L"capture status=" << statusName(result.status) << L"\n";
            if (result.status == norn::CaptureStatus::AccessLost) {
                capturer.resetAfterFailure();
            }
        }

        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
}
