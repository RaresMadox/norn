#include "norn/AppMonitor.h"
#include "norn/OverlayWindow.h"

#include <Windows.h>
#include <conio.h>

#include <chrono>
#include <iostream>
#include <thread>

namespace {

void pumpMessages()
{
    MSG message{};
    while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
}

void printHelp()
{
    std::wcout
        << L"Norn overlay test\n"
        << L"  B: toggle black overlay over the current whitelisted foreground app\n"
        << L"  H: hide overlay\n"
        << L"  Q: quit\n";
}

} // namespace

int wmain()
{
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    norn::AppMonitor monitor;
    norn::OverlayWindow overlay;
    bool requestedBlocking = false;
    bool running = true;

    if (!overlay.initialize()) {
        std::wcerr << L"Failed to initialize overlay window.\n";
        return 1;
    }

    printHelp();

    while (running) {
        pumpMessages();

        if (_kbhit()) {
            const wchar_t key = static_cast<wchar_t>(_getwch());
            switch (key) {
            case L'b':
            case L'B':
                requestedBlocking = !requestedBlocking;
                std::wcout << L"blocking=" << (requestedBlocking ? L"on" : L"off") << L"\n";
                break;
            case L'h':
            case L'H':
                requestedBlocking = false;
                overlay.hide();
                std::wcout << L"overlay hidden\n";
                break;
            case L'q':
            case L'Q':
                running = false;
                break;
            default:
                break;
            }
        }

        if (requestedBlocking) {
            const auto foreground = monitor.observeForegroundWindow();
            if (foreground.eligibleForMonitoring) {
                overlay.showOver(foreground);
            } else {
                overlay.hide();
            }
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    overlay.shutdown();
    return 0;
}
