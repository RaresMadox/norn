#include "norn/AppMonitor.h"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <thread>

namespace {

std::wstring_view statusName(norn::ForegroundWindowStatus status)
{
    switch (status) {
    case norn::ForegroundWindowStatus::NoForegroundWindow:
        return L"no foreground window";
    case norn::ForegroundWindowStatus::WindowDestroyed:
        return L"window destroyed";
    case norn::ForegroundWindowStatus::ProcessIdUnavailable:
        return L"process id unavailable";
    case norn::ForegroundWindowStatus::ProcessInaccessible:
        return L"process inaccessible";
    case norn::ForegroundWindowStatus::MissingImageName:
        return L"missing image name";
    case norn::ForegroundWindowStatus::Minimized:
        return L"minimized";
    case norn::ForegroundWindowStatus::UnmonitoredExecutable:
        return L"unmonitored executable";
    case norn::ForegroundWindowStatus::Eligible:
        return L"eligible";
    }

    return L"unknown";
}

bool sameTransitionKey(
    const norn::ForegroundWindowObservation& left,
    const norn::ForegroundWindowObservation& right)
{
    return left.identity.hwnd == right.identity.hwnd &&
        left.identity.processId == right.identity.processId &&
        left.identity.executableName == right.identity.executableName &&
        left.status == right.status &&
        left.eligibleForMonitoring == right.eligibleForMonitoring;
}

void printObservation(const norn::ForegroundWindowObservation& observation)
{
    std::wcout
        << L"hwnd=0x" << std::hex << reinterpret_cast<std::uintptr_t>(observation.identity.hwnd)
        << std::dec
        << L" pid=" << observation.identity.processId
        << L" exe=" << (observation.identity.executableName.empty() ? L"<unknown>" : observation.identity.executableName)
        << L" rect=(" << observation.bounds.left << L"," << observation.bounds.top
        << L"," << observation.bounds.right << L"," << observation.bounds.bottom << L")"
        << L" status=" << statusName(observation.status)
        << L" monitored=" << (observation.eligibleForMonitoring ? L"yes" : L"no")
        << L"\n";
}

} // namespace

int wmain()
{
    norn::AppMonitor monitor;
    norn::ForegroundWindowObservation previous{};
    bool hasPrevious = false;

    std::wcout << L"AppMonitor transition test. Press Ctrl+C to stop.\n";

    while (true) {
        const auto current = monitor.observeForegroundWindow();
        if (!hasPrevious || !sameTransitionKey(previous, current)) {
            printObservation(current);
            previous = current;
            hasPrevious = true;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
}
