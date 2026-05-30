#pragma once

#include "norn/CoreTypes.h"

#include <optional>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace norn {

struct AppMonitorConfig {
    std::vector<std::wstring> monitoredExecutables = {
        L"chrome.exe",
        L"firefox.exe",
        L"msedge.exe",
        L"brave.exe",
        L"opera.exe",
        L"discord.exe",
        L"skype.exe",
    };
};

class AppMonitor {
public:
    AppMonitor();
    explicit AppMonitor(AppMonitorConfig config);

    [[nodiscard]] ForegroundWindowObservation observeForegroundWindow() const;
    [[nodiscard]] bool isExecutableMonitored(std::wstring_view executableName) const;

private:
    struct CachedObservation {
        HWND hwnd = nullptr;
        std::uint32_t processId = 0;
        ForegroundWindowObservation observation;
    };

    [[nodiscard]] ForegroundWindowObservation buildObservation(HWND hwnd) const;

    AppMonitorConfig config_;
    std::unordered_set<std::wstring> monitoredExecutables_;
    mutable std::optional<CachedObservation> cache_;
};

} // namespace norn
