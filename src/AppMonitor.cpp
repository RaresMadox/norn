#include "norn/AppMonitor.h"

#include <algorithm>
#include <cwctype>
#include <memory>
#include <utility>
#include <vector>

namespace norn {
namespace {

struct HandleCloser {
    void operator()(HANDLE handle) const noexcept
    {
        if (handle != nullptr) {
            CloseHandle(handle);
        }
    }
};

using UniqueHandle = std::unique_ptr<void, HandleCloser>;

std::wstring toLower(std::wstring value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](wchar_t c) {
        return static_cast<wchar_t>(std::towlower(c));
    });
    return value;
}

std::wstring filenameFromPath(std::wstring_view path)
{
    const auto slash = path.find_last_of(L"\\/");
    if (slash == std::wstring_view::npos) {
        return toLower(std::wstring(path));
    }
    return toLower(std::wstring(path.substr(slash + 1)));
}

std::optional<std::wstring> executableNameForProcess(std::uint32_t processId)
{
    UniqueHandle process(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, processId));
    if (!process) {
        return std::nullopt;
    }

    std::vector<wchar_t> path(32768);
    DWORD size = static_cast<DWORD>(path.size());
    if (!QueryFullProcessImageNameW(process.get(), 0, path.data(), &size)) {
        return std::nullopt;
    }

    return filenameFromPath(std::wstring_view(path.data(), size));
}

std::optional<Rect> rectFromWindow(HWND hwnd)
{
    RECT native{};
    if (!GetWindowRect(hwnd, &native)) {
        return std::nullopt;
    }

    return Rect{
        native.left,
        native.top,
        native.right,
        native.bottom,
    };
}

} // namespace

AppMonitor::AppMonitor()
    : AppMonitor(AppMonitorConfig{})
{
}

AppMonitor::AppMonitor(AppMonitorConfig config)
    : config_(std::move(config))
{
    for (const auto& executable : config_.monitoredExecutables) {
        monitoredExecutables_.insert(toLower(executable));
    }
}

ForegroundWindowObservation AppMonitor::observeForegroundWindow() const
{
    HWND hwnd = GetForegroundWindow();
    if (hwnd == nullptr) {
        cache_.reset();
        return {};
    }

    DWORD processId = 0;
    if (GetWindowThreadProcessId(hwnd, &processId) == 0 || processId == 0) {
        cache_.reset();
        ForegroundWindowObservation observation{};
        observation.identity.hwnd = hwnd;
        observation.status = IsWindow(hwnd) ? ForegroundWindowStatus::ProcessIdUnavailable
                                            : ForegroundWindowStatus::WindowDestroyed;
        return observation;
    }

    if (cache_.has_value() && cache_->hwnd == hwnd && cache_->processId == processId && IsWindow(hwnd)) {
        auto observation = cache_->observation;
        observation.minimized = IsIconic(hwnd) != FALSE;
        if (auto bounds = rectFromWindow(hwnd); bounds.has_value()) {
            observation.bounds = *bounds;
        } else {
            observation.bounds = {};
            observation.status = ForegroundWindowStatus::WindowDestroyed;
            observation.eligibleForMonitoring = false;
            cache_->observation = observation;
            return observation;
        }

        if (observation.minimized || observation.bounds.empty()) {
            observation.status = ForegroundWindowStatus::Minimized;
            observation.eligibleForMonitoring = false;
        } else if (isExecutableMonitored(observation.identity.executableName)) {
            observation.status = ForegroundWindowStatus::Eligible;
            observation.eligibleForMonitoring = true;
        } else {
            observation.status = ForegroundWindowStatus::UnmonitoredExecutable;
            observation.eligibleForMonitoring = false;
        }

        cache_->observation = observation;
        return observation;
    }

    auto observation = buildObservation(hwnd);
    cache_ = CachedObservation{hwnd, observation.identity.processId, observation};
    return observation;
}

bool AppMonitor::isExecutableMonitored(std::wstring_view executableName) const
{
    return monitoredExecutables_.contains(toLower(std::wstring(executableName)));
}

ForegroundWindowObservation AppMonitor::buildObservation(HWND hwnd) const
{
    ForegroundWindowObservation observation{};
    observation.identity.hwnd = hwnd;

    if (!IsWindow(hwnd)) {
        observation.status = ForegroundWindowStatus::WindowDestroyed;
        return observation;
    }

    DWORD processId = 0;
    if (GetWindowThreadProcessId(hwnd, &processId) == 0 || processId == 0) {
        observation.status = ForegroundWindowStatus::ProcessIdUnavailable;
        return observation;
    }

    observation.identity.processId = processId;

    const auto executableName = executableNameForProcess(processId);
    if (!executableName.has_value()) {
        observation.status = ForegroundWindowStatus::ProcessInaccessible;
        return observation;
    }
    observation.identity.executableName = *executableName;

    if (observation.identity.executableName.empty()) {
        observation.status = ForegroundWindowStatus::MissingImageName;
        return observation;
    }

    const auto bounds = rectFromWindow(hwnd);
    if (!bounds.has_value()) {
        observation.status = ForegroundWindowStatus::WindowDestroyed;
        return observation;
    }
    observation.bounds = *bounds;

    observation.minimized = IsIconic(hwnd) != FALSE;
    if (observation.minimized || observation.bounds.empty()) {
        observation.status = ForegroundWindowStatus::Minimized;
        return observation;
    }

    if (!isExecutableMonitored(observation.identity.executableName)) {
        observation.status = ForegroundWindowStatus::UnmonitoredExecutable;
        return observation;
    }

    observation.status = ForegroundWindowStatus::Eligible;
    observation.eligibleForMonitoring = true;
    return observation;
}

} // namespace norn
