#include "norn/DxgiScreenCapturer.h"

#include "norn/CropRegion.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <utility>

namespace norn {
namespace {

constexpr UINT AcquireTimeoutMs = 250;

Rect rectFromNative(const RECT& rect) noexcept
{
    return Rect{
        rect.left,
        rect.top,
        rect.right,
        rect.bottom,
    };
}

std::optional<PixelFormat> pixelFormatFromDxgi(DXGI_FORMAT format)
{
    switch (format) {
    case DXGI_FORMAT_B8G8R8A8_UNORM:
        return PixelFormat::Bgra8Unorm;
    case DXGI_FORMAT_R8G8B8A8_UNORM:
        return PixelFormat::Rgba8Unorm;
    default:
        return std::nullopt;
    }
}

struct AcquiredFrameGuard {
    IDXGIOutputDuplication* duplication = nullptr;
    bool acquired = false;

    AcquiredFrameGuard(IDXGIOutputDuplication* duplicationIn, bool acquiredIn) noexcept
        : duplication(duplicationIn)
        , acquired(acquiredIn)
    {
    }

    ~AcquiredFrameGuard()
    {
        if (duplication != nullptr && acquired) {
            duplication->ReleaseFrame();
        }
    }

    AcquiredFrameGuard(const AcquiredFrameGuard&) = delete;
    AcquiredFrameGuard& operator=(const AcquiredFrameGuard&) = delete;
};

struct MappedTextureGuard {
    ID3D11DeviceContext* context = nullptr;
    ID3D11Texture2D* texture = nullptr;
    bool mapped = false;

    MappedTextureGuard(ID3D11DeviceContext* contextIn, ID3D11Texture2D* textureIn) noexcept
        : context(contextIn)
        , texture(textureIn)
    {
    }

    ~MappedTextureGuard()
    {
        if (context != nullptr && texture != nullptr && mapped) {
            context->Unmap(texture, 0);
        }
    }

    MappedTextureGuard(const MappedTextureGuard&) = delete;
    MappedTextureGuard& operator=(const MappedTextureGuard&) = delete;
};

} // namespace

DxgiScreenCapturer::~DxgiScreenCapturer() = default;

CaptureResult DxgiScreenCapturer::captureWindowRegion(const ForegroundWindowObservation& target)
{
    if (!target.eligibleForMonitoring) {
        return CaptureResult{CaptureStatus::NotMonitored, std::nullopt};
    }

    const auto now = Clock::now();
    if (lastCaptureAttempt_.has_value() && now - *lastCaptureAttempt_ < minimumCaptureInterval_) {
        return CaptureResult{CaptureStatus::RateLimited, std::nullopt};
    }
    lastCaptureAttempt_ = now;

    const auto targetBounds = currentWindowRect(target.identity.hwnd);
    if (!targetBounds.has_value()) {
        return CaptureResult{CaptureStatus::NotMonitored, std::nullopt};
    }

    if (!ensureDevice() || !ensureDuplicationForWindow(*targetBounds)) {
        return CaptureResult{CaptureStatus::TemporarilyUnavailable, std::nullopt};
    }

    const auto cropRegion = calculateOutputCropRegion(
        *targetBounds,
        duplicatedOutputBounds_,
        duplicatedFrameWidth_,
        duplicatedFrameHeight_);
    if (!cropRegion.has_value()) {
        return CaptureResult{CaptureStatus::TemporarilyUnavailable, std::nullopt};
    }

    const auto pixelFormat = pixelFormatFromDxgi(duplicatedFormat_);
    if (!pixelFormat.has_value()) {
        return CaptureResult{CaptureStatus::UnsupportedFormat, std::nullopt};
    }

    DXGI_OUTDUPL_FRAME_INFO frameInfo{};
    Microsoft::WRL::ComPtr<IDXGIResource> desktopResource;
    const HRESULT acquireResult = duplication_->AcquireNextFrame(
        AcquireTimeoutMs,
        &frameInfo,
        desktopResource.GetAddressOf());

    if (acquireResult == DXGI_ERROR_WAIT_TIMEOUT) {
        return CaptureResult{CaptureStatus::TemporarilyUnavailable, std::nullopt};
    }

    if (acquireResult == DXGI_ERROR_ACCESS_LOST) {
        releaseDuplicationResources();
        return CaptureResult{CaptureStatus::AccessLost, std::nullopt};
    }

    if (FAILED(acquireResult)) {
        return CaptureResult{CaptureStatus::TemporarilyUnavailable, std::nullopt};
    }

    AcquiredFrameGuard frameGuard{duplication_.Get(), true};

    Microsoft::WRL::ComPtr<ID3D11Texture2D> desktopTexture;
    if (FAILED(desktopResource.As(&desktopTexture))) {
        return CaptureResult{CaptureStatus::TemporarilyUnavailable, std::nullopt};
    }

    const int cropWidth = cropRegion->outputRelativeBounds.width();
    const int cropHeight = cropRegion->outputRelativeBounds.height();

    D3D11_TEXTURE2D_DESC stagingDesc{};
    stagingDesc.Width = static_cast<UINT>(cropWidth);
    stagingDesc.Height = static_cast<UINT>(cropHeight);
    stagingDesc.MipLevels = 1;
    stagingDesc.ArraySize = 1;
    stagingDesc.Format = duplicatedFormat_;
    stagingDesc.SampleDesc.Count = 1;
    stagingDesc.Usage = D3D11_USAGE_STAGING;
    stagingDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;

    Microsoft::WRL::ComPtr<ID3D11Texture2D> stagingTexture;
    if (FAILED(device_->CreateTexture2D(&stagingDesc, nullptr, stagingTexture.GetAddressOf()))) {
        return CaptureResult{CaptureStatus::TemporarilyUnavailable, std::nullopt};
    }

    D3D11_BOX sourceBox{};
    sourceBox.left = static_cast<UINT>(cropRegion->outputRelativeBounds.left);
    sourceBox.top = static_cast<UINT>(cropRegion->outputRelativeBounds.top);
    sourceBox.front = 0;
    sourceBox.right = static_cast<UINT>(cropRegion->outputRelativeBounds.right);
    sourceBox.bottom = static_cast<UINT>(cropRegion->outputRelativeBounds.bottom);
    sourceBox.back = 1;

    context_->CopySubresourceRegion(
        stagingTexture.Get(),
        0,
        0,
        0,
        0,
        desktopTexture.Get(),
        0,
        &sourceBox);

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(context_->Map(stagingTexture.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
        return CaptureResult{CaptureStatus::TemporarilyUnavailable, std::nullopt};
    }
    MappedTextureGuard mappedGuard{context_.Get(), stagingTexture.Get()};
    mappedGuard.mapped = true;

    constexpr std::uint32_t bytesPerPixel = 4;
    const std::uint32_t tightRowPitch = static_cast<std::uint32_t>(cropWidth) * bytesPerPixel;
    std::vector<std::uint8_t> pixels(static_cast<std::size_t>(tightRowPitch) * cropHeight);

    const auto* source = static_cast<const std::uint8_t*>(mapped.pData);
    for (int row = 0; row < cropHeight; ++row) {
        std::memcpy(
            pixels.data() + static_cast<std::size_t>(row) * tightRowPitch,
            source + static_cast<std::size_t>(row) * mapped.RowPitch,
            tightRowPitch);
    }

    CapturedFrame frame{};
    frame.sourceWindow = target.identity;
    frame.width = cropWidth;
    frame.height = cropHeight;
    frame.rowPitchBytes = tightRowPitch;
    frame.pixelFormat = *pixelFormat;
    frame.duplicatedOutputBounds = duplicatedOutputBounds_;
    frame.capturedDesktopBounds = cropRegion->desktopBounds;
    frame.capturedOutputRelativeBounds = cropRegion->outputRelativeBounds;
    frame.pixels = std::move(pixels);
    frame.capturedAt = now;

    return CaptureResult{CaptureStatus::Ok, std::move(frame)};
}

void DxgiScreenCapturer::resetAfterFailure()
{
    releaseDuplicationResources();
}

void DxgiScreenCapturer::setMinimumCaptureInterval(std::chrono::milliseconds interval) noexcept
{
    minimumCaptureInterval_ = std::max(interval, std::chrono::milliseconds(0));
}

bool DxgiScreenCapturer::ensureDevice()
{
    if (device_ != nullptr && context_ != nullptr) {
        return true;
    }

    constexpr std::array requestedLevels{
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_11_0,
    };
    D3D_FEATURE_LEVEL selectedLevel{};

    UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
#if defined(_DEBUG)
    flags |= D3D11_CREATE_DEVICE_DEBUG;
#endif

    HRESULT result = D3D11CreateDevice(
        nullptr,
        D3D_DRIVER_TYPE_HARDWARE,
        nullptr,
        flags,
        requestedLevels.data(),
        static_cast<UINT>(requestedLevels.size()),
        D3D11_SDK_VERSION,
        device_.GetAddressOf(),
        &selectedLevel,
        context_.GetAddressOf());

#if defined(_DEBUG)
    if (result == DXGI_ERROR_SDK_COMPONENT_MISSING) {
        flags &= ~D3D11_CREATE_DEVICE_DEBUG;
        result = D3D11CreateDevice(
            nullptr,
            D3D_DRIVER_TYPE_HARDWARE,
            nullptr,
            flags,
            requestedLevels.data(),
            static_cast<UINT>(requestedLevels.size()),
            D3D11_SDK_VERSION,
            device_.GetAddressOf(),
            &selectedLevel,
            context_.GetAddressOf());
    }
#endif

    return SUCCEEDED(result);
}

bool DxgiScreenCapturer::ensureDuplicationForWindow(const Rect& targetBounds)
{
    if (duplication_ != nullptr && duplicatedOutput_ != nullptr) {
        const auto overlap = intersectionWithOutput(targetBounds);
        if (overlap.has_value()) {
            return true;
        }
    }

    releaseDuplicationResources();

    Microsoft::WRL::ComPtr<IDXGIDevice> dxgiDevice;
    if (FAILED(device_.As(&dxgiDevice))) {
        return false;
    }

    Microsoft::WRL::ComPtr<IDXGIAdapter> adapter;
    if (FAILED(dxgiDevice->GetAdapter(adapter.GetAddressOf()))) {
        return false;
    }

    Microsoft::WRL::ComPtr<IDXGIOutput1> bestOutput;
    Rect bestBounds{};
    int bestArea = 0;

    for (UINT outputIndex = 0;; ++outputIndex) {
        Microsoft::WRL::ComPtr<IDXGIOutput> output;
        const HRESULT enumResult = adapter->EnumOutputs(outputIndex, output.GetAddressOf());
        if (enumResult == DXGI_ERROR_NOT_FOUND) {
            break;
        }
        if (FAILED(enumResult)) {
            continue;
        }

        DXGI_OUTPUT_DESC outputDesc{};
        if (FAILED(output->GetDesc(&outputDesc))) {
            continue;
        }

        const Rect outputBounds = rectFromNative(outputDesc.DesktopCoordinates);
        const Rect overlap = intersectRects(targetBounds, outputBounds);
        const int area = overlap.empty() ? 0 : overlap.width() * overlap.height();
        if (area <= bestArea) {
            continue;
        }

        Microsoft::WRL::ComPtr<IDXGIOutput1> output1;
        if (FAILED(output.As(&output1))) {
            continue;
        }

        bestOutput = output1;
        bestBounds = outputBounds;
        bestArea = area;
    }

    if (bestOutput == nullptr || bestArea == 0) {
        return false;
    }

    Microsoft::WRL::ComPtr<IDXGIOutputDuplication> duplication;
    const HRESULT duplicateResult = bestOutput->DuplicateOutput(device_.Get(), duplication.GetAddressOf());
    if (duplicateResult == DXGI_ERROR_ACCESS_LOST) {
        releaseDuplicationResources();
        return false;
    }
    if (FAILED(duplicateResult)) {
        return false;
    }

    DXGI_OUTDUPL_DESC duplicationDesc{};
    duplication->GetDesc(&duplicationDesc);

    duplicatedOutput_ = bestOutput;
    duplication_ = duplication;
    duplicatedOutputBounds_ = bestBounds;
    duplicatedFrameWidth_ = static_cast<int>(duplicationDesc.ModeDesc.Width);
    duplicatedFrameHeight_ = static_cast<int>(duplicationDesc.ModeDesc.Height);
    duplicatedFormat_ = duplicationDesc.ModeDesc.Format;
    return true;
}

void DxgiScreenCapturer::releaseDuplicationResources()
{
    duplication_.Reset();
    duplicatedOutput_.Reset();
    duplicatedOutputBounds_ = {};
    duplicatedFrameWidth_ = 0;
    duplicatedFrameHeight_ = 0;
    duplicatedFormat_ = DXGI_FORMAT_UNKNOWN;
}

std::optional<Rect> DxgiScreenCapturer::currentWindowRect(HWND hwnd) const
{
    if (hwnd == nullptr || IsWindow(hwnd) == FALSE || IsWindowVisible(hwnd) == FALSE || IsIconic(hwnd) != FALSE) {
        return std::nullopt;
    }

    RECT native{};
    if (!GetWindowRect(hwnd, &native)) {
        return std::nullopt;
    }

    const Rect bounds = rectFromNative(native);
    if (bounds.empty()) {
        return std::nullopt;
    }

    return bounds;
}

std::optional<Rect> DxgiScreenCapturer::intersectionWithOutput(const Rect& targetBounds) const
{
    if (duplicatedOutputBounds_.empty()) {
        return std::nullopt;
    }

    const auto crop = calculateOutputCropRegion(
        targetBounds,
        duplicatedOutputBounds_,
        duplicatedFrameWidth_,
        duplicatedFrameHeight_);
    if (!crop.has_value()) {
        return std::nullopt;
    }

    return crop->desktopBounds;
}

} // namespace norn
