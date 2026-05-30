#include "norn/WicImageLoader.h"

#include <wincodec.h>
#include <wrl/client.h>

#include <cstdint>
#include <vector>

namespace norn {

std::optional<CapturedFrame> WicImageLoader::loadBgraFrame(const std::filesystem::path& path) const
{
    Microsoft::WRL::ComPtr<IWICImagingFactory> factory;
    HRESULT result = CoCreateInstance(
        CLSID_WICImagingFactory,
        nullptr,
        CLSCTX_INPROC_SERVER,
        IID_PPV_ARGS(factory.GetAddressOf()));
    if (FAILED(result)) {
        return std::nullopt;
    }

    Microsoft::WRL::ComPtr<IWICBitmapDecoder> decoder;
    result = factory->CreateDecoderFromFilename(
        path.c_str(),
        nullptr,
        GENERIC_READ,
        WICDecodeMetadataCacheOnDemand,
        decoder.GetAddressOf());
    if (FAILED(result)) {
        return std::nullopt;
    }

    Microsoft::WRL::ComPtr<IWICBitmapFrameDecode> frameDecode;
    result = decoder->GetFrame(0, frameDecode.GetAddressOf());
    if (FAILED(result)) {
        return std::nullopt;
    }

    Microsoft::WRL::ComPtr<IWICFormatConverter> converter;
    result = factory->CreateFormatConverter(converter.GetAddressOf());
    if (FAILED(result)) {
        return std::nullopt;
    }

    result = converter->Initialize(
        frameDecode.Get(),
        GUID_WICPixelFormat32bppBGRA,
        WICBitmapDitherTypeNone,
        nullptr,
        0.0,
        WICBitmapPaletteTypeCustom);
    if (FAILED(result)) {
        return std::nullopt;
    }

    UINT width = 0;
    UINT height = 0;
    if (FAILED(converter->GetSize(&width, &height)) || width == 0 || height == 0) {
        return std::nullopt;
    }

    const auto rowPitch = width * 4;
    std::vector<std::uint8_t> pixels(static_cast<std::size_t>(rowPitch) * height);
    result = converter->CopyPixels(
        nullptr,
        rowPitch,
        static_cast<UINT>(pixels.size()),
        pixels.data());
    if (FAILED(result)) {
        return std::nullopt;
    }

    CapturedFrame frame{};
    frame.width = static_cast<int>(width);
    frame.height = static_cast<int>(height);
    frame.rowPitchBytes = rowPitch;
    frame.pixelFormat = PixelFormat::Bgra8Unorm;
    frame.pixels = std::move(pixels);
    frame.capturedAt = Clock::now();
    return frame;
}

} // namespace norn
