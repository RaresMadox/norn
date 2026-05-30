#pragma once

#include "norn/CoreTypes.h"

#include <optional>

namespace norn {

struct CropRegion {
    Rect desktopBounds;
    Rect outputRelativeBounds;
};

[[nodiscard]] Rect intersectRects(const Rect& left, const Rect& right) noexcept;

[[nodiscard]] std::optional<CropRegion> calculateOutputCropRegion(
    const Rect& targetDesktopBounds,
    const Rect& outputDesktopBounds,
    int outputFrameWidth,
    int outputFrameHeight) noexcept;

} // namespace norn
