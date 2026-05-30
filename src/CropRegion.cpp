#include "norn/CropRegion.h"

#include <algorithm>

namespace norn {

Rect intersectRects(const Rect& left, const Rect& right) noexcept
{
    return Rect{
        std::max(left.left, right.left),
        std::max(left.top, right.top),
        std::min(left.right, right.right),
        std::min(left.bottom, right.bottom),
    };
}

std::optional<CropRegion> calculateOutputCropRegion(
    const Rect& targetDesktopBounds,
    const Rect& outputDesktopBounds,
    int outputFrameWidth,
    int outputFrameHeight) noexcept
{
    if (targetDesktopBounds.empty() || outputDesktopBounds.empty() || outputFrameWidth <= 0 || outputFrameHeight <= 0) {
        return std::nullopt;
    }

    const Rect availableFrameDesktopBounds{
        outputDesktopBounds.left,
        outputDesktopBounds.top,
        outputDesktopBounds.left + outputFrameWidth,
        outputDesktopBounds.top + outputFrameHeight,
    };

    const Rect desktopCrop = intersectRects(targetDesktopBounds, availableFrameDesktopBounds);
    if (desktopCrop.empty()) {
        return std::nullopt;
    }

    const Rect outputRelativeCrop{
        desktopCrop.left - outputDesktopBounds.left,
        desktopCrop.top - outputDesktopBounds.top,
        desktopCrop.right - outputDesktopBounds.left,
        desktopCrop.bottom - outputDesktopBounds.top,
    };

    if (outputRelativeCrop.empty()) {
        return std::nullopt;
    }

    return CropRegion{
        desktopCrop,
        outputRelativeCrop,
    };
}

} // namespace norn
