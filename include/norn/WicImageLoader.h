#pragma once

#include "norn/CoreTypes.h"

#include <filesystem>
#include <optional>

namespace norn {

class WicImageLoader {
public:
    [[nodiscard]] std::optional<CapturedFrame> loadBgraFrame(const std::filesystem::path& path) const;
};

} // namespace norn
