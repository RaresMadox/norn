#pragma once

#include "norn/CoreTypes.h"

namespace norn {

enum class FakeClassificationMode {
    Safe,
    Blocked,
    AutoAlternate,
};

class FakeClassifier {
public:
    [[nodiscard]] ClassificationResult classify(const ImageTensor& tensor);

    void forceSafe() noexcept;
    void forceBlocked() noexcept;
    void toggleAutoMode() noexcept;
    void resetForTarget() noexcept;

    [[nodiscard]] FakeClassificationMode mode() const noexcept { return mode_; }
    [[nodiscard]] bool autoModeEnabled() const noexcept { return mode_ == FakeClassificationMode::AutoAlternate; }

private:
    FakeClassificationMode mode_ = FakeClassificationMode::Safe;
    bool nextAutoBlocked_ = false;
};

} // namespace norn
