#include "norn/FakeClassifier.h"

namespace norn {

ClassificationResult FakeClassifier::classify(const ImageTensor& tensor)
{
    bool blocked = false;
    if (mode_ == FakeClassificationMode::Blocked) {
        blocked = true;
    } else if (mode_ == FakeClassificationMode::AutoAlternate) {
        blocked = nextAutoBlocked_;
        nextAutoBlocked_ = !nextAutoBlocked_;
    }

    ClassificationResult result{};
    result.sourceWindow = tensor.sourceWindow;
    result.sourceCapturedAt = tensor.sourceCapturedAt;
    result.labels = {L"safe", L"suggestive", L"explicit"};
    result.scores = blocked
        ? std::vector<double>{0.02, 0.03, 0.95}
        : std::vector<double>{0.98, 0.01, 0.01};
    result.suggestiveContentScore = result.scores[1];
    result.explicitContentScore = result.scores[2];
    result.blockingRecommended = blocked;
    return result;
}

void FakeClassifier::forceSafe() noexcept
{
    mode_ = FakeClassificationMode::Safe;
}

void FakeClassifier::forceBlocked() noexcept
{
    mode_ = FakeClassificationMode::Blocked;
}

void FakeClassifier::toggleAutoMode() noexcept
{
    mode_ = mode_ == FakeClassificationMode::AutoAlternate
        ? FakeClassificationMode::Safe
        : FakeClassificationMode::AutoAlternate;
}

void FakeClassifier::resetForTarget() noexcept
{
    mode_ = FakeClassificationMode::Safe;
    nextAutoBlocked_ = false;
}

} // namespace norn
