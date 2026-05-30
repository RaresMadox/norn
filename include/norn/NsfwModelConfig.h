#pragma once

#include "norn/ContentClassifier.h"

namespace norn {

inline ImagePreprocessorConfig defaultNsfwImagePreprocessorConfig()
{
    return ImagePreprocessorConfig{
        224,
        224,
        TensorLayout::Nchw,
        {0.5F, 0.5F, 0.5F},
        {0.5F, 0.5F, 0.5F},
    };
}

inline void applyDefaultNsfwModelContract(ContentClassifierConfig& config)
{
    config.tensorContract.expectedInputShape = {1, 3, 224, 224};
    config.tensorContract.expectedLayout = TensorLayout::Nchw;
    config.tensorContract.preprocessing = defaultNsfwImagePreprocessorConfig();
    config.labelMapping = ModelLabelMapping{
        {L"drawings", L"hentai", L"neutral", L"porn", L"sexy"},
        {0, 2},
        {4},
        {1, 3},
        true,
    };
}

} // namespace norn
