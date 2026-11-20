#pragma once
// The names depthpro2/ borrows from the inference layer (src/nn/), exactly as
// metric3d/Common.h and moge/Common.h do. Include this at the top of a
// depthpro2/ translation unit instead of qualifying nn:: at every call site.
//
// Nothing model-specific belongs here -- that is what depthpro2/DepthPro2.h and
// model/Hparams.h are for.

#include "nn/core/Error.h"
#include "nn/core/Half.h"
#include "nn/core/Log.h"
#include "nn/core/Parallel.h"
#include "nn/io/Safetensors.h"

namespace nn { namespace vk {} }

namespace depthpro2 {

namespace vk = ::nn::vk;
using ::nn::Error;
using ::nn::fail;
using ::nn::log_level;
using ::nn::now_ms;
using ::nn::parallel_for;
using ::nn::SafetensorsFile;
using ::nn::ScopedTimer;

}  // namespace depthpro2
