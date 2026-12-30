#pragma once

#include "lemon/backends/backend_descriptor.h"

namespace lemon::backends::keyhole {

inline const BackendDescriptor descriptor = {
    /*recipe*/ "keyhole",
    /*display_name*/ "Keyhole",
#ifdef _WIN32
    /*binary*/ "node.exe",
#else
    /*binary*/ "node",
#endif
    /*config_section*/ "",
    /*default_device*/ DEVICE_GPU,
    /*slot_policy*/ SlotPolicy::ExclusiveRecipe,
    /*selectable_backend*/ false,
    /*uses_ctx_size*/ true,
    /*dynamic_models*/ true,
    /*options*/ {
        {"keyhole_args", "--keyhole-args", "", "ARGS",
         "Keyhole engine serve tuning arguments", "Keyhole Options"},
    },
    /*support*/ {
        {"vulkan", BackendTier::Experimental, BackendFormat::Native, {"windows", "linux"},
         {{"cpu", {"x86_64"}}, {"amd_gpu", {}}}, "Vulkan-capable AMD GPUs (x86-64)"},
    },
    /*about*/ {
        {"vulkan", {"Vulkan inference engine for mixture-of-experts models.",
                    "iTroy0", "iTroy0", "Apache-2.0", "https://github.com/iTroy0/Keyhole"}},
    },
    /*supported_modes*/ {"chat"},
    /*required_checkpoints*/ {"main"},
    /*optional_checkpoints*/ {},
    /*default_capabilities*/ {},
    /*web_display_name*/ "Keyhole",
    /*rocm_channels*/ {},
    /*exposes_prometheus_metrics*/ false,
    /*rocm_requires_cwsr_fix*/ false,
    /*version_policy*/ VersionPolicy::Exact,
    /*self_manages_downloads*/ true,
    /*takes_args*/ true,
    /*arg_variants*/ {},
    /*bin_variants*/ {"vulkan"},
    /*config_extra*/ nlohmann::json::object(),
    /*streams_model_from_storage*/ true,
};

}  // namespace lemon::backends::keyhole
