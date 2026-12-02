#pragma once

#include "lemon/backends/backend_descriptor.h"

namespace lemon::backends::hipfire {

inline const BackendDescriptor descriptor = {
    /*recipe*/ "hipfire",
    /*display_name*/ "Hipfire",
    /*binary*/ "hipfire",
    /*config_section*/ "",
    /*default_device*/ DEVICE_GPU,
    /*slot_policy*/ SlotPolicy::ExclusiveRecipe,
    /*selectable_backend*/ false,
    /*uses_ctx_size*/ true,
    /*dynamic_models*/ true,
    /*options*/ {
        {"hipfire_args", "--hipfire-args", "", "ARGS",
         "Additional Hipfire serve arguments; model, context and serving lifecycle are managed by Lemonade",
         "Hipfire Options"},
    },
    /*support*/ {
        {"rocm", BackendTier::Experimental, BackendFormat::Native, {"linux"},
         {{"amd_gpu", {"gfx906", "gfx908", "gfx940", "gfx941", "gfx942",
                       "gfx1010", "gfx1011", "gfx1012", "gfx101X",
                       "gfx1030", "gfx1031", "gfx1032", "gfx103X",
                       "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx110X",
                       "gfx1150", "gfx1151", "gfx1152",
                       "gfx1200", "gfx1201", "gfx120X"}}},
         "AMD GPUs supported by Hipfire (Linux x86-64)"},
    },
    /*about*/ {
        {"rocm", {"AMD GPU inference runtime with its own model catalog and HIP kernels.",
                  "Warpfront", "Warpfront", "Apache-2.0", "https://github.com/warpfront/hipfire"}},
    },
    /*supported_modes*/ {"chat"},
    /*required_checkpoints*/ {"main"},
    /*optional_checkpoints*/ {},
    /*default_capabilities*/ {},
    /*web_display_name*/ "Hipfire",
    /*rocm_channels*/ {"stable"},
    /*exposes_prometheus_metrics*/ false,
    /*rocm_requires_cwsr_fix*/ false,
    /*version_policy*/ VersionPolicy::Exact,
    /*self_manages_downloads*/ true,
    /*takes_args*/ true,
    /*arg_variants*/ {},
    /*bin_variants*/ {"rocm"},
    /*config_extra*/ nlohmann::json::object(),
};

}  // namespace lemon::backends::hipfire
