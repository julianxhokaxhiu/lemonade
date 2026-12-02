#pragma once

#include "lemon/models/model_info.h"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace lemon::backends::hipfire {

inline bool is_chat_architecture(int arch_id) {
    static const std::set<int> chat_architectures = {
        0, 1, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 19
    };
    return chat_architectures.count(arch_id) != 0;
}

inline std::vector<ModelInfo> parse_catalog(const nlohmann::json& registry,
                                            const nlohmann::json& local) {
    if (!registry.contains("models") || !registry["models"].is_object() ||
        !local.contains("registry") || !local["registry"].is_array()) {
        throw std::runtime_error("Invalid Hipfire catalog response");
    }

    std::set<std::string> downloaded;
    for (const auto& model : local["registry"]) {
        if (model.is_object() && model.value("downloaded", false) &&
            model.contains("tag") && model["tag"].is_string()) {
            downloaded.insert(model["tag"].get<std::string>());
        }
    }

    std::vector<ModelInfo> result;
    std::set<std::string> names;
    for (auto it = registry["models"].begin(); it != registry["models"].end(); ++it) {
        const auto& model = it.value();
        if (!model.is_object() || !model.contains("arch_id") ||
            !model["arch_id"].is_number_integer() ||
            !is_chat_architecture(model["arch_id"].get<int>())) {
            continue;
        }
        const std::string tag = it.key();
        if (tag.empty()) continue;

        std::string name = tag;
        std::replace(name.begin(), name.end(), ':', '-');
        name += "-Hipfire";
        if (!names.insert(name).second) {
            throw std::runtime_error("Hipfire catalog contains conflicting model names: " + name);
        }

        ModelInfo info;
        info.model_name = name;
        info.checkpoints["main"] = tag;
        info.recipe = "hipfire";
        info.labels = {"chat"};
        info.suggested = true;
        info.downloaded = downloaded.count(tag) != 0;
        info.device = DEVICE_GPU;
        if (model.contains("size_bytes") && model["size_bytes"].is_number()) {
            info.size = model["size_bytes"].get<double>() / 1e9;
        } else if (model.contains("size_gb") && model["size_gb"].is_number()) {
            info.size = model["size_gb"].get<double>();
        }
        result.push_back(std::move(info));
    }
    return result;
}

}  // namespace lemon::backends::hipfire
