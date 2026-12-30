#pragma once

#include "lemon/models/model_info.h"

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace lemon::backends::keyhole {

inline std::vector<ModelInfo> parse_catalog(const nlohmann::json& catalog) {
    if (!catalog.contains("models") || !catalog["models"].is_array()) {
        throw std::runtime_error("Invalid Keyhole model catalog");
    }
    std::vector<ModelInfo> result;
    std::set<std::string> names;
    for (const auto& model : catalog["models"]) {
        if (!model.is_object() || !model.contains("name") || !model["name"].is_string() ||
            !model.contains("installed") || !model["installed"].is_boolean() ||
            !model.contains("size") || !model["size"].is_number_unsigned()) {
            throw std::runtime_error("Invalid Keyhole model catalog entry");
        }
        const auto name = model["name"].get<std::string>();
        if (name.empty() || !names.insert(name).second) {
            throw std::runtime_error("Empty or duplicate Keyhole model name");
        }
        ModelInfo info;
        info.model_name = name + "-Keyhole";
        info.checkpoints["main"] = name;
        info.recipe = "keyhole";
        info.labels = {"chat", "vision"};
        info.suggested = true;
        info.downloaded = model["installed"].get<bool>();
        info.device = DEVICE_GPU;
        info.size = model["size"].get<double>() / 1e9;
        if (model.contains("ram_gb") && model["ram_gb"].is_number() &&
            model["ram_gb"].get<double>() > 0) {
            info.min_resident_gb = model["ram_gb"].get<double>();
        }
        if (model.contains("context_max") && model["context_max"].is_number_unsigned()) {
            info.max_context_window = model["context_max"].get<int64_t>();
        }
        if (model.contains("context") && model["context"].is_number_unsigned()) {
            info.extras["keyhole_auto_context"] = model["context"];
        }
        result.push_back(std::move(info));
    }
    return result;
}

}  // namespace lemon::backends::keyhole
