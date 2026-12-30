#pragma once

#include "lemon/utils/custom_args.h"

#include <nlohmann/json.hpp>

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace lemon::backends::hipfire {

inline std::vector<std::string> parse_serve_args(const std::string& args) {
    static const std::set<std::string> reserved = {
        "--", "--api-key-file", "--background", "--detach", "--foreground-child",
        "--help", "--idle-timeout", "--max-seq", "--model", "--no-prewarm",
        "--open", "--ui", "--version", "-d", "-h"
    };
    const auto error = utils::validate_custom_args(args, reserved);
    if (!error.empty()) throw std::invalid_argument("Invalid custom Hipfire arguments:\n" + error);
    return utils::parse_custom_args(args);
}

enum class Readiness { Waiting, Loading, Ready, Failed };

inline Readiness readiness(const nlohmann::json& health, const std::string& tag,
                           bool saw_loading, bool startup_grace_elapsed) {
    if (!health.is_object() || health.value("status", "") != "ok") {
        return Readiness::Waiting;
    }
    if (health.contains("model") && health["model"].is_string() &&
        health["model"].get<std::string>() == tag) {
        return Readiness::Ready;
    }
    if (health.contains("loading_model") && health["loading_model"].is_string()) {
        return Readiness::Loading;
    }
    return saw_loading || startup_grace_elapsed ? Readiness::Failed : Readiness::Waiting;
}

inline nlohmann::json prepare_request(const nlohmann::json& request, const std::string& tag) {
    if (!request.is_object()) throw std::invalid_argument("Hipfire request must be a JSON object");
    nlohmann::json body = request;
    body["model"] = tag;
    return body;
}

}  // namespace lemon::backends::hipfire
