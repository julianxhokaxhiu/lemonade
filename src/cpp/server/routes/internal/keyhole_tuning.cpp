#include <lemon/utils/aixlog.hpp>

#include "lemon/backends/keyhole/keyhole_server.h"
#include "lemon/router.h"
#include "lemon/server/api_route.h"

namespace lemon {
namespace {

using json = nlohmann::json;
using ordered_json = nlohmann::ordered_json;

class KeyholeTuningRoute : public ApiRoute {
public:
    KeyholeTuningRoute(ServerContext& ctx, bool reset) : ApiRoute(ctx), reset_(reset) {}

    RouteSpec spec() const override {
        RouteSpec s;
        s.id = reset_ ? "internal.keyhole_tuning_reset" : "internal.keyhole_tuning";
        s.methods = {reset_ ? "POST" : "GET"};
        s.paths = {reset_ ? "keyhole/tuning/reset" : "keyhole/tuning"};
        s.prefixes = Prefixes::Internal;
        s.summary = reset_ ? "Reset Keyhole tuning" : "Read Keyhole tuning status";
        s.description = reset_
            ? "Unloads Keyhole models and removes shared Keyhole tunes and remembered attempts."
            : "Reports whether Keyhole has saved tunes or remembered attempts to reset.";
        RouteResponse response;
        response.format = ResponseFormat::Json;
        response.schema = ordered_json::parse(R"({
            "type": "object",
            "required": ["has_tuning"],
            "properties": {"has_tuning": {"type": "boolean", "description": "Whether tuning state remains."}}
        })");
        s.responses = {response};
        RouteExample example;
        example.format = ResponseFormat::Json;
        example.args = json::object();
        s.examples = {example};
        s.errors = {kUnexpectedException};
        s.quiet_log = !reset_;
        return s;
    }

    void handle(RouteRequest&, httplib::Response& res) override {
        try {
            if (reset_ && backends::keyhole::has_tuning_state()) {
                ctx_.router->unload_models_for_backend("keyhole", "vulkan");
                backends::keyhole::reset_tuning_state();
            }
            res.set_content(json{{"has_tuning", backends::keyhole::has_tuning_state()}}.dump(), "application/json");
        } catch (const std::exception& e) {
            LOG(ERROR, "Keyhole") << "Tuning operation failed: " << e.what() << std::endl;
            write_plain_error(res, kUnexpectedException, e.what());
        }
    }

private:
    bool reset_;
};

} // namespace

std::unique_ptr<ApiRoute> make_keyhole_tuning_route(ServerContext& ctx, bool reset) {
    return std::make_unique<KeyholeTuningRoute>(ctx, reset);
}

} // namespace lemon
