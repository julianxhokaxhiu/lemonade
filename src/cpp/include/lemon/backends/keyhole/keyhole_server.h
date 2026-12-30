#pragma once

#include "lemon/backends/backend_registry.h"
#include "lemon/backends/backend_utils.h"
#include "lemon/wrapped_server.h"

#include <utility>

namespace lemon::backends {

class KeyholeServer : public WrappedServer {
public:
    KeyholeServer(const std::string& log_level, ModelManager* model_manager,
                  BackendManager* backend_manager);
    static InstallParams get_install_params(const std::string& backend, const std::string& version);
    void set_tuning_gpu_conflict(std::string model) { tuning_gpu_conflict_ = std::move(model); }

    void load(const std::string& model_name, const ModelInfo& model_info,
              const RecipeOptions& options, bool do_not_upgrade = false) override;
    json chat_completion(const json& request) override;
    void forward_streaming_request(const std::string& endpoint, const std::string& request_body,
                                   httplib::DataSink& sink, bool sse = true,
                                   long timeout_seconds = 0,
                                   TelemetryCallback telemetry_callback = nullptr) override;

private:
    std::string tuning_gpu_conflict_;
};

namespace keyhole {
std::unique_ptr<WrappedServer> create(const BackendContext& ctx);
const BackendSpec* spec();
const BackendOps* ops();
bool has_tuning_state();
void reset_tuning_state();
constexpr uint32_t capabilities() { return capability_mask_of<KeyholeServer>(); }
}  // namespace keyhole
}  // namespace lemon::backends
