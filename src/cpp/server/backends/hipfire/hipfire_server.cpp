#include "lemon/backends/hipfire/hipfire_server.h"

#include "lemon/backend_manager.h"
#include "lemon/backends/hipfire/hipfire.h"
#include "lemon/backends/hipfire/hipfire_catalog.h"
#include "lemon/backends/hipfire/hipfire_progress.h"
#include "lemon/backends/hipfire/hipfire_protocol.h"
#include "lemon/error_types.h"
#include "lemon/runtime_config.h"
#include "lemon/server_process.h"
#include "lemon/system_info.h"
#include "lemon/utils/aixlog.hpp"
#include "lemon/utils/http_client.h"
#include "lemon/utils/json_utils.h"
#include "lemon/utils/path_utils.h"
#include "lemon/utils/process_manager.h"

#include <chrono>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace fs = std::filesystem;

namespace lemon::backends {
namespace hipfire {
namespace {

constexpr const char* kBackend = "rocm-stable";

std::string binary() {
    return BackendUtils::get_backend_binary_path(*spec(), kBackend);
}

std::vector<std::pair<std::string, std::string>> environment() {
    const fs::path home = utils::path_from_utf8(utils::get_cache_dir()) / "hipfire";
    std::vector<std::pair<std::string, std::string>> env = {
        {"HIPFIRE_HOME", utils::path_to_utf8(home)},
        {"HIPFIRE_MODELS_DIR", utils::path_to_utf8(home / "models")},
        {"HIPFIRE_KERNEL_CACHE", utils::path_to_utf8(home / "kernel-cache")},
    };
    if (const auto* config = RuntimeConfig::global(); config && config->offline()) {
        env.emplace_back("HIPFIRE_NO_REGISTRY_FETCH", "1");
    }
    return env;
}

std::string rocm_version() {
    const json versions = utils::JsonUtils::load_from_file(
        utils::get_resource_path("resources/backend_versions.json"));
    return versions.at("therock").at("version").get<std::string>();
}

std::string rocm_devel_root(bool allow_download, DownloadProgressCallback progress = nullptr) {
    const std::string arch = SystemInfo::get_rocm_arch();
    if (arch.empty()) throw std::runtime_error("Cannot detect an AMD ROCm GPU for Hipfire");
    return BackendUtils::ensure_rocm_devel_root(arch, rocm_version(), allow_download, progress);
}

json command_json(const std::vector<std::string>& args) {
    std::string output;
    const int rc = utils::ProcessManager::run_process_with_output(
        binary(), args,
        [&output](const std::string& line) {
            output += line;
            output += '\n';
            return true;
        }, "", 60, false, environment());
    if (rc != 0) {
        throw std::runtime_error("Hipfire catalog command failed with exit code " + std::to_string(rc));
    }
    return json::parse(output);
}

std::mutex local_mutex;
json local_catalog;
std::chrono::steady_clock::time_point local_checked;

json local_models() {
    std::lock_guard<std::mutex> lock(local_mutex);
    const auto now = std::chrono::steady_clock::now();
    if (local_catalog.is_null() || now - local_checked > std::chrono::seconds(2)) {
        local_catalog = command_json({"list", "--json"});
        local_checked = now;
    }
    return local_catalog;
}

void invalidate_local_models() {
    std::lock_guard<std::mutex> lock(local_mutex);
    local_catalog = nullptr;
}

bool downloaded(const std::string& tag) {
    const json local = local_models();
    if (!local.contains("registry") || !local["registry"].is_array()) {
        throw std::runtime_error("Invalid Hipfire local model list");
    }
    for (const auto& entry : local["registry"]) {
        if (entry.is_object() && entry.value("tag", "") == tag) {
            return entry.value("downloaded", false);
        }
    }
    return false;
}

void run_model_command(const std::vector<std::string>& args, DownloadProgressCallback progress,
                       const utils::CancelToken& cancel = {}) {
    DownloadProgress state;
    state.file = args.at(1);
    state.file_index = 1;
    bool cancelled = cancel.cancelled() || (progress && !progress(state));
    if (cancelled) throw std::runtime_error("Hipfire model operation cancelled");
    const int rc = utils::ProcessManager::run_process_with_output(
        binary(), args,
        [&](const std::string& line) {
            LOG(INFO, "Hipfire") << line << std::endl;
            parse_pull_progress(line, state);
            cancelled = cancel.cancelled() || (progress && !progress(state));
            return !cancelled;
        }, "", 86400, true, environment());
    invalidate_local_models();
    if (cancelled) throw std::runtime_error("Hipfire model operation cancelled");
    if (rc != 0) throw std::runtime_error("Hipfire model operation failed with exit code " + std::to_string(rc));
}

class HipfireOps : public BackendOps {
public:
    std::vector<ModelInfo> discover_models(const BackendOpsContext&) const override {
#ifndef __linux__
        return {};
#else
        try {
            return parse_catalog(command_json({"registry", "list", "--json"}), local_models());
        } catch (const std::exception& e) {
            LOG(WARNING, "Hipfire") << "Model discovery unavailable: " << e.what() << std::endl;
            return {};
        }
#endif
    }

    std::string resolve_checkpoint_path(const ModelInfo&,
                                        const CheckpointResolveContext& ctx) const override {
        return ctx.checkpoint;
    }

    bool is_downloaded(const ModelInfo& info, const BackendOpsContext&) const override {
        try {
            return downloaded(info.checkpoint());
        } catch (const std::exception& e) {
            LOG(WARNING, "Hipfire") << "Cannot check model " << info.checkpoint()
                                     << ": " << e.what() << std::endl;
            return false;
        }
    }

    void download_model(const ModelInfo& info, bool do_not_upgrade, DownloadProgressCallback progress,
                        const BackendOpsContext& ctx) const override {
        auto* config = RuntimeConfig::global();
        if (config && config->offline()) {
            if (downloaded(info.checkpoint())) return;
            throw std::runtime_error("Cannot pull a Hipfire model in offline mode");
        }
        auto* manager = BackendManager::global();
        if (!manager) throw std::runtime_error("Backend manager is unavailable");
        manager->install_backend("hipfire", kBackend, false, nullptr, ctx.cancel.flag);
        if (do_not_upgrade && downloaded(info.checkpoint())) return;
        std::vector<std::string> args = {"pull", info.checkpoint(), "--yes"};
        if (!do_not_upgrade) args.push_back("--force");
        run_model_command(args, progress, ctx.cancel);
    }

    void remove_self_managed_model(const ModelInfo& info) const override {
        run_model_command({"rm", info.checkpoint(), "--yes"}, nullptr);
    }

    bool invalidates_cache_after_download() const override { return true; }
    bool has_install_dependencies() const override { return true; }

    void install_dependencies(const std::string&, bool allow_download,
                              DownloadProgressCallback progress) const override {
        rocm_devel_root(allow_download, progress);
    }

    InstallCheck check_install(const std::string&, bool binary_found) const override {
        if (!binary_found) return {false, ""};
        try {
            rocm_devel_root(false);
            return {true, ""};
        } catch (const std::exception& e) {
            return {false, e.what()};
        }
    }
};

}  // namespace

std::unique_ptr<WrappedServer> create(const BackendContext& ctx) {
    return make_server<HipfireServer>(ctx);
}
const BackendSpec* spec() { return make_spec<HipfireServer>(descriptor); }
const BackendOps* ops() { return single_ops<HipfireOps>(); }

}  // namespace hipfire

HipfireServer::HipfireServer(const std::string& log_level, ModelManager* model_manager,
                             BackendManager* backend_manager)
    : WrappedServer("Hipfire", log_level, model_manager, backend_manager) {}

InstallParams HipfireServer::get_install_params(const std::string&, const std::string& version) {
#if !defined(__linux__) || !defined(__x86_64__)
    (void)version;
    throw std::runtime_error("Hipfire release binaries are available only for Linux x86-64");
#else
    const std::string arch = SystemInfo::get_rocm_arch();
    const std::string pack = (arch == "gfx1151" || arch == "gfx1201") ? arch : "gfx1100";
    return {"warpfront/hipfire", "hipfire-" + version + "-linux-rocm-" + pack + "-x64.tar.gz",
            "", ""};
#endif
}

void HipfireServer::load(const std::string& model_name, const ModelInfo& model_info,
                         const RecipeOptions& options, bool do_not_upgrade) {
#if !defined(__linux__) || !defined(__x86_64__)
    (void)model_name;
    (void)model_info;
    (void)options;
    (void)do_not_upgrade;
    throw std::runtime_error("Hipfire release binaries are available only for Linux x86-64");
#else
    const auto custom_args = hipfire::parse_serve_args(options.string_option("hipfire_args").value_or(""));
    if (!backend_manager_) throw std::runtime_error("Backend manager is unavailable");
    backend_manager_->install_backend("hipfire", hipfire::kBackend, false, nullptr, load_cancel_flag());
    if (!hipfire::downloaded(model_info.checkpoint())) {
        BackendOpsContext ctx;
        ctx.cancel.flag = load_cancel_flag();
        hipfire::ops()->download_model(model_info, do_not_upgrade, nullptr, ctx);
    }
    ServerCommand command;
    command.program = hipfire::binary();
    command.port = choose_port();
    command.args = {"serve", "--model", model_info.checkpoint(),
                    "127.0.0.1:" + std::to_string(command.port), "--idle-timeout", "0"};
    if (const auto size = options.int_option("ctx_size"); size && *size > 0) {
        command.args.insert(command.args.end(), {"--max-seq", std::to_string(*size)});
    }
    command.args.insert(command.args.end(), custom_args.begin(), custom_args.end());
    command.env = hipfire::environment();
    command.env.emplace_back("HIPFIRE_ROCM_PATH", hipfire::rocm_devel_root(false));
    command.ready_endpoint = "/health";
    start_server(std::make_unique<NativeProcess>(ProcessOutput{true, false}), command, 600);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(30);
    bool saw_loading = false;
    const auto started = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() < deadline) {
        if (load_cancelled() || !is_backend_alive()) {
            stop_server();
            throw std::runtime_error("Hipfire stopped or was cancelled while loading " + model_name);
        }
        const json health = forward_get_request("/health", 2);
        const auto state = hipfire::readiness(
            health, model_info.checkpoint(), saw_loading,
            std::chrono::steady_clock::now() - started > std::chrono::seconds(5));
        if (state == hipfire::Readiness::Ready) return;
        if (state == hipfire::Readiness::Loading) saw_loading = true;
        if (state == hipfire::Readiness::Failed) {
            stop_server();
            throw std::runtime_error("Hipfire failed to prewarm " + model_name + "; check server logs");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    stop_server();
    throw std::runtime_error("Hipfire timed out while loading " + model_name);
#endif
}

json HipfireServer::chat_completion(const json& request) {
    return forward_request("/v1/chat/completions", hipfire::prepare_request(request, checkpoint_));
}

json HipfireServer::responses(const json& request) {
    return forward_request("/v1/responses", hipfire::prepare_request(request, checkpoint_));
}

void HipfireServer::forward_streaming_request(const std::string& endpoint,
                                               const std::string& request_body,
                                               httplib::DataSink& sink, bool sse,
                                               long timeout_seconds,
                                               TelemetryCallback telemetry_callback) {
    if (endpoint != "/v1/chat/completions" && endpoint != "/v1/responses") {
        const std::string message = "data: {\"error\":{\"message\":\"Hipfire does not support this endpoint\",\"type\":\"unsupported_operation\"}}\n\n";
        sink.write(message.c_str(), message.size());
        sink.done();
        return;
    }
    json body = json::parse(request_body, nullptr, false);
    if (!body.is_object()) {
        const std::string message = "data: {\"error\":{\"message\":\"Invalid request body\",\"type\":\"invalid_request\"}}\n\n";
        sink.write(message.c_str(), message.size());
        sink.done();
        return;
    }
    WrappedServer::forward_streaming_request(endpoint, hipfire::prepare_request(body, checkpoint_).dump(), sink, sse, timeout_seconds,
                                             std::move(telemetry_callback));
}

}  // namespace lemon::backends
