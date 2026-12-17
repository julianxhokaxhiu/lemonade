#include "lemon/backends/keyhole/keyhole_server.h"

#include "lemon/backend_manager.h"
#include "lemon/backends/keyhole/keyhole.h"
#include "lemon/backends/keyhole/keyhole_args.h"
#include "lemon/backends/keyhole/keyhole_catalog.h"
#include "lemon/backends/keyhole/keyhole_progress.h"
#include "lemon/chat_context.h"
#include "lemon/runtime_config.h"
#include "lemon/server_process.h"
#include "lemon/utils/aixlog.hpp"
#include "lemon/utils/path_utils.h"
#include "lemon/utils/process_manager.h"

#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace fs = std::filesystem;

namespace lemon::backends {
namespace keyhole {
namespace {

constexpr const char* kBackend = "vulkan";
std::mutex model_mutex;

fs::path node() {
    return utils::path_from_utf8(BackendUtils::get_backend_binary_path(*spec(), kBackend));
}

fs::path root() {
#ifdef _WIN32
    return node().parent_path().parent_path();
#else
    return node().parent_path().parent_path().parent_path();
#endif
}

std::string models_dir() {
    return utils::path_to_utf8(utils::path_from_utf8(utils::get_cache_dir()) / "keyhole" / "models");
}

std::vector<std::string> cli_args(const std::vector<std::string>& args) {
    std::vector<std::string> result = {utils::path_to_utf8(root() / "app" / "cli.mjs")};
    result.insert(result.end(), args.begin(), args.end());
    result.insert(result.end(), {"--models", models_dir()});
    return result;
}

json catalog() {
    std::string output;
    const int rc = utils::ProcessManager::run_process_with_output(
        utils::path_to_utf8(node()), cli_args({"list", "--json"}),
        [&output](const std::string& line) { output += line + '\n'; return true; }, "", 60, false);
    if (rc != 0) throw std::runtime_error("Keyhole list failed with exit code " + std::to_string(rc));
    return json::parse(output);
}

bool downloaded(const std::string& name) {
    for (const auto& model : parse_catalog(catalog())) {
        if (model.checkpoint() == name) return model.downloaded;
    }
    throw std::runtime_error("Keyhole model not found: " + name);
}

class KeyholeOps : public BackendOps {
public:
    std::vector<ModelInfo> discover_models(const BackendOpsContext&) const override {
#if (!defined(_WIN32) && !defined(__linux__)) || (!defined(_M_X64) && !defined(__x86_64__))
        return {};
#else
        try {
            return parse_catalog(catalog());
        } catch (const std::exception& e) {
            LOG(WARNING, "Keyhole") << "Model discovery unavailable: " << e.what() << std::endl;
            return {};
        }
#endif
    }

    std::string resolve_checkpoint_path(const ModelInfo&, const CheckpointResolveContext& ctx) const override {
        return ctx.checkpoint;
    }

    bool is_downloaded(const ModelInfo& info, const BackendOpsContext&) const override {
        return downloaded(info.checkpoint());
    }

    std::optional<double> streaming_memory_pool_gb(const ModelInfo&, double system_ram_gb,
                                                    double) const override {
        if (system_ram_gb <= 0) return std::nullopt;
        return system_ram_gb;
    }

    void download_model(const ModelInfo& info, bool do_not_upgrade, DownloadProgressCallback progress,
                        const BackendOpsContext& ctx) const override {
        std::lock_guard<std::mutex> lock(model_mutex);
        auto* manager = BackendManager::global();
        if (!manager) throw std::runtime_error("Backend manager is unavailable");
        auto* config = RuntimeConfig::global();
        if (config && config->offline()) {
            if (downloaded(info.checkpoint())) return;
            throw std::runtime_error("Cannot pull a Keyhole model in offline mode");
        }
        manager->install_backend("keyhole", kBackend, false, nullptr, ctx.cancel.flag);
        if (do_not_upgrade && downloaded(info.checkpoint())) return;
        DownloadProgress state;
        state.file = info.checkpoint();
        bool cancelled = ctx.cancel.cancelled() || (progress && !progress(state));
        if (cancelled) throw std::runtime_error("Keyhole model operation cancelled");
        const int rc = utils::ProcessManager::run_process_with_output(
            utils::path_to_utf8(node()), cli_args({"pull", info.checkpoint()}),
            [&](const std::string& line) {
                LOG(INFO, "Keyhole") << line << std::endl;
                parse_pull_progress(line, state);
                cancelled = ctx.cancel.cancelled() || (progress && !progress(state));
                return !cancelled;
            }, "", 86400, true);
        if (cancelled) throw std::runtime_error("Keyhole model operation cancelled");
        if (rc != 0) throw std::runtime_error("Keyhole pull failed with exit code " + std::to_string(rc));
    }

    void remove_self_managed_model(const ModelInfo& info) const override {
        std::lock_guard<std::mutex> lock(model_mutex);
        const char* script = R"js(
const { pathToFileURL } = require("node:url");
const path = require("node:path");
(async () => {
    const [root, folder, name] = process.argv.slice(1);
    const load = p => import(pathToFileURL(path.join(root, "app", p)).href);
    const { FILES } = await load("models/catalog.mjs");
    if (!FILES.some(f => f.id === name)) throw new Error("Unknown Keyhole model: " + name);
    const { take } = await load("engine/rig.mjs");
    const { downloads } = await load("models/download.mjs");
    const rig = await take(root, { what: "delete model" });
    try { downloads({ folder: () => folder, tell: () => {} }).remove(name); }
    finally { rig.release(); }
})().catch(e => { console.error(e.message); process.exitCode = 1; });
)js";
        const int rc = utils::ProcessManager::run_process_with_output(
            utils::path_to_utf8(node()),
            {"-e", script, utils::path_to_utf8(root()), models_dir(), info.checkpoint()},
            [](const std::string& line) { LOG(INFO, "Keyhole") << line << std::endl; return true; },
            "", 60, true);
        if (rc != 0) throw std::runtime_error("Keyhole model deletion failed with exit code " + std::to_string(rc));
    }

    bool invalidates_cache_after_download() const override { return true; }
};

}  // namespace

std::unique_ptr<WrappedServer> create(const BackendContext& ctx) { return make_server<KeyholeServer>(ctx); }
const BackendSpec* spec() { return make_spec<KeyholeServer>(descriptor); }
const BackendOps* ops() { return single_ops<KeyholeOps>(); }

}  // namespace keyhole

KeyholeServer::KeyholeServer(const std::string& log_level, ModelManager* model_manager,
                             BackendManager* backend_manager)
    : WrappedServer("Keyhole", log_level, model_manager, backend_manager) {}

InstallParams KeyholeServer::get_install_params(const std::string&, const std::string& version) {
#if defined(_WIN32) && defined(_M_X64)
    const std::string platform = "windows-x64.zip";
#elif defined(__linux__) && defined(__x86_64__)
    const std::string platform = "linux-x64.tar.gz";
#else
    (void)version;
    throw std::runtime_error("Keyhole release binaries are available only for Windows and Linux x86-64");
#endif
#if (defined(_WIN32) && defined(_M_X64)) || (defined(__linux__) && defined(__x86_64__))
    const std::string bare = !version.empty() && version[0] == 'v' ? version.substr(1) : version;
    return {"iTroy0/Keyhole", "Keyhole-" + bare + "-" + platform, "", ""};
#endif
}

void KeyholeServer::load(const std::string&, const ModelInfo& info,
                         const RecipeOptions& options, bool do_not_upgrade) {
    chat_context_capacity_ = 0;
    const auto custom_args = keyhole::parse_serve_args(options.string_option("keyhole_args").value_or(""));
    if (!backend_manager_) throw std::runtime_error("Backend manager is unavailable");
    backend_manager_->install_backend("keyhole", keyhole::kBackend, false, nullptr, load_cancel_flag());
    if (!keyhole::downloaded(info.checkpoint())) {
        BackendOpsContext ctx;
        ctx.cancel.flag = load_cancel_flag();
        keyhole::ops()->download_model(info, do_not_upgrade, nullptr, ctx);
    }
    ServerCommand command;
    command.program = utils::path_to_utf8(keyhole::node());
    command.port = choose_port();
    std::string context;
    if (const auto size = options.int_option("ctx_size"); !ctx_size_is_auto() && size && *size > 0) {
        context = std::to_string(*size);
    }
    if (custom_args.empty()) {
        command.args = keyhole::cli_args({"serve", info.checkpoint(), "--port", std::to_string(command.port)});
        if (!context.empty()) command.args.insert(command.args.end(), {"--ctx", context});
    } else {
        command.args = {"-e", keyhole::serve_script, utils::path_to_utf8(keyhole::root()),
                        keyhole::models_dir(), info.checkpoint(), std::to_string(command.port), context};
        command.args.insert(command.args.end(), custom_args.begin(), custom_args.end());
    }
    command.ready_endpoint = "/health";
    start_server(std::make_unique<NativeProcess>(ProcessOutput{true, false}), command, 1800);
    chat_context_capacity_ = chat_context::model_capacity(
        read_context_metadata("/v1/models"), info.checkpoint(), "context_length");
    if (ctx_size_is_auto()) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        recipe_options_.set_option("ctx_size", chat_context_capacity_ > 0 ? chat_context_capacity_ : -1);
    }
}

json KeyholeServer::chat_completion(const json& request) {
    return forward_request("/v1/chat/completions", request);
}

void KeyholeServer::forward_streaming_request(const std::string& endpoint,
                                               const std::string& request_body,
                                               httplib::DataSink& sink, bool sse,
                                               long timeout_seconds,
                                               TelemetryCallback telemetry_callback) {
    if (endpoint != "/v1/chat/completions") {
        const std::string error = "data: {\"error\":{\"message\":\"Keyhole does not support this endpoint\",\"type\":\"unsupported_operation\"}}\n\n";
        sink.write(error.c_str(), error.size());
        sink.done();
        return;
    }
    WrappedServer::forward_streaming_request(endpoint, request_body, sink, sse, timeout_seconds,
                                             std::move(telemetry_callback));
}

}  // namespace lemon::backends
