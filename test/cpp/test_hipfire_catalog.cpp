#include "lemon/backends/hipfire/hipfire_catalog.h"
#include "lemon/backends/hipfire/hipfire_progress.h"
#include "lemon/backends/hipfire/hipfire_protocol.h"

#include <iostream>
#include <stdexcept>

using lemon::backends::hipfire::parse_catalog;
using nlohmann::json;

namespace {
int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}
}

int main() {
    using lemon::backends::hipfire::parse_serve_args;
    expect(parse_serve_args("--spec off --kv-mode q8 --swap-dir \"my path\"") ==
               std::vector<std::string>({"--spec", "off", "--kv-mode", "q8", "--swap-dir", "my path"}),
           "Hipfire serve arguments preserve flags and quoted values");
    for (const std::string& arg : {"--model=other", "--max-seq 1024", "--idle-timeout=5",
                                   "--no-prewarm", "--background", "-d", "--api-key-file key", "--"}) {
        bool rejected = false;
        try {
            parse_serve_args(arg);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        expect(rejected, "Lemonade-managed Hipfire serve argument is rejected");
    }

    lemon::DownloadProgress progress;
    expect(lemon::backends::hipfire::parse_pull_progress(
               "   42.37%  0.23/0.55 GB  25.1 MB/s  ETA 13s", progress),
           "Hipfire download progress is parsed");
    expect(progress.percent == 42 && progress.bytes_downloaded == 230000000 &&
               progress.bytes_total == 550000000 && !progress.complete,
           "downloaded bytes and total are reported without premature completion");
    expect(!lemon::backends::hipfire::parse_pull_progress("  Saved: model (0.55 GB)", progress) &&
               progress.percent == 42 && progress.bytes_downloaded == 230000000,
           "unrelated output does not overwrite progress");
    expect(!lemon::backends::hipfire::parse_pull_progress(
               "  101.00%  0.56/0.55 GB  25.1 MB/s", progress),
           "invalid progress is rejected");
    expect(lemon::backends::hipfire::parse_pull_progress(
               "  0.00%  0.00/0.00 GB  1.0 MB/s  ETA 1s", progress) &&
               progress.bytes_total == 0,
           "rounded small downloads still report their percentage");
    expect(lemon::backends::hipfire::parse_pull_progress(
               "  0.23 GB  25.1 MB/s", progress) &&
               progress.bytes_downloaded == 230000000 && progress.bytes_total == 0,
           "downloads without a known total report bytes");
    progress.file_index = 1;
    expect(lemon::backends::hipfire::parse_pull_progress(
               "  Fetching ple-q4 sidecar: model.ple-q4 (1.2 GB)", progress) &&
               progress.file == "model.ple-q4" && progress.file_index == 2 &&
               progress.bytes_downloaded == 0 && progress.bytes_total == 0 &&
               progress.percent == 0 && !progress.complete,
           "quiet sidecars are reported without claiming completion");
    expect(lemon::backends::hipfire::parse_pull_progress(
               "  Fetching head draft: model-head.mq4", progress) &&
               progress.file == "model-head.mq4" && progress.file_index == 3 &&
               progress.bytes_downloaded == 0 && progress.bytes_total == 0,
           "quiet head downloads are reported as separate files");

    const json registry = {
        {"models", {
            {"qwen3.5:4b", {{"arch_id", 5}, {"size_bytes", 2500000000LL}}},
            {"embed:small", {{"arch_id", 17}, {"size_gb", 1.0}}},
            {"image:small", {{"arch_id", 40}, {"size_gb", 2.0}}},
            {"unknown:small", {{"size_gb", 1.0}}}
        }}
    };
    const json local = {
        {"registry", json::array({
            {{"tag", "qwen3.5:4b"}, {"downloaded", true}},
            {{"tag", "embed:small"}, {"downloaded", false}}
        })}
    };
    const auto models = parse_catalog(registry, local);
    expect(models.size() == 1, "only supported chat models are returned");
    if (models.size() == 1) {
        expect(models[0].model_name == "qwen3.5-4b-Hipfire", "model name");
        expect(models[0].checkpoint() == "qwen3.5:4b", "checkpoint tag");
        expect(models[0].labels == std::vector<std::string>{"chat"}, "chat deployment label");
        expect(models[0].downloaded, "downloaded status");
        expect(models[0].size == 2.5, "model size");
    }

    bool invalid = false;
    try {
        parse_catalog(json::object(), local);
    } catch (const std::runtime_error&) {
        invalid = true;
    }
    expect(invalid, "malformed catalog is rejected");

    json collision = registry;
    collision["models"]["qwen3.5-4b"] = {{"arch_id", 5}};
    bool duplicate = false;
    try {
        parse_catalog(collision, local);
    } catch (const std::runtime_error&) {
        duplicate = true;
    }
    expect(duplicate, "conflicting names are rejected");

    using lemon::backends::hipfire::Readiness;
    using lemon::backends::hipfire::readiness;
    const json loading = {{"status", "ok"}, {"model", nullptr}, {"loading_model", "qwen3.5:4b"}};
    const json ready = {{"status", "ok"}, {"model", "qwen3.5:4b"}, {"loading_model", nullptr}};
    const json empty = {{"status", "ok"}, {"model", nullptr}, {"loading_model", nullptr}};
    expect(readiness(loading, "qwen3.5:4b", false, false) == Readiness::Loading,
           "loading is not ready");
    expect(readiness(ready, "qwen3.5:4b", true, false) == Readiness::Ready,
           "resident model is ready");
    expect(readiness(empty, "qwen3.5:4b", true, false) == Readiness::Failed,
           "failed prewarm is not ready");
    expect(readiness(empty, "qwen3.5:4b", false, false) == Readiness::Waiting,
           "startup grace permits prewarm to start");
    expect(readiness({{"status", "restarting"}}, "qwen3.5:4b", true, true) == Readiness::Waiting,
           "restarting daemon is not ready");
    const json request = {{"model", "Qwen-Hipfire"}, {"stream", true}};
    const json rewritten = lemon::backends::hipfire::prepare_request(request, "qwen3.5:4b");
    expect(rewritten["model"] == "qwen3.5:4b" && rewritten["stream"] == true &&
           request["model"] == "Qwen-Hipfire", "request model is rewritten without altering input");
    return failures == 0 ? 0 : 1;
}
