#include "lemon/backends/keyhole/keyhole_args.h"
#include "lemon/backends/keyhole/keyhole_catalog.h"
#include "lemon/backends/keyhole/keyhole_progress.h"
#include "lemon/utils/recipe_arg_resolver.h"

#include <iostream>
#include <stdexcept>

int main() {
    using lemon::backends::keyhole::parse_catalog;
    using nlohmann::json;
    int failures = 0;
    const auto expect = [&](bool ok, const char* message) {
        if (!ok) {
            std::cerr << "FAIL: " << message << '\n';
            ++failures;
        }
    };
    using lemon::backends::keyhole::parse_serve_args;
    expect(parse_serve_args("--ram-gb=12 --head \"C:\\models\\my head.gguf\" --still") ==
               std::vector<std::string>({"--ram-gb", "12", "--head", "C:\\models\\my head.gguf", "--still"}),
           "engine arguments preserve values and normalize equals");
    const auto merged = lemon::utils::merge_custom_args("--ram-gb 12", "--ram-gb 24 --batch 128");
    const auto resolved = parse_serve_args(merged);
    expect(resolved == std::vector<std::string>({"--batch", "128", "--ram-gb", "12"}),
           "model arguments override backend arguments");
    for (const auto& invalid : {"--port 8080", "--ctx=4096", "--name foo", "--ram-gb",
                                "--batch --still", "--still=yes", "--unknown 1",
                                "--head 'unclosed", "--head x --no-mtp", "--batch 1 --batch 2"}) {
        bool rejected = false;
        try { parse_serve_args(invalid); } catch (const std::invalid_argument&) { rejected = true; }
        expect(rejected, "invalid engine arguments are rejected");
    }
    const auto catalog = json::parse(R"({"models":[
        {"name":"Model-Q4","size":32000000000,"installed":true,"context":131072,"context_max":524288,"ram_gb":16},
        {"name":"Model-Q8","size":60000000000,"installed":false,"context":65536,"context_max":131072,"ram_gb":null}
    ]})");
    const auto models = parse_catalog(catalog);
    expect(models.size() == 2, "both models are discovered");
    expect(models[0].model_name == "Model-Q4-Keyhole" && models[0].checkpoint() == "Model-Q4",
           "public and upstream names are distinct");
    expect(models[0].downloaded && !models[1].downloaded && models[0].size == 32.0,
           "downloaded status and size are preserved");
    expect(models[0].min_resident_gb == 16 && models[0].max_context_window == 524288 &&
               models[0].extra<int64_t>("keyhole_auto_context", 0) == 131072,
           "memory and context metadata are preserved");
    for (const auto& invalid : {json::object(), json::parse(R"({"models":[{"name":"x"}]})"),
                                json::parse(R"({"models":[{"name":"x","size":1,"installed":false},{"name":"x","size":1,"installed":false}]})")}) {
        bool rejected = false;
        try { parse_catalog(invalid); } catch (const std::runtime_error&) { rejected = true; }
        expect(rejected, "invalid catalogs are rejected");
    }
    lemon::DownloadProgress progress;
    expect(lemon::backends::keyhole::parse_pull_progress(
               "model-00001.gguf: 2.3 GB of 5.5 GB, 100 MB/s", progress),
           "download progress is parsed");
    expect(progress.file_index == 1 && progress.total_files == 0 &&
               progress.bytes_downloaded == 2300000000ULL && progress.bytes_total == 5500000000ULL,
           "file bytes are preserved without claiming a total job size");
    expect(lemon::backends::keyhole::parse_pull_progress("checking model-00001.gguf: 80%", progress) &&
               progress.file_index == 1 && progress.bytes_downloaded == 2300000000ULL &&
               progress.bytes_total == 0 && progress.percent == 0,
           "checking clears the current file download progress");
    expect(lemon::backends::keyhole::parse_pull_progress("vision.gguf: 0.1 GB of 0.9 GB", progress) &&
               progress.file_index == 2 && progress.bytes_downloaded == 100000000,
           "a new file advances the file index");
    expect(!lemon::backends::keyhole::parse_pull_progress("bad.gguf: 9 GB of 1 GB", progress) &&
               progress.file == "vision.gguf",
           "invalid progress does not change state");
    return failures == 0 ? 0 : 1;
}
