#include "lemon/backends/keyhole/keyhole_args.h"
#include "lemon/backends/keyhole/keyhole_catalog.h"
#include "lemon/backends/keyhole/keyhole_progress.h"
#include "lemon/backends/keyhole/keyhole_tune_store.h"
#include "lemon/utils/recipe_arg_resolver.h"

#include <chrono>
#include <filesystem>
#include <fstream>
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
    expect(parse_serve_args("--faster-reading --drop-old-thinking --presence-penalty=1.5 --repetition-penalty 1.05") ==
               std::vector<std::string>({"--faster-reading", "--drop-old-thinking", "--presence-penalty", "1.5", "--repetition-penalty", "1.05"}),
           "new Keyhole serve options are accepted");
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
        {"name":"Model-Q8","size":60000000000,"installed":false,"context":65536,"context_max":131072,"ram_gb":null},
        {"name":"Qwen4-35B-A3B-UD-IQ2_XXS","size":23396782368,"installed":false,"context":131072,"context_max":524288,"ram_gb":8},
        {"name":"Qwen4-35B-A3B-GSQ-RCO-Q3_K","size":38375223776,"installed":false,"context":131072,"context_max":524288,"ram_gb":14},
        {"name":"NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS","size":38000000000,"installed":false,"context":32768,"context_max":262144,"ram_gb":24}
    ]})");
    const auto models = parse_catalog(catalog);
    expect(models.size() == 5, "all models are discovered");
    expect(models[0].model_name == "Model-Q4-Keyhole" && models[0].checkpoint() == "Model-Q4",
           "public and upstream names are distinct");
    expect(models[0].downloaded && !models[1].downloaded && models[0].size == 32.0,
           "downloaded status and size are preserved");
    expect(models[0].min_resident_gb == 16 && models[0].max_context_window == 524288 &&
               models[0].extra<int64_t>("keyhole_auto_context", 0) == 131072,
           "memory and context metadata are preserved");
    expect(models[2].checkpoint() == "Qwen4-35B-A3B-UD-IQ2_XXS" &&
               models[3].model_name == "Qwen4-35B-A3B-GSQ-RCO-Q3_K-Keyhole" &&
               models[3].min_resident_gb == 14 && models[3].max_context_window == 524288,
           "new unsloth and GSQ-RCO variants retain their metadata");
    expect(models[4].model_name == "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS-Keyhole" &&
               models[4].max_context_window == 262144,
           "NemoChonk models retain their context limit");
    for (const auto& invalid : {json::object(), json::parse(R"({"models":[{"name":"x"}]})"),
                                json::parse(R"({"models":[{"name":"x","size":1,"installed":false},{"name":"x","size":1,"installed":false}]})")}) {
        bool rejected = false;
        try { parse_catalog(invalid); } catch (const std::runtime_error&) { rejected = true; }
        expect(rejected, "invalid catalogs are rejected");
    }
    lemon::DownloadProgress progress;
    lemon::backends::keyhole::PullProgress pull;
    pull.update(json::parse(R"({"event":"start","file_count":3,"bytes_done":120,"bytes_total":350,"files":[
        {"index":1,"name":"model.gguf","how":"download","bytes":200,"bytes_done":20},
        {"index":2,"name":"vision.gguf","how":"present","bytes":100,"bytes_done":100},
        {"index":3,"name":"head.gguf","how":"make","bytes":50,"bytes_done":0}]})"), progress);
    expect(progress.total_files == 3 && progress.file_index == 1 &&
               progress.bytes_downloaded == 20 && progress.bytes_previously_downloaded == 20 &&
               progress.bytes_total == 200 && progress.total_download_size == 350 &&
               progress.overall_bytes_downloaded == 120,
           "start includes resumed and already-present bytes");
    pull.update(json::parse(R"({"event":"downloading","index":1,"file_count":3,"name":"model.gguf",
        "done":75,"total":200,"unit":"bytes","bytes_done":175,"bytes_total":350})"), progress);
    expect(progress.bytes_downloaded == 75 && progress.overall_bytes_downloaded == 175 &&
               progress.percent == 37, "download uses exact current and overall bytes");
    pull.update(json::parse(R"({"event":"checking","index":1,"file_count":3,"name":"model.gguf",
        "done":30,"total":200,"unit":"bytes","bytes_done":300,"bytes_total":350})"), progress);
    expect(progress.bytes_downloaded == 200 && progress.overall_bytes_downloaded == 300,
           "checking does not reset downloaded bytes");
    pull.update(json::parse(R"({"event":"making","index":3,"file_count":3,"name":"head.gguf",
        "done":2,"total":3,"unit":"tensors","bytes_done":300,"bytes_total":350})"), progress);
    expect(progress.file_index == 3 && progress.bytes_downloaded == 0 &&
               progress.bytes_total == 50 && progress.overall_bytes_downloaded == 300,
           "making tensors is not treated as downloaded bytes");
    pull.update(json::parse(R"({"event":"checking","index":3,"file_count":3,"name":"head.gguf",
        "done":25,"total":50,"unit":"bytes","bytes_done":300,"bytes_total":350})"), progress);
    expect(progress.bytes_downloaded == 0 && progress.overall_bytes_downloaded == 300,
           "checking a generated file does not count it before completion");
    pull.update(json::parse(R"({"event":"file_failed","index":3,"file_count":3,"name":"head.gguf",
        "message":"optional make failed","bytes_done":300,"bytes_total":350})"), progress);
    pull.update(json::parse(R"({"event":"done","exit_code":0,"file_count":3,
        "bytes_done":300,"bytes_total":350,"failed":["head.gguf"]})"), progress);
    expect(pull.finished() && progress.overall_bytes_downloaded == 300,
           "optional failure preserves actual byte count");
    bool rejected = false;
    try {
        lemon::backends::keyhole::PullProgress invalid;
        invalid.update(json::parse(R"({"event":"error","message":"disk full","exit_code":1})"), progress);
    } catch (const std::runtime_error& e) { rejected = std::string(e.what()) == "disk full"; }
    expect(rejected, "Keyhole pull errors are surfaced");
    rejected = false;
    try {
        lemon::backends::keyhole::PullProgress invalid;
        invalid.update(json::parse(R"({"event":"start","file_count":1,"bytes_done":0,"bytes_total":1,
            "files":[{"index":1,"name":"x","how":"download","bytes":1,"bytes_done":-1}]})"), progress);
    } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "invalid negative byte counts are rejected");
    namespace fs = std::filesystem;
    namespace keyhole = lemon::backends::keyhole;
    const auto temp = fs::temp_directory_path() /
        ("lemonade-keyhole-tune-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto tune_file = temp / "tune.json";
    const auto attempts = temp / "attempts";
    fs::create_directories(attempts);
    expect(!keyhole::has_tuning_state(tune_file, attempts), "no tuning state initially");
    std::ofstream(tune_file) << R"({"version":1,"entries":[]})";
    expect(!keyhole::has_tuning_state(tune_file, attempts), "empty tune file is not tuning state");
    std::ofstream(tune_file) << R"({"version":1,"entries":[{"model":"one"}]})";
    std::ofstream(attempts / "model-one.json") << "{}";
    std::ofstream(attempts / "unrelated.json") << "{}";
    expect(keyhole::has_tuning_state(tune_file, attempts), "saved tunes and attempts are detected");
    {
        keyhole::TuneFileLock lock(tune_file);
        rejected = false;
        try { keyhole::reset_tuning_state(tune_file, attempts); }
        catch (const std::runtime_error&) { rejected = true; }
        expect(rejected && fs::exists(tune_file), "a held Keyhole tune lock prevents reset");
    }
    keyhole::reset_tuning_state(tune_file, attempts);
    expect(!keyhole::has_tuning_state(tune_file, attempts) &&
               !fs::exists(tune_file) && !fs::exists(attempts / "model-one.json") &&
               fs::exists(attempts / "unrelated.json"),
           "reset clears saved tunes and attempts without deleting unrelated files");
    std::ofstream(attempts / "model-two.json") << "{}";
    expect(keyhole::has_tuning_state(tune_file, attempts), "an inconclusive attempt alone enables reset");
    std::ofstream(tune_file) << R"({"unexpected":true})";
    rejected = false;
    try { keyhole::reset_tuning_state(tune_file, attempts); }
    catch (const std::runtime_error&) { rejected = true; }
    expect(rejected && fs::exists(tune_file) && fs::exists(attempts / "model-two.json"),
           "an invalid tune file is preserved and reset fails");
    fs::remove_all(temp);
    return failures == 0 ? 0 : 1;
}
