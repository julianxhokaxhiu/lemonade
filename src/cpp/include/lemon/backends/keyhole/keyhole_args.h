#pragma once

#include "lemon/utils/custom_args.h"

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace lemon::backends::keyhole {

inline std::vector<std::string> parse_serve_args(const std::string& args) {
    static const std::set<std::string> valued = {
        "--batch", "--draft", "--head", "--moves", "--mtp", "--no-wait",
        "--picture-tokens", "--ple", "--presence-penalty", "--ram-gb",
        "--repetition-penalty", "--shed", "--shed-whole",
        "--shed-whole-tokens", "--stand", "--sure", "--trades", "--vision",
        "--vram-gb", "--wait-heaviest", "--wait-share", "--wanted"
    };
    static const std::set<std::string> switches = {
        "--drop-old-thinking", "--faster-reading", "--no-mtp", "--still"
    };
    static const std::set<std::string> reserved = {"--", "--ctx", "--models", "--name", "--port"};
    char quote = '\0';
    for (char c : args) {
        if (!quote && (c == '"' || c == '\'')) quote = c;
        else if (c == quote) quote = '\0';
    }
    if (quote) throw std::invalid_argument("Invalid Keyhole arguments: unmatched quote");
    const auto error = utils::validate_custom_args(args, reserved);
    if (!error.empty()) throw std::invalid_argument("Invalid Keyhole arguments: " + error);
    const auto tokens = utils::parse_custom_args(args);
    std::vector<std::string> result;
    std::set<std::string> seen;
    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto eq = tokens[i].find('=');
        const std::string flag = tokens[i].substr(0, eq);
        if (!valued.count(flag) && !switches.count(flag))
            throw std::invalid_argument("Invalid Keyhole argument: " + flag);
        if (!seen.insert(flag).second)
            throw std::invalid_argument("Duplicate Keyhole argument: " + flag);
        result.push_back(flag);
        if (valued.count(flag)) {
            std::string value;
            if (eq != std::string::npos) value = tokens[i].substr(eq + 1);
            else if (i + 1 < tokens.size() && tokens[i + 1].rfind("--", 0) != 0) value = tokens[++i];
            if (value.empty()) throw std::invalid_argument("Keyhole argument " + flag + " requires a value");
            result.push_back(value);
        } else if (eq != std::string::npos) {
            throw std::invalid_argument("Keyhole argument " + flag + " does not take a value");
        }
    }
    if (seen.count("--head") + seen.count("--mtp") + seen.count("--no-mtp") > 1)
        throw std::invalid_argument("Keyhole arguments --head, --mtp and --no-mtp are mutually exclusive");
    return result;
}

inline constexpr const char* serve_script = R"js(
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
(async () => {
    const [root, folder, name, port, ctx, ...extra] = process.argv.slice(1);
    const load = p => import(pathToFileURL(path.join(root, "app", p)).href);
    const { DATA, KEYHOLE, engineExe } = await load("common.mjs");
    const modular = fs.existsSync(path.join(root, "app", "cli", "plan.mjs"));
    const { startOf, choices } = await load(modular ? "cli/plan.mjs" : "cli.mjs");
    const { plan, served } = await load("engine/modes.mjs");
    const { take } = await load("engine/rig.mjs");
    const { launch } = await load("engine/serve.mjs");
    const { ITEMS } = await load("models/catalog.mjs");
    const { present } = await load("models/download.mjs");
    const { parts } = await load("pc.mjs");
    const { store } = await load("settings.mjs");
    const start = startOf(name), flags = { KEYHOLE_MODELS: folder, KEYHOLE_PORT: port };
    for (const [option, variable, value] of [
        ["--faster-reading", "KEYHOLE_READ16", "1"],
        ["--drop-old-thinking", "KEYHOLE_PRESERVE_THINKING", "0"],
        ["--presence-penalty", "KEYHOLE_PRESENCE_PENALTY"],
        ["--repetition-penalty", "KEYHOLE_REPETITION_PENALTY"]
    ]) {
        const index = extra.indexOf(option);
        if (index !== -1) {
            flags[variable] = value ?? extra[index + 1];
            extra.splice(index, value == null ? 2 : 1);
        }
    }
    if (ctx) flags.KEYHOLE_CTX = ctx;
    const shed = extra.indexOf("--shed");
    if (shed !== -1) flags.KEYHOLE_SHED = extra[shed + 1];
    const ram = extra.indexOf("--ram-gb");
    if (ram !== -1) flags.KEYHOLE_RAM_GB = extra[ram + 1];
    const kept = store(path.join(DATA, "settings.json"));
    const loads = modular ? (await load("engine/load.mjs")).loadsKept(kept.file) : undefined;
    const { vars, flags: settingsFlags } = choices(start, {
        flags, settings: kept.get(), pc: await parts(), loads
    });
    if (!start.file.shards.every(s => present(vars.KEYHOLE_MODELS, start.file, s)))
        throw new Error(`${start.file.id} is not in ${vars.KEYHOLE_MODELS}: keyhole-cli pull ${start.file.id} brings it`);
    const made = plan(start.word, vars, KEYHOLE, settingsFlags);
    if (made.error) throw new Error(made.error);
    for (const x of [...made.without, ...made.faster].map(id => ITEMS.find(i => i.id === id)))
        console.error(`${x.what} is not here${x.lack ? `, so ${x.lack}` : ", which writes faster"}: keyhole-cli pull ${start.file.id} brings it`);
    if (extra.some(x => ["--head", "--mtp", "--no-mtp"].includes(x))) {
        const head = made.args.indexOf("--head");
        if (head !== -1) made.args.splice(head, 2);
    }
    made.args.splice(2, 0, ...extra);
    const end = new AbortController();
    let run = null;
    for (const sign of ["SIGINT", "SIGTERM", "SIGHUP"]) process.on(sign, () => { end.abort(); run?.stop(); });
    const rig = await take(KEYHOLE, { signal: end.signal, told: who => who && console.error(`waiting for the rig: ${who}`) });
    if (!rig) return;
    const engine = [engineExe()];
    run = launch({ root: KEYHOLE, program: engine, args: served(made.args, vars, +port),
        env: { ...process.env, ...vars, ...made.env }, rig });
    if (end.signal.aborted) run.stop();
    const code = await run.ended;
    rig.release();
    if (!run.child.pid) throw new Error(`the engine could not be started: ${engine[0]}`);
    process.exitCode = end.signal.aborted ? 0 : code || 1;
})().catch(e => { console.error(e.message); process.exitCode = 1; });
)js";

}  // namespace lemon::backends::keyhole
