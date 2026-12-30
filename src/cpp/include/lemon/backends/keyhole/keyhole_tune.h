#pragma once

namespace lemon::backends::keyhole {

inline constexpr const char* tune_script = R"js(
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const tick = setInterval(() => console.log("LEMONADE_KEYHOLE_TUNE_TICK"), 1000);
let stopping = false;
for (const signal of ["SIGINT", "SIGTERM", "SIGHUP"]) process.on(signal, () => { stopping = true; });
(async () => {
    const [root, folder, attempts, name, gpuConflict, ...extra] = process.argv.slice(1);
    const load = p => import(pathToFileURL(path.join(root, "app", p)).href);
    const { KEYHOLE, DATA, engineExe } = await load("common.mjs");
    const modular = fs.existsSync(path.join(root, "app", "cli", "plan.mjs"));
    const { startOf, choices } = await load(modular ? "cli/plan.mjs" : "cli.mjs");
    const { plan } = await load("engine/modes.mjs");
    const { where } = await load("models/catalog.mjs");
    const { parts } = await load("pc.mjs");
    const { store } = await load("settings.mjs");
    const { inspectTune } = await load("tune.mjs");
    const { tuneCommand } = await load("tune/command.mjs");
    const { VERSION } = await load("version.mjs");
    const start = startOf(name), pc = await parts();
    const flags = { KEYHOLE_MODELS: folder, KEYHOLE_CTX: "32768" };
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
    const shed = extra.indexOf("--shed");
    if (shed !== -1) flags.KEYHOLE_SHED = extra[shed + 1];
    const ram = extra.indexOf("--ram-gb");
    if (ram !== -1) flags.KEYHOLE_RAM_GB = extra[ram + 1];
    const kept = store(path.join(DATA, "settings.json"));
    const loads = modular ? (await load("engine/load.mjs")).loadsKept(kept.file) : undefined;
    const selected = choices(start, { flags, settings: kept.get(), pc, loads });
    const { vars } = selected;
    if (vars.KEYHOLE_TUNED === "0") {
        console.error("Keyhole automatic tuning skipped: KEYHOLE_TUNED=0");
        return;
    }
    delete vars.KEYHOLE_LORA;
    const engine = [engineExe()];
    const model = path.join(where(folder, start.file), start.file.shards[0].name);
    const inspect = () => inspectTune({ program: engine, model, env: { ...process.env, ...vars }, cwd: KEYHOLE });
    let status = await inspect();
    if (!status) throw new Error("could not inspect the model's tuning state");
    if (!status.covers) {
        console.error("Keyhole automatic tuning skipped: model is not supported");
        return;
    }
    const done = s => ["tuned", "checked", "built-in"].includes(s.state);
    const safe = encodeURIComponent(start.file.id).replace(/[!'()*]/g, c => "%" + c.charCodeAt(0).toString(16).toUpperCase());
    const marker = path.join(attempts, `model-${safe}.json`);
    if (done(status)) {
        fs.rmSync(marker, { force: true });
        console.error(`Keyhole automatic tuning skipped: ${status.state}`);
        return;
    }
    const shards = start.file.shards.map(shard => {
        const stat = fs.statSync(path.join(where(folder, start.file), shard.name));
        return [shard.name, stat.size, stat.mtimeMs];
    });
    const fingerprint = JSON.stringify({ model: start.file.id, version: VERSION, gpu: pc?.gpu?.name ?? null,
        driver: pc?.gpu?.driver ?? null, system: os.release(), tuneFile: vars.KEYHOLE_TUNE_FILE ?? null, shards });
    let previous = null;
    try { previous = fs.readFileSync(marker, "utf8"); }
    catch (e) { if (e.code !== "ENOENT") throw e; }
    if (previous === fingerprint) {
        console.error("Keyhole automatic tuning skipped: a previous attempt for this model failed or was inconclusive");
        return;
    }
    if (gpuConflict) {
        console.error(`Keyhole automatic tuning deferred: GPU model ${gpuConflict} is loaded; unload GPU models and reload this model to retry`);
        return;
    }
    const remember = () => {
        fs.mkdirSync(attempts, { recursive: true });
        const temporary = `${marker}.${process.pid}.tmp`;
        try {
            fs.writeFileSync(temporary, fingerprint);
            fs.renameSync(temporary, marker);
        } finally {
            fs.rmSync(temporary, { force: true });
        }
    };
    const made = plan(start.word, vars, KEYHOLE, selected.flags);
    if (made.error) throw new Error(made.error);
    if (extra.some(x => ["--head", "--mtp", "--no-mtp"].includes(x))) {
        const head = made.args.indexOf("--head");
        if (head !== -1) made.args.splice(head, 2);
    }
    made.args.splice(2, 0, ...extra);
    const run = async check => {
        console.error(`Keyhole automatic tuning ${check ? "re-check" : "started"} for ${start.file.id}`);
        try {
            await tuneCommand({ file: start.file, args: made.args, env: { ...process.env, ...vars, ...made.env },
                port: +(vars.KEYHOLE_PORT ?? 8080), engine, check });
        } catch (e) {
            // Keyhole tags engine errors; refusals and requested stops must remain retryable.
            if (!stopping && e.stopped !== true && (e.told || e.stopped === false)) remember();
            throw e;
        }
        const next = await inspect();
        if (!next) throw new Error("could not inspect the tuning result");
        return next;
    };
    const check = status.state === "unverified" && !!status.entry;
    status = await run(check);
    if (check && !done(status) && !status.entry) status = await run(false);
    if (done(status)) {
        fs.rmSync(marker, { force: true });
    } else {
        remember();
        console.error("Keyhole automatic tuning was inconclusive; this model will not be tuned again automatically");
    }
})().catch(e => { console.error(`Keyhole automatic tuning failed: ${e.message}`); process.exitCode = 1; })
  .finally(() => clearInterval(tick));
)js";

}  // namespace lemon::backends::keyhole
