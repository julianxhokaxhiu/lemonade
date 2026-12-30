const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const source = fs.readFileSync(path.join(__dirname, '..', 'src', 'cpp', 'include', 'lemon', 'backends', 'keyhole', 'keyhole_args.h'), 'utf8');
const script = source.match(/serve_script = R"js\(\r?\n([\s\S]*?)\r?\n\)js";/)[1];
const tuneSource = fs.readFileSync(path.join(__dirname, '..', 'src', 'cpp', 'include', 'lemon', 'backends', 'keyhole', 'keyhole_tune.h'), 'utf8');
const tuneScript = tuneSource.match(/tune_script = R"js\(\r?\n([\s\S]*?)\r?\n\)js";/)[1];
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'lemonade-keyhole-test-'));

function moduleFile(name, content) {
  const file = path.join(root, 'app', name);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, content);
}

try {
  moduleFile('common.mjs', 'export const KEYHOLE = process.env.MOCK_ROOT, DATA = KEYHOLE; export const engineExe = () => "engine";');
  moduleFile('cli.mjs', `
    export const startOf = name => ({ word: name, file: { id: name, shards: [{ name: "model" }] } });
    export const choices = (start, { flags, loads }) => ({ vars: { ...flags, KEYHOLE_TUNED: process.env.KEYHOLE_TUNED,
      MOCK_LOADS: loads?.marker,
      ...(flags.KEYHOLE_RAM_GB === "12" && { KEYHOLE_RAM_ROOMS: "1" }) }, flags: [] });
  `);
  moduleFile('engine/modes.mjs', `
    export const plan = (word, vars) => ({
      args: ["model", "warm", "--ctx", vars.KEYHOLE_CTX || "32768", "--ram-gb", "24", "--head", "default", "--draft", "8"],
      env: {}, without: [], faster: []
    });
    export const served = (args, vars, port) => [...args, "--port", String(port)];
  `);
  moduleFile('engine/rig.mjs', 'export const take = async () => ({ release() {} });');
  moduleFile('engine/serve.mjs', `
    export const launch = ({ program, args, env }) => {
      console.log(JSON.stringify({ program, args, shed: env.KEYHOLE_SHED, rooms: env.KEYHOLE_RAM_ROOMS,
        loads: env.MOCK_LOADS, read16: env.KEYHOLE_READ16, preserve: env.KEYHOLE_PRESERVE_THINKING,
        presence: env.KEYHOLE_PRESENCE_PENALTY, repetition: env.KEYHOLE_REPETITION_PENALTY }));
      return { child: { pid: 1 }, ended: Promise.resolve(1), stop() {} };
    };
  `);
  moduleFile('models/catalog.mjs', 'export const ITEMS = []; export const where = folder => folder;');
  moduleFile('models/download.mjs', 'export const present = () => true;');
  moduleFile('pc.mjs', 'export const parts = async () => ({ gpu: { name: process.env.MOCK_GPU || "GPU", driver: process.env.MOCK_DRIVER || "driver" } });');
  moduleFile('settings.mjs', 'export const store = file => ({ file, get: () => ({}) });');
  moduleFile('version.mjs', 'export const VERSION = process.env.MOCK_VERSION || "0.1.23";');
  moduleFile('tune.mjs', `
    import fs from "node:fs";
    import path from "node:path";
    export const inspectTune = async ({ model }) => {
      if (process.env.MOCK_INSPECT_FAIL) return null;
      const stateFile = path.join(path.dirname(model), process.env.MOCK_MODEL + ".state");
      if (fs.existsSync(stateFile)) return JSON.parse(fs.readFileSync(stateFile, "utf8"));
      return { state: process.env.MOCK_STATE || "none", covers: process.env.MOCK_COVERS !== "false",
               entry: process.env.MOCK_STATE === "unverified" ? {} : null };
    };
  `);
  moduleFile('tune/command.mjs', `
    import fs from "node:fs";
    import path from "node:path";
    export const tuneCommand = async ({ file, args, check, env }) => {
      fs.appendFileSync(process.env.MOCK_TUNE_LOG, JSON.stringify({ model: file.id, args, check, rooms: env.KEYHOLE_RAM_ROOMS,
        loads: env.MOCK_LOADS, read16: env.KEYHOLE_READ16, presence: env.KEYHOLE_PRESENCE_PENALTY }) + "\\n");
      if (process.env.MOCK_FAIL) {
        const failure = process.env.MOCK_FAIL;
        if (failure === "signal") {
          process.kill(process.pid, "SIGTERM");
          await new Promise(resolve => setImmediate(resolve));
        }
        throw Object.assign(new Error(failure), failure === "engine" ? { told: true }
          : failure === "unexpected-exit" ? { stopped: false }
          : failure === "cancelled" ? { stopped: true, told: true }
          : failure === "signal" ? { told: true } : {});
      }
      const state = process.env.MOCK_OUTCOME === "forgotten" && check ? "none" : process.env.MOCK_OUTCOME;
      if (state && state !== "none") {
        fs.writeFileSync(path.join(process.env.MOCK_MODELS, file.id + ".state"),
          JSON.stringify({ state, covers: true, entry: {} }));
      } else if (process.env.MOCK_OUTCOME === "forgotten" && check) {
        fs.writeFileSync(path.join(process.env.MOCK_MODELS, file.id + ".state"),
          JSON.stringify({ state: "none", covers: true, entry: null }));
      } else if (process.env.MOCK_OUTCOME === "forgotten") {
        fs.writeFileSync(path.join(process.env.MOCK_MODELS, file.id + ".state"),
          JSON.stringify({ state: "tuned", covers: true, entry: {} }));
      }
    };
  `);

  function run(ctx, extra) {
    const result = spawnSync(process.execPath, ['-e', script, root, path.join(root, 'models'), 'test-model', '8123', ctx, ...extra], {
      encoding: 'utf8', env: { ...process.env, MOCK_ROOT: root },
    });
    assert.equal(result.status, 1, result.stderr);
    return JSON.parse(result.stdout);
  }

  const custom = run('8192', ['--ram-gb', '12', '--mtp', 'off', '--shed', '1000']);
  assert.deepEqual(custom.args, [
    'model', 'warm', '--ram-gb', '12', '--mtp', 'off', '--shed', '1000',
    '--ctx', '8192', '--ram-gb', '24', '--draft', '8', '--port', '8123',
  ]);
  assert.equal(custom.shed, '1000');
  assert.equal(custom.rooms, '1', 'explicit RAM budget reaches the memory planner');
  assert.equal(custom.loads, undefined, 'legacy planning API remains supported');
  moduleFile('cli/plan.mjs', fs.readFileSync(path.join(root, 'app', 'cli.mjs'), 'utf8'));
  moduleFile('engine/load.mjs', 'export const loadsKept = file => ({ marker: file.endsWith("settings.json") ? "saved-loads" : "wrong-file" });');
  const modern = run('', ['--faster-reading', '--drop-old-thinking', '--presence-penalty', '1.5', '--repetition-penalty', '1.05']);
  assert.equal(modern.loads, 'saved-loads');
  assert.equal(modern.read16, '1');
  assert.equal(modern.preserve, '0');
  assert.equal(modern.presence, '1.5');
  assert.equal(modern.repetition, '1.05');
  assert.ok(!modern.args.some(arg => ['--faster-reading', '--drop-old-thinking', '--presence-penalty', '--repetition-penalty'].includes(arg)));
  const automatic = run('', ['--batch', '256']);
  assert.equal(automatic.rooms, undefined, 'automatic RAM planning is preserved');
  assert.deepEqual(automatic.args.slice(0, 6), ['model', 'warm', '--batch', '256', '--ctx', '32768']);
  assert.equal(automatic.args[automatic.args.indexOf('--head') + 1], 'default');
  assert.equal(automatic.args[automatic.args.indexOf('--ram-gb') + 1], '24');
  assert.ok(!automatic.args.includes('--vram-gb'));
  const longContext = run('524288', ['--batch', '256']);
  assert.equal(longContext.args[longContext.args.indexOf('--ctx') + 1], '524288');

  const models = path.join(root, 'models');
  const attempts = path.join(root, 'attempts');
  const tuneLog = path.join(root, 'tune.log');
  fs.mkdirSync(models);
  fs.writeFileSync(path.join(models, 'model'), '');
  function tune(model, env = {}, extra = [], gpuConflict = '') {
    return spawnSync(process.execPath, ['-e', tuneScript, root, models, attempts, model, gpuConflict, ...extra], {
      encoding: 'utf8',
      env: { ...process.env, KEYHOLE_TUNED: '', MOCK_ROOT: root, MOCK_MODEL: model,
        MOCK_MODELS: models, MOCK_TUNE_LOG: tuneLog, ...env },
    });
  }
  function calls() {
    return fs.existsSync(tuneLog) ? fs.readFileSync(tuneLog, 'utf8').trim().split('\n').map(JSON.parse) : [];
  }
  assert.equal(tune('already', { MOCK_STATE: 'tuned' }).status, 0);
  assert.equal(tune('checked', { MOCK_STATE: 'checked' }).status, 0);
  assert.equal(tune('built-in', { MOCK_STATE: 'built-in' }).status, 0);
  assert.equal(tune('unsupported', { MOCK_COVERS: 'false' }).status, 0);
  assert.equal(tune('disabled', { KEYHOLE_TUNED: '0' }).status, 0);
  assert.equal(calls().length, 0);

  const deferred = tune('deferred', {}, [], 'other GPU model');
  assert.equal(deferred.status, 0);
  assert.match(deferred.stderr, /deferred.*other GPU model/);
  assert.equal(calls().length, 0, 'a resident GPU model prevents tuning');
  assert.ok(!fs.existsSync(path.join(attempts, 'model-deferred.json')), 'deferral is not remembered');
  assert.equal(tune('deferred', { MOCK_OUTCOME: 'tuned' }).status, 0);
  assert.equal(calls().filter(c => c.model === 'deferred').length, 1, 'tuning runs after the GPU model is unloaded');
  for (const state of ['tuned', 'checked', 'built-in']) {
    const saved = tune(`saved-${state}`, { MOCK_STATE: state }, [], 'other GPU model');
    assert.equal(saved.status, 0);
    assert.doesNotMatch(saved.stderr, /deferred/, `${state} does not require tuning`);
  }
  assert.equal(calls().length, 1, 'saved tunes remain reusable');
  fs.unlinkSync(tuneLog);

  assert.equal(tune('first', { MOCK_OUTCOME: 'tuned' }, ['--ram-gb', '12', '--no-mtp']).status, 0);
  assert.deepEqual(calls()[0].args, ['model', 'warm', '--ram-gb', '12', '--no-mtp',
    '--ctx', '32768', '--ram-gb', '24', '--draft', '8']);
  assert.equal(calls()[0].rooms, '1', 'tuning uses the same RAM planning as serving');
  assert.equal(calls()[0].loads, 'saved-loads');
  assert.equal(tune('first').status, 0);
  assert.equal(calls().length, 1, 'saved tune is reused');

  assert.equal(tune('inconclusive').status, 0);
  assert.equal(tune('inconclusive').status, 0);
  assert.equal(calls().length, 2, 'inconclusive model is attempted once');
  assert.equal(tune('another').status, 0);
  assert.equal(calls().length, 3, 'another model is tuned independently');
  assert.equal(tune('inconclusive', { MOCK_DRIVER: 'new-driver' }).status, 0);
  assert.equal(calls().length, 4, 'driver changes invalidate the attempt marker');
  assert.equal(tune('inconclusive', { MOCK_VERSION: '0.1.24' }).status, 0);
  assert.equal(calls().length, 5, 'backend updates invalidate the attempt marker');
  fs.writeFileSync(path.join(models, 'model'), 'updated');
  assert.equal(tune('inconclusive').status, 0);
  assert.equal(calls().length, 6, 'changed model files invalidate the attempt marker');

  assert.equal(tune('recheck', { MOCK_STATE: 'unverified', MOCK_OUTCOME: 'checked' }).status, 0);
  assert.equal(calls().at(-1).check, true, 'an unverified tune is rechecked');
  assert.equal(tune('forgotten', { MOCK_STATE: 'unverified', MOCK_OUTCOME: 'forgotten' }).status, 0);
  assert.deepEqual(calls().slice(-2).map(c => c.check), [true, false], 'forgotten tune is searched again');

  const failed = tune('failed', { MOCK_FAIL: 'battery' });
  assert.equal(failed.status, 1);
  assert.match(failed.stderr, /battery/);
  assert.equal(tune('failed').status, 0);
  assert.equal(calls().filter(c => c.model === 'failed').length, 2, 'battery refusals are retried');
  for (const failure of ['engine', 'unexpected-exit']) {
    assert.equal(tune(failure, { MOCK_FAIL: failure }).status, 1);
    assert.equal(tune(failure).status, 0);
    assert.equal(calls().filter(c => c.model === failure).length, 1, 'engine failures are remembered');
    assert.equal(tune(failure, { MOCK_DRIVER: 'updated-driver' }).status, 0);
    assert.equal(calls().filter(c => c.model === failure).length, 2, 'driver updates retry engine failures');
    assert.equal(tune(failure, { MOCK_VERSION: '0.1.24' }).status, 0);
    assert.equal(calls().filter(c => c.model === failure).length, 3, 'backend updates retry engine failures');
  }
  for (const refusal of ['busy', 'cancelled', 'signal']) {
    assert.equal(tune(refusal, { MOCK_FAIL: refusal }).status, 1);
    assert.equal(tune(refusal).status, 0);
    assert.equal(calls().filter(c => c.model === refusal).length, 2, 'busy refusals and cancellations are retried');
  }
  assert.equal(tune('reset-failure', { MOCK_FAIL: 'engine' }).status, 1);
  fs.unlinkSync(path.join(attempts, 'model-reset-failure.json'));
  assert.equal(tune('reset-failure').status, 0);
  assert.equal(calls().filter(c => c.model === 'reset-failure').length, 2, 'Retune permits another attempt');
  const noInspection = tune('no-inspection', { MOCK_INSPECT_FAIL: '1' });
  assert.equal(noInspection.status, 1);
  assert.match(noInspection.stderr, /could not inspect/);
  assert.equal(tune('modern-options', { MOCK_OUTCOME: 'tuned' }, ['--faster-reading', '--presence-penalty', '1.5']).status, 0);
  assert.equal(calls().at(-1).read16, '1');
  assert.equal(calls().at(-1).presence, '1.5');
  assert.ok(!calls().at(-1).args.includes('--faster-reading'));
  fs.unlinkSync(path.join(root, 'app', 'cli', 'plan.mjs'));
  assert.equal(tune('legacy-tune', { MOCK_OUTCOME: 'tuned' }).status, 0);
  assert.equal(calls().at(-1).loads, undefined, 'legacy tuning API remains supported');
  console.log('Keyhole engine arguments: passed');
} finally {
  fs.rmSync(root, { recursive: true, force: true });
}
