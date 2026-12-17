const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const source = fs.readFileSync(path.join(__dirname, '..', 'src', 'cpp', 'include', 'lemon', 'backends', 'keyhole', 'keyhole_args.h'), 'utf8');
const script = source.match(/serve_script = R"js\(\r?\n([\s\S]*?)\r?\n\)js";/)[1];
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'lemonade-keyhole-test-'));

function moduleFile(name, content) {
  const file = path.join(root, 'app', name);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, content);
}

try {
  moduleFile('common.mjs', 'export const KEYHOLE = process.env.MOCK_ROOT, DATA = KEYHOLE; export const engineExe = () => "engine";');
  moduleFile('cli.mjs', `
    export const startOf = name => ({ word: name, file: { id: name, shards: ["model"] } });
    export const choices = (start, { flags }) => ({ vars: flags, flags: [] });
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
      console.log(JSON.stringify({ program, args, shed: env.KEYHOLE_SHED }));
      return { child: { pid: 1 }, ended: Promise.resolve(1), stop() {} };
    };
  `);
  moduleFile('models/catalog.mjs', 'export const ITEMS = [];');
  moduleFile('models/download.mjs', 'export const present = () => true;');
  moduleFile('pc.mjs', 'export const parts = async () => ({});');
  moduleFile('settings.mjs', 'export const store = () => ({ get: () => ({}) });');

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
  const automatic = run('', ['--batch', '256']);
  assert.deepEqual(automatic.args.slice(0, 6), ['model', 'warm', '--batch', '256', '--ctx', '32768']);
  assert.equal(automatic.args[automatic.args.indexOf('--head') + 1], 'default');
  assert.equal(automatic.args[automatic.args.indexOf('--ram-gb') + 1], '24');
  assert.ok(!automatic.args.includes('--vram-gb'));
  const longContext = run('524288', ['--batch', '256']);
  assert.equal(longContext.args[longContext.args.indexOf('--ctx') + 1], '524288');
  console.log('Keyhole engine arguments: passed');
} finally {
  fs.rmSync(root, { recursive: true, force: true });
}
