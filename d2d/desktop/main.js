// DNA to Display desktop app (Windows, Linux, macOS).
//
// Two ways to run the pipeline behind the window:
//   - this computer (default when the DNA_to_Display project folder is here): d2d starts with
//     uv from the project's own Python environment, `python -m d2d dashboard`, and stops when
//     the app closes. The project folder is asked for once and remembered.
//   - Docker (computers without the project):
// the pipeline runs in a Docker container (image d2d:latest, d2d/docker/Dockerfile), the
// same on every OS; this app starts it, shows its dashboard in a window and stops it on quit.
//   - workspace: where d2d keeps datasets' state and results (a host folder, so it survives);
//   - models: the project's models folder (root segmenter, segmentation zoo weights);
//   - data folders: folders with the user's images and genotype tables, mounted read-only
//     at /data/0, /data/1, ... and passed as D2D_PATH_MAP so a path typed in the dashboard
//     (E:\Data\roots) is found inside the container.
// Settings live in <userData>/d2d-desktop.json. GPU: tried with --gpus all, without if that fails.
// `--smoke` (testing): start, check the dashboard answers and lists datasets, print, quit.
const { app, BrowserWindow, Menu, dialog, shell } = require('electron');
const { execFile, execFileSync, spawn } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');

const CONTAINER = 'd2d-desktop';
const SMOKE = process.argv.includes('--smoke');
const cfgPath = () => path.join(app.getPath('userData'), 'd2d-desktop.json');
let splash = null, win = null, cfg = null, dockerBin = 'docker', stopping = false, local = null, mode = 'docker';

function loadCfg() {
  const home = os.homedir();
  const defaults = {
    image: 'd2d:latest', port: 8765, mode: process.env.D2D_MODE || 'auto', project: process.env.D2D_PROJECT || '',
    workspace: path.join(home, 'DNA to Display', 'workspace'),
    models: process.env.D2D_MODELS || '',
    data: [process.env.D2D_DATA || home],
  };
  try { return { ...defaults, ...JSON.parse(fs.readFileSync(cfgPath(), 'utf8')) }; } catch { return defaults; }
}
function saveCfg() { fs.mkdirSync(path.dirname(cfgPath()), { recursive: true }); fs.writeFileSync(cfgPath(), JSON.stringify(cfg, null, 2)); }

function status(text, error = false) {
  if (SMOKE) console.log((error ? 'ERROR: ' : '') + text);
  if (splash && !splash.isDestroyed()) {
    splash.webContents.executeJavaScript(
      `(() => { const s = document.getElementById('status'); s.textContent = ${JSON.stringify(text)}; s.className = ${JSON.stringify(error ? 'err' : '')}; })()`).catch(() => {});
  }
}

function run(args, { timeout = 0 } = {}) {
  return new Promise(resolve => {
    execFile(dockerBin, args, { timeout, maxBuffer: 64 * 1024 * 1024, windowsHide: true }, (err, stdout, stderr) =>
      resolve({ ok: !err, out: String(stdout || ''), err: String(stderr || (err && err.message) || '') }));
  });
}

function findDocker() {
  const candidates = ['docker'];
  if (process.platform === 'win32') {
    candidates.push('C:\\Program Files\\Docker\\Docker\\resources\\bin\\docker.exe', 'E:\\Docker\\app\\resources\\bin\\docker.exe');
  } else if (process.platform === 'darwin') {
    candidates.push('/usr/local/bin/docker', '/opt/homebrew/bin/docker', '/Applications/Docker.app/Contents/Resources/bin/docker');
  } else {
    candidates.push('/usr/bin/docker', '/usr/local/bin/docker');
  }
  return candidates;
}

async function ensureDocker() {
  for (const c of findDocker()) {
    dockerBin = c;
    const r = await run(['version', '--format', '{{.Server.Version}}'], { timeout: 20000 });
    if (r.ok) return r.out.trim();
    if (/daemon|pipe|socket|connect/i.test(r.err)) {
      throw new Error('Docker is installed but not running. Start Docker Desktop, then open DNA to Display again.');
    }
  }
  throw new Error('Docker is needed to run the pipeline. Install Docker Desktop (docker.com), start it, then open DNA to Display again.');
}

async function ensureImage() {
  if ((await run(['image', 'inspect', cfg.image], { timeout: 20000 })).ok) return;
  // A packaged image next to the app (resources/d2d-image.tar) is loaded on first start.
  const tar = path.join(process.resourcesPath || __dirname, 'd2d-image.tar');
  if (fs.existsSync(tar)) {
    status('Loading the pipeline image (first start, a few minutes)');
    const r = await run(['load', '-i', tar]);
    if (r.ok) return;
    throw new Error('Could not load the pipeline image: ' + r.err.slice(0, 300));
  }
  throw new Error(`The pipeline image ${cfg.image} is missing. Build it from the repository: ` +
                  'docker build -f d2d/docker/Dockerfile -t d2d:latest .');
}

async function chooseFolders() {
  if (!cfg.models || !fs.existsSync(cfg.models)) {
    if (SMOKE) throw new Error('No models folder: set D2D_MODELS for a smoke test.');
    const r = await dialog.showOpenDialog({ title: 'Choose the models folder (DNA_to_Display/models)', properties: ['openDirectory'] });
    if (r.canceled || !r.filePaths.length) throw new Error('A models folder is needed (it holds the segmentation models).');
    cfg.models = r.filePaths[0];
  }
  fs.mkdirSync(cfg.workspace, { recursive: true });
  cfg.data = (cfg.data || []).filter(d => d && fs.existsSync(d));
  saveCfg();
}

const fwd = p => p.replace(/\\/g, '/');

async function startContainer() {
  await run(['rm', '-f', CONTAINER], { timeout: 30000 });
  const mounts = ['-v', `${cfg.workspace}:/workspace`, '-v', `${cfg.models}:/app/models`,
                  '-v', 'd2d-settings:/root/.d2d'];
  const map = [];
  cfg.data.forEach((d, i) => { mounts.push('-v', `${d}:/data/${i}:ro`); map.push(`${fwd(d)}=/data/${i}`); });
  const base = ['run', '-d', '--name', CONTAINER, '-p', `127.0.0.1:${cfg.port}:8765`, ...mounts,
                '-e', `D2D_PATH_MAP=${map.join(';')}`];
  status('Starting the pipeline container (GPU)');
  let r = await run([...base, '--gpus', 'all', cfg.image], { timeout: 120000 });
  cfg.gpu = r.ok;
  if (!r.ok) {
    status('No GPU available to Docker; starting on the CPU');
    await run(['rm', '-f', CONTAINER], { timeout: 30000 });
    r = await run([...base, cfg.image], { timeout: 120000 });
  }
  if (!r.ok) throw new Error('The container did not start: ' + r.err.slice(0, 400));
}

function get(urlPath) {
  return new Promise(resolve => {
    const req = http.get({ host: '127.0.0.1', port: cfg.port, path: urlPath, timeout: 3000 }, res => {
      let body = ''; res.on('data', c => { body += c; }); res.on('end', () => resolve({ status: res.statusCode, body }));
    });
    req.on('error', () => resolve(null)); req.on('timeout', () => { req.destroy(); resolve(null); });
  });
}

async function waitReady(seconds = 240) {
  for (let t = 0; t < seconds; t += 2) {
    const r = await get('/api/settings');
    if (r && r.status === 200) return;
    if (t % 10 === 0) status(`Waiting for the pipeline to answer (${t} s)`);
    if (mode === 'local') {
      if (local && local.exitCode !== null) throw new Error('The pipeline stopped while starting; see d2d-dashboard.log in ' + app.getPath('userData'));
      await new Promise(res => setTimeout(res, 2000));
      continue;
    }
    const st = await run(['inspect', '-f', '{{.State.Running}}', CONTAINER], { timeout: 10000 });
    if (st.ok && st.out.trim() === 'false') {
      const logs = await run(['logs', '--tail', '20', CONTAINER], { timeout: 10000 });
      throw new Error('The pipeline stopped while starting:\n' + (logs.out + logs.err).slice(-800));
    }
    await new Promise(res => setTimeout(res, 2000));
  }
  throw new Error('The pipeline did not answer within ' + seconds + ' s.');
}

async function stopContainer() {
  if (stopping) return;
  stopping = true;
  if (mode === 'local') { stopLocal(); return; }
  await run(['stop', '-t', '10', CONTAINER], { timeout: 30000 });
  await run(['rm', '-f', CONTAINER], { timeout: 30000 });
}

// ---- this computer: the project's own environment ------------------------------------------
const isProject = p => !!p && fs.existsSync(path.join(p, 'd2d', '__init__.py')) && fs.existsSync(path.join(p, 'pyproject.toml'));

function findUv() {
  const exe = process.platform === 'win32' ? 'uv.exe' : 'uv';
  const c = [path.join(process.resourcesPath || '', exe), path.join(os.homedir(), '.local', 'bin', exe),
             path.join(os.homedir(), '.cargo', 'bin', exe)];
  return c.find(f => f && fs.existsSync(f)) || 'uv';
}

async function findProject(ask) {
  const tries = [cfg.project, path.resolve(__dirname, '..', '..')];
  const hit = tries.find(isProject);
  if (hit) return hit;
  if (!ask) return null;
  const r = await dialog.showOpenDialog({ title: 'Choose the DNA_to_Display project folder', properties: ['openDirectory'] });
  if (r.canceled || !r.filePaths.length) return null;
  return isProject(r.filePaths[0]) ? r.filePaths[0] : null;
}

async function startLocal() {
  // A dashboard already answering on the port (started by hand) is reused, not duplicated.
  const up = await get('/api/settings');
  if (up && up.status === 200) { status('Using the pipeline already running on this computer'); return; }
  const uv = findUv();
  const log = fs.openSync(path.join(app.getPath('userData'), 'd2d-dashboard.log'), 'a');
  status('Starting the pipeline on this computer');
  local = spawn(uv, ['run', '--offline', '--locked', '--extra', 'segmentation', 'python', '-m', 'd2d', 'dashboard',
                     '--port', String(cfg.port)], { cwd: cfg.project, windowsHide: true, stdio: ['ignore', log, log],
                                                   detached: process.platform !== 'win32' });
  local.on('exit', code => { if (!stopping) status(`The pipeline stopped (exit ${code}); see d2d-dashboard.log`, true); });
}

function stopLocal() {
  if (!local || local.exitCode !== null) return;
  // Synchronous: the app may exit right after, and the server must not outlive it.
  try {
    if (process.platform === 'win32') execFileSync('taskkill', ['/pid', String(local.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' });
    else { try { process.kill(-local.pid); } catch { local.kill(); } }
  } catch { /* already gone */ }
}

function menu() {
  const tpl = [
    { label: 'File', submenu: [
      { label: 'Open workspace folder', click: () => shell.openPath(cfg.workspace) },
      { label: 'Add a data folder…', click: async () => {
        const r = await dialog.showOpenDialog({ title: 'Folder with images and genotype tables', properties: ['openDirectory'] });
        if (!r.canceled && r.filePaths.length) { cfg.data.push(r.filePaths[0]); saveCfg(); await restart(); }
      } },
      { label: 'Restart the pipeline', click: () => restart() },
      { type: 'separator' }, { role: 'quit' },
    ] },
    { role: 'editMenu' }, { role: 'viewMenu' },
    { label: 'Help', submenu: [{ label: 'Data folders the pipeline can read', click: () =>
        dialog.showMessageBox({ message: 'Data folders', detail: cfg.data.join('\n') + '\n\nType paths inside these folders in the dashboard.' }) }] },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(tpl));
}

async function restart() {
  stopping = false;
  if (win) win.loadFile(path.join(__dirname, 'splash.html'));
  await stopContainer(); stopping = false;
  if (mode === 'local') { await new Promise(r => setTimeout(r, 1500)); await startLocal(); } else await startContainer();
  await waitReady();
  if (win) win.loadURL(`http://127.0.0.1:${cfg.port}/`);
}

async function main() {
  cfg = loadCfg();
  if (!SMOKE) {
    splash = new BrowserWindow({ width: 560, height: 320, frame: true, resizable: false, title: 'DNA to Display' });
    splash.setMenuBarVisibility(false);
    splash.loadFile(path.join(__dirname, 'splash.html'));
  }
  try {
    const project = cfg.mode !== 'docker' ? await findProject(cfg.mode === 'local' || !SMOKE) : null;
    if (project) {
      mode = 'local';
      cfg.project = project; saveCfg();
      await startLocal();
      await waitReady();
    } else {
      const v = await ensureDocker();
      status(`Docker ${v}`);
      await chooseFolders();
      await ensureImage();
      await startContainer();
      await waitReady();
    }
  } catch (e) {
    status(e.message, true);
    if (SMOKE) {
      console.log('SMOKE FAIL');
      fs.writeFileSync(path.join(app.getPath('userData'), 'smoke.txt'), `SMOKE FAIL
${e.message}
`);
      await stopContainer(); app.exit(1); return;
    }
    await dialog.showMessageBox({ type: 'error', message: 'DNA to Display could not start', detail: e.message });
    app.quit();
    return;
  }
  if (SMOKE) {
    const ds = await get('/api/datasets');
    const page = await get('/');
    console.log(`dashboard ${page && page.status}, datasets ${ds && ds.status}: ${ds ? ds.body.slice(0, 300) : ''}`);
    console.log(`mode ${mode}${mode === 'docker' ? `, gpu ${cfg.gpu}` : `, project ${cfg.project}`}`);
    const verdict = page && page.status === 200 && ds && ds.status === 200 ? 'SMOKE OK' : 'SMOKE FAIL';
    console.log(verdict);
    fs.writeFileSync(path.join(app.getPath('userData'), 'smoke.txt'),
                     `${verdict}
mode ${mode}
dashboard ${page && page.status}
datasets ${ds && ds.status}
`);
    await stopContainer();
    app.exit(page && page.status === 200 ? 0 : 1);
    return;
  }
  menu();
  win = new BrowserWindow({ width: 1400, height: 900, title: 'DNA to Display', show: false });
  win.loadURL(`http://127.0.0.1:${cfg.port}/`);
  win.once('ready-to-show', () => { win.show(); if (splash) splash.destroy(); });
  win.on('closed', () => { win = null; });
}

app.whenReady().then(main);
app.on('window-all-closed', async () => { await stopContainer(); app.quit(); });
app.on('before-quit', async e => {
  if (!stopping) { e.preventDefault(); await stopContainer(); app.quit(); }
});
