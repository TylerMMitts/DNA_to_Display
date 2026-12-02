// Dashboard screenshots for the portfolio page (presentation/portfolio_page/assets/agents/screens),
// taken from the running dashboard (python -m d2d dashboard) with headless Chrome over the
// DevTools protocol. Needs Node 22+ (built-in WebSocket) and Chrome. A throwaway browser
// profile is used; nothing is clicked that changes the workspace (the import pop-up is opened
// and the page is then left without choosing).
//     node code/session_scripts/dashboard_screens.js [dataset]
const { spawn } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

const DS = process.argv[2] || 'impc_bcm_raw';
const BASE = 'http://127.0.0.1:8765/';
const OUT = path.resolve(__dirname, '..', '..', 'presentation', 'portfolio_page', 'assets', 'agents', 'screens');
const CHROME = ['C:/Program Files/Google/Chrome/Application/chrome.exe',
                'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'].find(fs.existsSync);
const PORT = 9233;
// The home folder in paths shown on the Settings page; shown as ~ on a public page.
const HOME = os.homedir().replace(/\\/g, '\\\\');

const SHOTS = [
  ['01_pipeline', `?ds=${DS}#pipeline`, 960],
  ['02_images_drift', `?ds=${DS}#data`, 1500],
  ['03_new_dataset', `?ds=${DS}#new`, 1000],
  ['04_results_overview', `?ds=${DS}#results:overview`, 1050],
  ['05_results_traits', `?ds=${DS}#results:traits`, 1500],
  ['06_results_memorisation', `?ds=${DS}#results:memorisation`, 1250],
  ['07_results_baselines', `?ds=${DS}#results:baselines`, 1250],
  ['08_results_matching', `?ds=${DS}#results:matching`, 900],
  ['09_generate', `?ds=${DS}#generate`, 1050],
  ['10_train_where', `?ds=${DS}#new`, 960, `
     document.querySelector('#nName').value = 'maize_roots_2027';
     document.querySelector('#nPath').value = 'D:\\\\data\\\\maize_roots_2027';
     document.querySelector('#nGo').click();`],
  ['11_settings', `?ds=${DS}#settings`, 1000, `
     const re = new RegExp(${JSON.stringify(HOME)}, 'gi');
     for (const el of document.querySelectorAll('#main code, #main input')) {
       if (el.tagName === 'INPUT') { el.value = el.value.replace(re, '~'); el.placeholder = el.placeholder.replace(re, '~'); }
       else el.textContent = el.textContent.replace(re, '~');
     }`],
  ['12_results_model', `?ds=${DS}#results:model`, 1250],
  ['13_results_genes', `?ds=${DS}#results:genes`, 1500],
];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function main() {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'd2d_shots_'));
  const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
                                '--hide-scrollbars', '--no-first-run', '--window-size=1440,1000', 'about:blank']);
  try {
    let target;
    for (let i = 0; i < 50 && !target; i++) {
      try { target = (await (await fetch(`http://127.0.0.1:${PORT}/json`)).json()).find((t) => t.type === 'page'); }
      catch { await sleep(200); }
    }
    const ws = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise((r) => ws.addEventListener('open', r));
    let id = 0;
    const pending = new Map();
    ws.addEventListener('message', (e) => {
      const m = JSON.parse(e.data);
      if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
    });
    const send = (method, params = {}) => new Promise((r) => { const n = ++id; pending.set(n, r); ws.send(JSON.stringify({ id: n, method, params })); });
    await send('Page.enable');
    // Dark theme, the dashboard's default.
    for (const [name, url, h, js] of SHOTS) {
      await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: h, deviceScaleFactor: 1, mobile: false });
      await send('Page.navigate', { url: 'about:blank' });
      await sleep(200);
      await send('Page.navigate', { url: BASE + url });
      await sleep(5000);                          // the page fetches its data after load
      if (js) { await send('Runtime.evaluate', { expression: js }); await sleep(3000); }
      const shot = await send('Page.captureScreenshot', { format: 'png' });
      fs.writeFileSync(path.join(OUT, `${name}.png`), Buffer.from(shot.result.data, 'base64'));
      console.log('wrote', name);
    }
    ws.close();
  } finally {
    chrome.kill();
    await sleep(500);
    fs.rmSync(profile, { recursive: true, force: true });
  }
}
main().catch((e) => { console.error(e); process.exit(1); });
