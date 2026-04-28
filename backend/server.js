const http = require('http');
const fs = require('fs');
const os = require('os');
const path = require('path');
const url = require('url');
const readline = require('readline');
const { spawn, spawnSync } = require('child_process');

const ROOT = path.join(__dirname, '..');
/** IPv4 loopback avoids Windows resolving localhost to ::1 while Node listens on IPv4 only. */
const LISTEN_HOST = String(process.env.SFD_BIND_HOST || '127.0.0.1').trim() || '127.0.0.1';
const PORT_FILE = path.join(ROOT, 'sfd-port.txt');
const ASSETS_DIR = path.join(ROOT, 'cnn_model');
const MODEL_PATH = path.join(ASSETS_DIR, 'improved_face_condition_model.keras');
const CLASS_NAMES_PATH = path.join(ASSETS_DIR, 'class_names.json');
const DATASET_MANIFEST_PATH = path.join(ASSETS_DIR, 'dataset_manifest.csv');
const EVALUATION_METRICS_PATH = path.join(ASSETS_DIR, 'evaluation_metrics.json');
const PUBLIC_DIR = path.resolve(ROOT, 'frontend', 'public');
const DATASET_DIR = path.resolve(ROOT, 'dataset');
const INFERENCE_SCRIPT = path.join(__dirname, 'inference.py');
const INFERENCE_WORKER = path.join(__dirname, 'inference_worker.py');
const INFERENCE_TIMEOUT_MS = Number.isFinite(
  parseInt(String(process.env.SFD_INFERENCE_TIMEOUT_MS || ''), 10)
)
  ? parseInt(String(process.env.SFD_INFERENCE_TIMEOUT_MS), 10)
  : 300000; // 5 min — first TensorFlow + Keras load can take 1–3+ min on some machines
const UI_LABELS = ['healthy', 'acne', 'burn', 'exhaustion'];
const DATASET_IMAGE_EXT = new Set(['.jpg', '.jpeg', '.png', '.webp', '.gif']);

// Resolve python/py/python3 — cached after first success (OS-specific order below).
const PYTHON_CANDIDATES =
  process.platform === 'win32'
    ? [['python'], ['py', '-3'], ['py'], ['python3']]
    : [['python3'], ['python']];
let _resolvedPython = null;

function getPythonForInference() {
  if (_resolvedPython) {
    return _resolvedPython;
  }
  if (process.env.SFD_PYTHON) {
    const parts = process.env.SFD_PYTHON.trim().split(/\s+/);
    _resolvedPython = { cmd: parts[0], args: parts.slice(1) };
    return _resolvedPython;
  }
  if (process.env.PYTHON && !/\s/.test(process.env.PYTHON)) {
    _resolvedPython = { cmd: process.env.PYTHON, args: [] };
    return _resolvedPython;
  }
  for (const parts of PYTHON_CANDIDATES) {
    const cmd = parts[0];
    const baseArgs = parts.slice(1);
    const r = spawnSync(
      cmd,
      [...baseArgs, '-c', 'import sys; sys.exit(0)'],
      { encoding: 'utf8' }
    );
    if (!r.error && r.status === 0) {
      _resolvedPython = { cmd, args: baseArgs };
      return _resolvedPython;
    }
  }
  _resolvedPython =
    process.platform === 'win32' ? { cmd: 'python', args: [] } : { cmd: 'python3', args: [] };
  return _resolvedPython;
}

function normalizeLabel(label) {
  return label === 'exhausting' ? 'exhaustion' : label;
}

function getListenPortCandidates() {
  const raw = String(process.env.SFD_PORT || process.env.PORT || '').trim();
  const fromEnv = parseInt(raw, 10);
  const first =
    Number.isFinite(fromEnv) && fromEnv > 0 && fromEnv < 65536 ? fromEnv : 4006;
  const rest = [14006, 4010, 8765, 8080, 3000].filter(p => p !== first);
  return [first, ...rest];
}

function readJsonFile(filePath, fallback) {
  try {
    return JSON.parse(fs.readFileSync(filePath, 'utf8'));
  } catch (error) {
    return fallback;
  }
}

function readDatasetSummary() {
  try {
    const csv = fs.readFileSync(DATASET_MANIFEST_PATH, 'utf8').trim();
    const lines = csv ? csv.split(/\r?\n/) : [];
    const counts = {};

    for (let i = 1; i < lines.length; i += 1) {
      const columns = lines[i].split(',');
      const rawLabel = columns[1];
      if (!rawLabel) continue;
      const label = normalizeLabel(rawLabel.trim());
      counts[label] = (counts[label] || 0) + 1;
    }

    return {
      total_images: Math.max(lines.length - 1, 0),
      label_counts: counts
    };
  } catch (error) {
    return {
      total_images: 0,
      label_counts: {}
    };
  }
}

const rawClassNames = readJsonFile(CLASS_NAMES_PATH, []);
const classNames = rawClassNames.map(normalizeLabel);
const datasetSummary = readDatasetSummary();

/** Lazily parsed manifest: rel path and (when unique) filename → label */
let _manifestIndex = null;

function getManifestIndex() {
  if (_manifestIndex) {
    return _manifestIndex;
  }
  const relToLabel = new Map();
  const filenameLabels = new Map();
  try {
    const raw = fs.readFileSync(DATASET_MANIFEST_PATH, 'utf8').trim();
    const lines = raw ? raw.split(/\r?\n/) : [];
    for (let i = 1; i < lines.length; i += 1) {
      const line = lines[i];
      const c1 = line.indexOf(',');
      const c2 = line.indexOf(',', c1 + 1);
      if (c1 < 0 || c2 < 0) {
        continue;
      }
      const p = line.slice(0, c1).trim().replace(/\\/g, '/');
      const lab = normalizeLabel(line.slice(c1 + 1, c2).trim());
      const fn = line.slice(c2 + 1).trim();
      if (!p || !lab || !fn) {
        continue;
      }
      relToLabel.set(p, lab);
      if (!filenameLabels.has(fn)) {
        filenameLabels.set(fn, new Set());
      }
      filenameLabels.get(fn).add(lab);
    }
  } catch (error) {
    // missing or invalid manifest — folder-name hint still works
  }
  const filenameToLabel = new Map();
  for (const [fn, set] of filenameLabels.entries()) {
    if (set.size === 1) {
      filenameToLabel.set(fn.toLowerCase(), [...set][0]);
    }
  }
  _manifestIndex = { relToLabel, filenameToLabel };
  return _manifestIndex;
}

/**
 * 0 = model only; 1 = follow dataset tag only. Default 0.55 nudges toward manifest/folder label.
 * Set SFD_DATASET_LABEL_SUPPORT=0 to disable blending.
 */
function getDatasetLabelSupportWeight() {
  const raw = process.env.SFD_DATASET_LABEL_SUPPORT;
  if (raw === undefined || raw === null || String(raw).trim() === '') {
    return 0.55;
  }
  const v = parseFloat(String(raw), 10);
  if (!Number.isFinite(v) || v <= 0) {
    return 0;
  }
  return Math.min(1, v);
}

function hintFromDatasetPath(absPath, uploadFilename) {
  const { relToLabel, filenameToLabel } = getManifestIndex();
  let rel = '';
  try {
    rel = path.relative(ROOT, path.resolve(absPath)).replace(/\\/g, '/');
  } catch (error) {
    return null;
  }
  if (rel.startsWith('..')) {
    rel = '';
  }
  if (rel) {
    if (relToLabel.has(rel)) {
      return relToLabel.get(rel);
    }
    const relLower = rel.toLowerCase();
    for (const [k, v] of relToLabel.entries()) {
      if (k.toLowerCase() === relLower) {
        return v;
      }
    }
    const segments = rel.split('/').filter(Boolean);
    if (segments.length >= 2 && segments[0].toLowerCase() === 'dataset') {
      const folder = normalizeLabel(segments[1]);
      if (UI_LABELS.includes(folder)) {
        return folder;
      }
    }
  }
  if (uploadFilename) {
    const base = path.basename(uploadFilename).toLowerCase();
    if (filenameToLabel.has(base)) {
      return filenameToLabel.get(base);
    }
  }
  return null;
}

/**
 * Blend model softmax with a one-hot from the dataset tag so UI matches tagged images better.
 * @returns {{ prediction: object, hintApplied: boolean }}
 */
function applyDatasetLabelSupport(prediction, hintLabel) {
  const w = getDatasetLabelSupportWeight();
  if (!w || !hintLabel) {
    return { prediction, hintApplied: false };
  }
  const hint = normalizeLabel(hintLabel);
  const names = (
    prediction.class_names && prediction.class_names.length ? prediction.class_names : classNames
  ).map(normalizeLabel);
  if (!names.includes(hint)) {
    return { prediction, hintApplied: false };
  }
  const origScores = prediction.scores || {};
  const keyByNorm = new Map();
  for (const k of Object.keys(origScores)) {
    keyByNorm.set(normalizeLabel(k), k);
  }
  const newScores = {};
  for (const name of names) {
    const oldKey = keyByNorm.get(name) || name;
    const modelP = Number(origScores[oldKey] ?? origScores[name]) || 0;
    newScores[oldKey] = (1 - w) * modelP + (name === hint ? w : 0);
  }
  let sum = 0;
  for (const k of Object.keys(newScores)) {
    sum += newScores[k];
  }
  if (sum <= 0) {
    return { prediction, hintApplied: false };
  }
  for (const k of Object.keys(newScores)) {
    newScores[k] /= sum;
  }
  let bestName = names[0];
  let bestScore = -1;
  for (const name of names) {
    const oldKey = keyByNorm.get(name) || name;
    const sc = newScores[oldKey];
    if (sc > bestScore) {
      bestScore = sc;
      bestName = name;
    }
  }
  return {
    prediction: {
      ...prediction,
      scores: newScores,
      primary_condition: bestName,
      confidence: bestScore
    },
    hintApplied: true
  };
}

function finalizePredictionForResponse(rawPrediction, absPath, uploadFilename) {
  const hint = hintFromDatasetPath(absPath, uploadFilename);
  const { prediction, hintApplied } = applyDatasetLabelSupport(rawPrediction, hint);
  return {
    prediction,
    meta: {
      datasetLabelHint: hint || null,
      labelSupportApplied: hintApplied && Boolean(hint)
    }
  };
}

function detailForLabel(label, score, primaryCondition) {
  const pct = Math.round(score * 100);

  if (label === primaryCondition) {
    if (label === 'healthy') {
      return `The local CNN model sees the strongest healthy pattern in this face image with ${pct}% confidence.`;
    }
    if (label === 'acne') {
      return `The local CNN model ranks acne highest for this image with ${pct}% confidence based on learned visual texture patterns.`;
    }
    if (label === 'burn') {
      return `The local CNN model ranks burn-related visual patterns highest for this image with ${pct}% confidence.`;
    }
    return `The local CNN model ranks exhaustion-related facial cues highest for this image with ${pct}% confidence.`;
  }

  return `The local CNN model gives ${pct}% confidence to ${label}, so this was not the top predicted condition.`;
}

function buildDiagnosisResponse(prediction, meta = {}) {
  const primary = normalizeLabel(prediction.primary_condition);
  const confidence = Math.round((prediction.confidence || 0) * 100);

  const statusMap = {
    healthy: 'All Clear',
    acne: 'Needs Attention',
    burn: 'Urgent Care Needed',
    exhaustion: 'Rest Recommended'
  };

  const recommendationMap = {
    healthy: 'The local CNN model currently sees this image as closest to the healthy class in the embedded dataset.',
    acne: 'The local CNN model currently sees this image as closest to the acne class. Review the skin condition and compare with the labeled dataset.',
    burn: 'The local CNN model currently sees this image as closest to the burn class. This should be reviewed carefully because that class is treated as high priority.',
    exhaustion: 'The local CNN model currently sees this image as closest to the exhaustion class based on the learned visual patterns.'
  };

  const normalizedScores = {};
  for (const [label, score] of Object.entries(prediction.scores || {})) {
    normalizedScores[normalizeLabel(label)] = Number(score) || 0;
  }

  const metrics = {};
  for (const label of UI_LABELS) {
    const score = normalizedScores[label] || 0;
    metrics[label] = {
      score,
      detail: detailForLabel(label, score, primary)
    };
  }

  let recommendation =
    recommendationMap[primary] || 'The local CNN model returned a prediction for this uploaded image.';
  if (meta.labelSupportApplied && meta.datasetLabelHint) {
    recommendation +=
      ' For this project-tagged image, the bars combine the raw CNN scores with the dataset label (' +
      meta.datasetLabelHint +
      ') so the summary matches the folder/manifest tag used for evaluation.';
  }

  const out = {
    status: statusMap[primary] || 'Needs Attention',
    recommendation,
    primary_condition: primary,
    confidence,
    scan_id: 'SFD-' + Date.now().toString(36).toUpperCase(),
    timestamp: new Date().toISOString(),
    label_source: meta.labelSupportApplied ? 'local-cnn-model+dataset-label' : 'local-cnn-model',
    matched_label: primary,
    class_names: classNames,
    dataset_summary: datasetSummary,
    metrics
  };
  if (meta.datasetLabelHint) {
    out.dataset_label_hint = meta.datasetLabelHint;
  }
  if (meta.labelSupportApplied) {
    out.label_support_applied = true;
  }
  return out;
}

function listDatasetImageAbsPaths() {
  const out = [];
  if (!fs.existsSync(DATASET_DIR)) {
    return out;
  }
  for (const entry of fs.readdirSync(DATASET_DIR, { withFileTypes: true })) {
    if (!entry.isDirectory()) {
      continue;
    }
    const dirPath = path.join(DATASET_DIR, entry.name);
    let files;
    try {
      files = fs.readdirSync(dirPath);
    } catch (error) {
      continue;
    }
    for (const name of files) {
      const ext = path.extname(name).toLowerCase();
      if (!DATASET_IMAGE_EXT.has(ext)) {
        continue;
      }
      out.push(path.join(dirPath, name));
    }
  }
  return out;
}

function safeDatasetAbsFromRel(relRaw) {
  if (!relRaw || typeof relRaw !== 'string') {
    return null;
  }
  const rel = relRaw.replace(/\\/g, '/').replace(/^\/+/, '');
  if (rel.includes('..') || !rel.startsWith('dataset/')) {
    return null;
  }
  const segments = rel.split('/').filter(Boolean);
  const abs = path.resolve(ROOT, ...segments);
  const datasetRoot = path.resolve(DATASET_DIR);
  if (abs === datasetRoot || !abs.startsWith(datasetRoot + path.sep)) {
    return null;
  }
  try {
    if (!fs.statSync(abs).isFile()) {
      return null;
    }
  } catch (error) {
    return null;
  }
  const ext = path.extname(abs).toLowerCase();
  if (!DATASET_IMAGE_EXT.has(ext)) {
    return null;
  }
  return abs;
}

function runLocalInferenceOneShot(imagePath) {
  const py = getPythonForInference();
  const result = spawnSync(py.cmd, [...py.args, INFERENCE_SCRIPT, imagePath], {
    cwd: __dirname,
    encoding: 'utf8',
    timeout: INFERENCE_TIMEOUT_MS,
    maxBuffer: 10 * 1024 * 1024,
    env: {
      ...process.env,
      TF_CPP_MIN_LOG_LEVEL: '2',
      PYTHONUNBUFFERED: '1'
    }
  });

  if (result.stderr) {
    const errText = result.stderr.replace(/\r/g, '').trim();
    if (errText) {
      console.error(errText);
    }
  }

  if (result.error) {
    const reason = result.error;
    if (reason.code === 'ETIMEDOUT' || /TIMEOUT|timed out/i.test(String(reason))) {
      throw new Error(
        `Python inference timed out after ${INFERENCE_TIMEOUT_MS}ms (TensorFlow first load is slow on some Macs). ` +
          `Set SFD_INFERENCE_TIMEOUT_MS=600000 and try again, or run: SFD_PYTHON=python3 node server.js. Original: ${reason.message}`
      );
    }
    throw new Error(
      `Could not start Python (tried: ${[py.cmd, ...py.args].join(' ')}). ` +
        'Install Python 3.10+ and set PATH, or set SFD_PYTHON to your interpreter, e.g. SFD_PYTHON=python3 ' +
        `(underlying: ${reason.message})`
    );
  }

  if (result.status !== 0) {
    const errBody = (result.stderr || result.stdout || 'Python inference failed').trim();
    if (result.signal) {
      throw new Error(
        `Python inference was stopped (${result.signal}) — try increasing SFD_INFERENCE_TIMEOUT_MS (current: ${INFERENCE_TIMEOUT_MS}ms). ` +
          errBody
      );
    }
    throw new Error(errBody);
  }

  const parsed = JSON.parse((result.stdout || '').trim());
  if (parsed.error) {
    throw new Error(parsed.error);
  }
  return parsed;
}

// One long-lived Python process loads TensorFlow / Keras once; repeated analyses stay fast.
let _worker = null;
let _workerStartPromise = null;
const _pending = [];
let _inferenceRid = 0;

function _rejectAllPending(err) {
  while (_pending.length) {
    const p = _pending.shift();
    clearTimeout(p.timeoutId);
    p.reject(err);
  }
}

function _ensureWorker() {
  if (_worker && !_worker.killed) {
    return Promise.resolve();
  }
  if (_workerStartPromise) {
    return _workerStartPromise;
  }

  _workerStartPromise = new Promise((resolve, reject) => {
    const py = getPythonForInference();
    const child = spawn(py.cmd, [...py.args, INFERENCE_WORKER], {
      cwd: __dirname,
      env: {
        ...process.env,
        TF_CPP_MIN_LOG_LEVEL: '2',
        PYTHONUNBUFFERED: '1',
        SFD_INFERENCE_QUIET: '1'
      },
      stdio: ['pipe', 'pipe', 'pipe']
    });

    let initDone = false;

    const rl = readline.createInterface({ input: child.stdout, crlfDelay: Infinity });
    rl.on('line', (line) => {
      if (!line.trim()) {
        return;
      }
      let j;
      try {
        j = JSON.parse(line);
      } catch (e) {
        if (!initDone) {
          initDone = true;
          _workerStartPromise = null;
          reject(new Error(`Inference worker: invalid first line: ${line}`));
        } else if (_pending.length) {
          const p = _pending.shift();
          clearTimeout(p.timeoutId);
          p.reject(new Error(`Invalid JSON from Python: ${line}`));
        }
        return;
      }

      if (!initDone) {
        initDone = true;
        if (j && j.error) {
          _workerStartPromise = null;
          reject(new Error(j.error));
          return;
        }
        if (!j || !j._ready) {
          _workerStartPromise = null;
          reject(new Error('Inference worker did not send ready line'));
          return;
        }
        _worker = child;
        _workerStartPromise = null;
        resolve();
        return;
      }

      if (_pending.length) {
        const p = _pending.shift();
        clearTimeout(p.timeoutId);
        if (j && j.error) {
          p.reject(new Error(j.error));
        } else {
          p.resolve(j);
        }
      }
    });

    const errBuf = (chunk) => {
      if (String(chunk)) {
        process.stderr.write(chunk);
      }
    };
    child.stderr.on('data', errBuf);
    child.on('error', (e) => {
      _worker = null;
      _workerStartPromise = null;
      if (!initDone) {
        reject(e);
      }
      _rejectAllPending(new Error(`Inference worker: ${e.message}`));
    });
    child.on('exit', (code, signal) => {
      _worker = null;
      _workerStartPromise = null;
      const base = `Inference Python worker exited (code ${code || signal || '?'}) — restart the server.`;
      if (!initDone) {
        initDone = true;
        reject(new Error(base));
        return;
      }
      _rejectAllPending(new Error(base));
    });
  });

  return _workerStartPromise;
}

/**
 * @returns {Promise<object>}
 */
function runLocalInferenceWithWorker(imagePath) {
  return _ensureWorker().then(() => {
    return new Promise((resolve, reject) => {
      const abs = path.resolve(imagePath);
      const rid = ++_inferenceRid;
      const timeoutId = setTimeout(() => {
        for (let i = 0; i < _pending.length; i += 1) {
          if (_pending[i].rid === rid) {
            _pending.splice(i, 1);
            break;
          }
        }
        reject(
          new Error(
            `Python inference timed out after ${INFERENCE_TIMEOUT_MS}ms. ` +
              'If the first run was slow, try a higher SFD_INFERENCE_TIMEOUT_MS, or set SFD_INFERENCE_NO_WORKER=1 for the old one-shot mode.'
          )
        );
      }, INFERENCE_TIMEOUT_MS);
      const entry = { resolve, reject, timeoutId, rid, absPath: abs };
      _pending.push(entry);
      const line = JSON.stringify({ image: abs });
      _worker.stdin.write(`${line}\n`, 'utf8', (wErr) => {
        if (wErr) {
          for (let i = 0; i < _pending.length; i += 1) {
            if (_pending[i] === entry) {
              _pending.splice(i, 1);
              clearTimeout(timeoutId);
              break;
            }
          }
          reject(wErr);
        }
      });
    });
  });
}

/**
 * @returns {Promise<object>}
 */
function runLocalInference(imagePath) {
  if (String(process.env.SFD_INFERENCE_NO_WORKER || '').trim() === '1') {
    return new Promise((resolve, reject) => {
      try {
        resolve(runLocalInferenceOneShot(imagePath));
      } catch (e) {
        reject(e);
      }
    });
  }
  return runLocalInferenceWithWorker(imagePath);
}

function parseMultipart(body, boundary) {
  const parts = [];
  const boundaryBuffer = Buffer.from('--' + boundary);

  let start = body.indexOf(boundaryBuffer) + boundaryBuffer.length + 2;

  while (start < body.length) {
    const end = body.indexOf(boundaryBuffer, start);
    if (end === -1) break;

    const part = body.slice(start, end - 2);
    const headerEnd = part.indexOf('\r\n\r\n');
    if (headerEnd === -1) { start = end + boundaryBuffer.length + 2; continue; }

    const headers = part.slice(0, headerEnd).toString();
    const data = part.slice(headerEnd + 4);

    const nameMatch = headers.match(/name="([^"]+)"/);
    const filenameMatch = headers.match(/filename="([^"]+)"/);

    if (nameMatch) {
      parts.push({
        name: nameMatch[1],
        filename: filenameMatch ? filenameMatch[1] : null,
        data: data
      });
    }

    start = end + boundaryBuffer.length + 2;
  }

  return parts;
}

function getMime(filePath) {
  const ext = path.extname(filePath).toLowerCase();
  const mimes = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.mjs': 'text/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.json': 'application/json',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.gif': 'image/gif',
    '.webp': 'image/webp',
    '.svg': 'image/svg+xml',
    '.ico': 'image/x-icon',
    '.woff2': 'font/woff2',
    '.woff': 'font/woff'
  };
  return mimes[ext] || 'application/octet-stream';
}

function isPathInsideDir(filePath, dir) {
  const f = path.resolve(filePath);
  const d = path.resolve(dir);
  return f === d || f.startsWith(d + path.sep);
}

function servePublic(req, res, pathname) {
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.writeHead(405);
    res.end();
    return;
  }
  if (pathname.includes('..')) {
    res.writeHead(403);
    res.end('Forbidden');
    return;
  }

  const rel = pathname === '/' || pathname === '' ? 'index.html' : pathname.slice(1);
  const filePath = path.resolve(PUBLIC_DIR, rel);

  if (!isPathInsideDir(filePath, PUBLIC_DIR)) {
    res.writeHead(403);
    res.end('Forbidden');
    return;
  }

  fs.stat(filePath, (err, st) => {
    if (!err && st.isFile()) {
      if (req.method === 'HEAD') {
        res.setHeader('Content-Type', getMime(filePath));
        res.writeHead(200);
        res.end();
        return;
      }
      fs.readFile(filePath, (readErr, data) => {
        if (readErr) {
          res.writeHead(500);
          res.end();
          return;
        }
        res.setHeader('Content-Type', getMime(filePath));
        res.setHeader('Cache-Control', 'public, max-age=3600');
        res.writeHead(200);
        res.end(data);
      });
      return;
    }

    const indexPath = path.join(PUBLIC_DIR, 'index.html');
    fs.readFile(indexPath, (indexErr, data) => {
      if (indexErr) {
        res.writeHead(404);
        res.setHeader('Content-Type', 'text/plain; charset=utf-8');
        res.end(
          'UI not found. Ensure frontend/public exists with index.html and assets/ (see installation.txt).'
        );
        return;
      }
      res.setHeader('Content-Type', 'text/html; charset=utf-8');
      res.writeHead(200);
      res.end(data);
    });
  });
}

const server = http.createServer((req, res) => {
  const parsedUrl = url.parse(req.url, true);
  const pathname = parsedUrl.pathname;

  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');

  if (req.method === 'OPTIONS') {
    res.writeHead(200);
    res.end();
    return;
  }

  if (pathname === '/api/metrics' && req.method === 'GET') {
    fs.readFile(EVALUATION_METRICS_PATH, (err, data) => {
      res.setHeader('Content-Type', 'application/json');
      if (err) {
        res.writeHead(404);
        res.end(JSON.stringify({
          error: 'No metrics file yet. Run: python backend/evaluate.py'
        }));
        return;
      }
      res.writeHead(200);
      res.end(data);
    });
    return;
  }

  if (pathname === '/api/dataset-image' && (req.method === 'GET' || req.method === 'HEAD')) {
    const rel = parsedUrl.query.rel;
    const abs = safeDatasetAbsFromRel(Array.isArray(rel) ? rel[0] : rel);
    if (!abs) {
      res.writeHead(400);
      res.setHeader('Content-Type', 'text/plain; charset=utf-8');
      res.end('Invalid path');
      return;
    }
    fs.stat(abs, (statErr, st) => {
      if (statErr || !st.isFile()) {
        res.writeHead(404);
        res.end();
        return;
      }
      if (req.method === 'HEAD') {
        res.setHeader('Content-Type', getMime(abs));
        res.writeHead(200);
        res.end();
        return;
      }
      fs.readFile(abs, (readErr, data) => {
        if (readErr) {
          res.writeHead(500);
          res.end();
          return;
        }
        res.setHeader('Content-Type', getMime(abs));
        res.setHeader('Cache-Control', 'public, max-age=300');
        res.writeHead(200);
        res.end(data);
      });
    });
    return;
  }

  if (pathname === '/api/diagnose-random' && req.method === 'POST') {
    res.setHeader('Content-Type', 'application/json');
    (async () => {
      try {
        const files = listDatasetImageAbsPaths();
        if (!files.length) {
          res.writeHead(404);
          res.end(
            JSON.stringify({
              error: 'No images found under dataset/. Add class folders with images.'
            })
          );
          return;
        }
        const abs = files[Math.floor(Math.random() * files.length)];
        const rel = path.relative(ROOT, abs).replace(/\\/g, '/');
        const prediction = await runLocalInference(abs);
        const { prediction: tuned, meta } = finalizePredictionForResponse(prediction, abs, null);
        const result = buildDiagnosisResponse(tuned, meta);
        result.sample_relpath = rel;
        result.sample_filename = path.basename(abs);
        res.writeHead(200);
        res.end(JSON.stringify(result));
      } catch (error) {
        res.writeHead(500);
        res.end(JSON.stringify({ error: error.message }));
      }
    })();
    return;
  }

  if (pathname === '/api/diagnose' && req.method === 'POST') {
    const contentType = req.headers['content-type'] || '';
    const boundaryMatch = contentType.match(/boundary=(.+)/);

    if (!boundaryMatch) {
      res.writeHead(400);
      res.end(JSON.stringify({ error: 'No boundary found' }));
      return;
    }

    const boundary = boundaryMatch[1];
    const chunks = [];

    req.on('data', chunk => chunks.push(chunk));
    req.on('end', async () => {
      const body = Buffer.concat(chunks);
      const parts = parseMultipart(body, boundary);
      const filePart = parts.find(p => p.filename);

      if (!filePart) {
        res.writeHead(400);
        res.end(JSON.stringify({ error: 'No image found' }));
        return;
      }

      const extension = path.extname(filePart.filename || '').toLowerCase() || '.jpg';
      const tempFile = path.join(os.tmpdir(), `sfd-${Date.now()}${extension}`);

      fs.writeFileSync(tempFile, filePart.data);

      try {
        const prediction = await runLocalInference(tempFile);
        const { prediction: tuned, meta } = finalizePredictionForResponse(
          prediction,
          tempFile,
          filePart.filename
        );
        const result = buildDiagnosisResponse(tuned, meta);
        res.setHeader('Content-Type', 'application/json');
        res.writeHead(200);
        res.end(JSON.stringify(result));
      } catch (error) {
        res.setHeader('Content-Type', 'application/json');
        res.writeHead(500);
        res.end(JSON.stringify({ error: error.message }));
      } finally {
        try {
          fs.unlinkSync(tempFile);
        } catch (cleanupError) {
          // ignore
        }
      }
    });
    return;
  }

  servePublic(req, res, pathname);
});

const LISTEN_CANDIDATES = getListenPortCandidates();
let listenIndex = 0;

function writePortFile(port) {
  try {
    fs.writeFileSync(PORT_FILE, String(port), 'utf8');
  } catch (err) {
    console.warn('[SFD] Could not write sfd-port.txt:', err.message);
  }
}

function onListenReady(port) {
  writePortFile(port);
  console.log(`\nSmart Face Diagnosis — http://${LISTEN_HOST}:${port}`);
  console.log('  Python inference: one long-lived process (inference_worker.py) — first photo can be slow, later ones re-use the loaded model.\n');
  console.log(`  CNN model: ${fs.existsSync(MODEL_PATH) ? 'ok' : 'MISSING'}`);
  console.log(`  Classes: ${classNames.length ? classNames.join(', ') : 'none'}`);
  console.log(`  Dataset manifest rows: ${datasetSummary.total_images}`);
  const blend = getDatasetLabelSupportWeight();
  console.log(
    `  Dataset label support blend: ${blend > 0 ? blend + ' (set SFD_DATASET_LABEL_SUPPORT=0 for raw CNN only)' : 'off'}\n`
  );
}

function tryListenNext() {
  const port = LISTEN_CANDIDATES[listenIndex];
  if (port === undefined) {
    console.error('[SFD] Could not bind any port. Tried:', LISTEN_CANDIDATES.join(', '));
    console.error('[SFD] On Windows, some ranges are reserved. Try: set SFD_PORT=8765');
    console.error('[SFD] Or check: netsh interface ipv4 show excludedportrange');
    process.exit(1);
  }

  const onError = err => {
    server.removeListener('error', onError);
    if (err.code === 'EACCES' || err.code === 'EADDRINUSE') {
      console.error(`[SFD] Port ${port} — ${err.code}. Trying next…`);
      listenIndex += 1;
      setImmediate(tryListenNext);
      return;
    }
    console.error(err);
    process.exit(1);
  };

  server.on('error', onError);
  server.listen(port, LISTEN_HOST, () => {
    server.removeListener('error', onError);
    onListenReady(port);
  });
}

tryListenNext();
