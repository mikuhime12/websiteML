const path = require('path');
const { spawnSync } = require('child_process');
try { process.loadEnvFile(path.join(__dirname, '..', '.env')); } catch {}
const python = process.env.PYTHON_BIN || (process.platform === 'win32' ? 'python' : 'python3');
const r = spawnSync(python, [path.join(__dirname, '..', 'ml', 'train.py')], { stdio: 'inherit' });
process.exit(r.status ?? 1);
