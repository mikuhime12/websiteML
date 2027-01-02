// Menjalankan backend dan frontend sekaligus
const { spawn } = require('child_process');
const path = require('path');

for (const nama of ['backend', 'frontend']) {
  const env = { ...process.env };
  delete env.PORT; // tiap server memakai port bawaannya
  spawn(process.execPath, ['--watch', 'server.js'], { cwd: path.join(__dirname, nama), stdio: 'inherit', env });
}
