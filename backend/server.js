try { process.loadEnvFile(require('path').join(__dirname, '.env')); } catch {}
const express = require('express');
const session = require('express-session');
const bcrypt = require('bcryptjs');
const PDFDocument = require('pdfkit');
const crypto = require('crypto');
const path = require('path');
const { spawn } = require('child_process');
const db = require('knex')(require('./knexfile'));
const FIELDS = require('./fields.js');

const app = express();
const fs = require('fs');
const ALGO = {
  regresi: { linear: 'Regresi Linear', ridge: 'Ridge', lasso: 'Lasso', random_forest: 'Random Forest Regressor' },
  klasifikasi: { knn: 'KNN', logistic: 'Logistic Regression', decision_tree: 'Decision Tree', svm: 'SVM' }
};
const FILE_PILIHAN = path.join(__dirname, 'data', 'pilihan.json');
let pilihan = { regresi: 'linear', klasifikasi: 'knn' };
try { pilihan = { ...pilihan, ...JSON.parse(fs.readFileSync(FILE_PILIHAN)) }; } catch {}
const stat = { prediksi: 0, pdf: 0, mlTerakhir: 'Belum pernah dipanggil' };
app.use(express.json({ limit: '10kb' }));
app.use(session({
  secret: process.env.SESSION_SECRET || crypto.randomBytes(32).toString('hex'),
  resave: false, saveUninitialized: false,
  cookie: { httpOnly: true, sameSite: 'lax', maxAge: 2 * 3600e3 }
}));

const wrap = (fn) => (req, res, next) => fn(req, res, next).catch(next);
const login = (req, res, next) => req.session.user ? next() : res.status(401).json({ error: 'Silakan login dulu' });
const admin = (req, res, next) => req.session.user?.role === 'admin' ? next() : res.status(403).json({ error: 'Khusus admin' });

function panggilML(input, models) {
  return new Promise((resolve, reject) => {
    const python = process.env.PYTHON_BIN || (process.platform === 'win32' ? 'python' : 'python3');
    const py = spawn(python, [path.join(__dirname, 'ml', 'predict.py')], { timeout: 30000 });
    let out = '';
    py.stdout.on('data', (d) => (out += d));
    py.stderr.pipe(process.stderr);
    py.on('error', () => reject(new Error('Python tidak ditemukan')));
    py.on('close', () => {
      try {
        resolve(JSON.parse(out));
      } catch { reject(new Error('Balasan ML tidak valid atau waktu habis')); }
    });
    py.stdin.on('error', () => {});
    py.stdin.end(JSON.stringify({ input, models }));
  });
}

function cekInput(body) {
  const input = {};
  for (const [key, label, min, max, step] of FIELDS) {
    const v = body?.[key];
    if (typeof v !== 'number' || !(v >= min && v <= max) || (step === 1 && !Number.isInteger(v)))
      return { salah: `${label}: isi angka ${min} sampai ${max}` };
    input[key] = v;
  }
  return { input };
}

app.post('/api/predict', wrap(async (req, res) => {
  delete req.session.hasil;
  const { input, salah } = cekInput(req.body);
  if (salah) return res.status(400).json({ error: salah });
  const { regresi, klasifikasi } = pilihan;
  // Regresi Linear dan Random Forest Regressor selalu dijalankan dan ditampilkan
  // berdua di website (keduanya metode regresi harga, bukan klasifikasi).
  const kunciRegresi = [...new Set(['linear', 'random_forest', regresi])];
  const r = await panggilML(input, [...kunciRegresi, klasifikasi]);
  const metrik = infoML().metrik;
  const regresi_hasil = kunciRegresi.map((k) => ({
    kunci: k, nama: ALGO.regresi[k], harga_juta: r[k].nilai ?? null,
    metrik: metrik[k] || null, error: r[k].error || null
  }));
  const harga_juta = r[regresi].nilai ?? regresi_hasil.find((h) => h.harga_juta !== null)?.harga_juta ?? null;
  const kelas = r[klasifikasi].nilai ?? null;
  stat.mlTerakhir = regresi_hasil.find((h) => h.error)?.error || r[klasifikasi].error || 'Berhasil';
  if (harga_juta === null && kelas === null)
    return res.status(503).json({ error: 'Layanan perhitungan sedang bermasalah' });
  stat.prediksi++;
  req.session.hasil = { input, harga_juta, regresi_hasil, kelas, regresi: ALGO.regresi[regresi], klasifikasi: ALGO.klasifikasi[klasifikasi] };
  res.json(req.session.hasil);
}));

function infoML() {
  let metrik = {};
  try { metrik = JSON.parse(fs.readFileSync(path.join(__dirname, 'ml', 'models', 'metrik.json'))); } catch {}
  return { algo: ALGO, pilihan, metrik };
}
app.get('/api/admin/ml', admin, (req, res) => res.json(infoML()));
app.put('/api/admin/ml', admin, (req, res) => {
  const { regresi, klasifikasi } = req.body || {};
  if (!Object.hasOwn(ALGO.regresi, regresi) || !Object.hasOwn(ALGO.klasifikasi, klasifikasi))
    return res.status(400).json({ error: 'Algoritma tidak dikenal' });
  pilihan = { regresi, klasifikasi };
  fs.writeFileSync(FILE_PILIHAN, JSON.stringify(pilihan));
  res.json(infoML());
});
app.post('/api/admin/ml/test', admin, wrap(async (req, res) => {
  const { input, salah } = cekInput(req.body);
  if (salah) return res.status(400).json({ error: salah });
  res.json(await panggilML(input, [...Object.keys(ALGO.regresi), ...Object.keys(ALGO.klasifikasi)]));
}));

app.get('/api/me', (req, res) => res.json({ user: req.session.user || null, hasil: req.session.hasil || null }));

function masuk(req, res, u) {
  const hasil = req.session.hasil; // hasil tetap ada setelah login
  req.session.regenerate((err) => {
    if (err) return res.status(500).json({ error: 'Gagal membuat sesi' });
    Object.assign(req.session, { hasil, user: { id: u.id, username: u.username, role: u.role } });
    res.json({ role: u.role });
  });
}

app.post('/api/register', wrap(async (req, res) => {
  const { email, username, password } = req.body || {};
  if (!/^\S+@\S+\.\S+$/.test(email) || !/^\w{3,30}$/.test(username) || typeof password !== 'string' || password.length < 8 || password.length > 72)
    return res.status(400).json({ error: 'Cek email, username (3-30 huruf/angka) dan password (8-72 karakter)' });
  try {
    const [id] = await db('users').insert({ email: email.toLowerCase(), username, password_hash: await bcrypt.hash(password, 10) });
    masuk(req, res, { id, username, role: 'user' });
  } catch (e) {
    if (!String(e.code).startsWith('SQLITE_CONSTRAINT')) throw e;
    res.status(409).json({ error: 'Email atau username sudah dipakai' });
  }
}));

app.post('/api/login', wrap(async (req, res) => {
  const { email, username, password } = req.body || {};
  const u = await db('users').where({ email: String(email).toLowerCase(), username: String(username) }).first();
  if (!u || !(await bcrypt.compare(String(password), u.password_hash)))
    return res.status(401).json({ error: 'Email, username, atau password salah' });
  masuk(req, res, u);
}));

app.post('/api/logout', (req, res) => req.session.destroy(() => res.json({ ok: true })));

app.get('/api/pdf', (req, res) => {
  if (!req.session.user) return res.redirect('/login.html?next=pdf');
  const h = req.session.hasil;
  if (!h) return res.redirect('/');
  stat.pdf++;
  const doc = new PDFDocument({ size: 'A4', margin: 50 });
  res.attachment('estimasi-harga-rumah.pdf');
  doc.pipe(res);
  doc.fontSize(20).text('Estimasi Harga Rumah').moveDown(0.5);
  doc.fontSize(10).text(`Untuk: ${req.session.user.username} | ${new Date().toLocaleDateString('id-ID')}`).moveDown();
  doc.fontSize(12);
  FIELDS.forEach(([key, label]) => doc.text(`${label}: ${h.input[key]}`));
  doc.moveDown().fontSize(14).text('Hasil regresi (prediksi harga):');
  for (const r of h.regresi_hasil || [{ nama: h.regresi, harga_juta: h.harga_juta }])
    doc.text(r.harga_juta === null ? `${r.nama}: tidak tersedia` : `${r.nama}: Rp ${r.harga_juta.toLocaleString('id-ID')} juta`);
  doc.moveDown(0.5).text(`Kategori (${h.klasifikasi}): ${h.kelas ?? 'tidak tersedia'}`);
  doc.moveDown().fontSize(9).text('Hasil perkiraan model, bukan penilaian resmi.');
  doc.end();
});

app.get('/api/admin', admin, wrap(async (req, res) => {
  const users = await db('users').select('id', 'email', 'username', 'role', 'created_at').orderBy('id');
  res.json({ ...stat, users });
}));
app.delete('/api/admin/users/:id', admin, wrap(async (req, res) => {
  const n = await db('users').where({ id: req.params.id, role: 'user' }).del();
  res.status(n ? 200 : 400).json(n ? { ok: true } : { error: 'Akun tidak bisa dihapus' });
}));

app.use((err, req, res, next) => { console.error(err); res.status(500).json({ error: 'Terjadi kesalahan server' }); });
const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log('Backend: http://localhost:' + PORT));
