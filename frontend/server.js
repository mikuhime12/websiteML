try { process.loadEnvFile(require('path').join(__dirname, '.env')); } catch {}
const express = require('express');
const path = require('path');
const { createProxyMiddleware } = require('http-proxy-middleware');

const app = express();
const PORT = process.env.PORT || 5173;
const BACKEND = process.env.BACKEND_URL || 'http://127.0.0.1:3000';

// /api diteruskan ke backend, jadi cookie login tetap satu origin (tanpa CORS)
app.use(createProxyMiddleware({ target: BACKEND, pathFilter: '/api' }));
app.get('/admin', (req, res) => res.sendFile(path.join(__dirname, 'public', 'admin.html')));
app.use(express.static(path.join(__dirname, 'public')));
app.listen(PORT, () => console.log('Frontend: http://localhost:' + PORT));
