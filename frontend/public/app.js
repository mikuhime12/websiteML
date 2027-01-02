const $ = (s) => document.querySelector(s);
$('#isian').innerHTML = FIELDS.map(([k, label, min, max, step]) =>
  `<label>${label}<input name="${k}" type="number" min="${min}" max="${max}" step="${step}" required></label>`).join('');
const buka = () => { $('#menu').hidden = true; $('#cek').hidden = false; };
$('#buka').onclick = buka;

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
function tampil({ harga_juta, regresi_hasil, kelas, klasifikasi }) {
  const daftar = regresi_hasil?.length ? regresi_hasil : [{ nama: 'Regresi', harga_juta }];
  $('#regresi').innerHTML = daftar.map((r) =>
    `<div class="kartu"><h3>Harga prediksi ${esc(r.nama)}</h3><div class="harga">${r.harga_juta === null ? 'belum tersedia' : `Rp ${r.harga_juta.toLocaleString('id-ID')} juta`}</div>${r.metrik ? `<p>Evaluasi data uji: ${esc(r.metrik)}</p>` : ''}</div>`).join('');
  $('#kelas').textContent = `Kategori (${klasifikasi || 'klasifikasi'}): ${kelas ?? 'belum tersedia'}`;
  $('#hasil').hidden = false;
}
$('#form').oninput = () => ($('#hasil').hidden = true);
$('#form').onsubmit = async (e) => {
  e.preventDefault();
  const data = Object.fromEntries([...new FormData(e.target)].map(([k, v]) => [k, Number(v)]));
  const tombol = e.submitter;
  tombol.disabled = true; $('#hasil').hidden = true; $('#pesan').textContent = 'Menghitung…';
  try {
    const res = await fetch('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
    const json = await res.json();
    if (!res.ok) throw new Error(json.error);
    $('#pesan').textContent = ''; tampil(json);
  } catch (err) { $('#pesan').textContent = err.message; }
  tombol.disabled = false;
};
$('#pdf').onclick = () => (location.href = '/api/pdf');

fetch('/api/me').then((r) => r.json()).then(({ user, hasil }) => {
  if (user) {
    $('#akun').innerHTML = `${user.username} ${user.role === 'admin' ? '<a href="/admin">Admin</a> ' : ''}<button id="keluar">Keluar</button>`;
    $('#keluar').onclick = () => fetch('/api/logout', { method: 'POST' }).then(() => location.reload());
  }
  if (hasil) {
    buka();
    for (const [k, v] of Object.entries(hasil.input)) $('#form').elements[k].value = v;
    tampil(hasil);
  }
});
