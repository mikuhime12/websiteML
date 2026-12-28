// [kunci, label, min, maks, langkah] dipakai browser dan server
const FIELDS = [
  ['luas_tanah_m2', 'Luas tanah (m²)', 1, 100000, 'any'],
  ['luas_bangunan_m2', 'Luas bangunan (m²)', 1, 100000, 'any'],
  ['jumlah_kamar', 'Jumlah kamar', 0, 100, 1],
  ['jumlah_kamar_mandi', 'Jumlah kamar mandi', 0, 100, 1],
  ['umur_bangunan_tahun', 'Umur bangunan (tahun)', 0, 300, 1],
  ['jarak_pusat_kota_km', 'Jarak ke pusat kota (km)', 0, 1000, 'any'],
  ['jumlah_lantai', 'Jumlah lantai', 1, 100, 1],
  ['skor_fasilitas', 'Skor fasilitas (0-10)', 0, 10, 'any']
];
if (typeof module !== 'undefined') module.exports = FIELDS;
