const bcrypt = require('bcryptjs');
const db = require('knex')(require('../knexfile'));
const [email, username, password] = process.argv.slice(2);

(async () => {
  if (!password || password.length < 8) throw new Error('Pakai: npm run admin -- email username password(min 8)');
  await db('users').insert({
    email: email.toLowerCase(), username, role: 'admin',
    password_hash: await bcrypt.hash(password, 10)
  });
  console.log('Admin dibuat:', username);
})().catch((e) => { console.error(e.message); process.exitCode = 1; }).finally(() => db.destroy());
