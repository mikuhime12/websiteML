exports.up = (knex) => knex.schema.createTable('users', (t) => {
  t.increments('id');
  t.string('email').notNullable().unique();
  t.string('username').notNullable().unique();
  t.string('password_hash').notNullable();
  t.string('role').notNullable().defaultTo('user');
  t.timestamp('created_at').defaultTo(knex.fn.now());
});
exports.down = (knex) => knex.schema.dropTable('users');
