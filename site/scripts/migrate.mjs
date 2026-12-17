// Creates or updates the database tables. Run from site/: `npm run db:migrate`.
// Reads connection settings from .env.local (pull it with `npx vercel env pull`).
import { betterAuth } from 'better-auth';
import { getMigrations } from 'better-auth/db/migration';
import { authOptions, PROGRESS_TABLE_SQL } from '../src/lib/auth-options.mjs';

process.loadEnvFile('.env.local');
const options = authOptions(process.env);
betterAuth(options);

const { toBeCreated, toBeAdded, runMigrations } = await getMigrations(options);
console.log(`Better Auth: ${toBeCreated.length} tables to create, ${toBeAdded.length} to alter`);
await runMigrations();
await options.database.query(PROGRESS_TABLE_SQL);
console.log('progress table ready');
await options.database.end();
