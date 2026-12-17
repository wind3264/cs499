import { betterAuth } from 'better-auth';
import {
	BETTER_AUTH_SECRET,
	BETTER_AUTH_URL,
	DATABASE_URL,
	GITHUB_CLIENT_ID,
	GITHUB_CLIENT_SECRET,
} from 'astro:env/server';
import { authOptions } from './auth-options.mjs';

const options = authOptions({
	DATABASE_URL,
	GITHUB_CLIENT_ID,
	GITHUB_CLIENT_SECRET,
	BETTER_AUTH_SECRET,
	BETTER_AUTH_URL,
});

export const auth = betterAuth(options);
export const db = options.database;
