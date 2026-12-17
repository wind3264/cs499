// Static index of every published lesson, for client-side features (continue, units menu, dashboard).
import type { APIRoute } from 'astro';
import { getLessons } from '../lib/lessons';

export const prerender = true;

export const GET: APIRoute = async () => new Response(JSON.stringify(await getLessons()));
