// @ts-check
import { existsSync } from 'node:fs';
import { defineConfig, envField } from 'astro/config';
import starlight from '@astrojs/starlight';
import vercel from '@astrojs/vercel';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { units } from './src/data/units.mjs';

const docsDir = new URL('./src/content/docs/units/', import.meta.url);

// One sidebar group per unit that has content so far.
const unitGroups = units
	.filter((u) => existsSync(new URL(u.dir, docsDir)))
	.map((u) => ({
		label: `${u.n}. ${u.title}`,
		collapsed: true,
		items: [{ autogenerate: { directory: `units/${u.dir}` } }],
	}));

const secret = () => envField.string({ context: 'server', access: 'secret' });

// https://astro.build/config
export default defineConfig({
	site: 'https://cs499.vercel.app',
	adapter: vercel(),
	// The progress page became the dashboard. This rule covers /start/progress;
	// public/start/progress/index.html covers the trailing-slash form, which the rule does not match on Vercel.
	redirects: { '/start/progress': '/dashboard/' },
	markdown: {
		processor: unified({ remarkPlugins: [remarkMath], rehypePlugins: [rehypeKatex] }),
	},
	env: {
		schema: {
			DATABASE_URL: secret(),
			GITHUB_CLIENT_ID: secret(),
			GITHUB_CLIENT_SECRET: secret(),
			BETTER_AUTH_SECRET: secret(),
			BETTER_AUTH_URL: secret(),
		},
	},
	integrations: [
		starlight({
			title: 'CS499: Advanced AI LARPing',
			description:
				'A free, self-paced, very deep course on modern AI: math, classical ML, deep learning, transformers, RL, GPU kernels, inference, post-training, and agents.',
			social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/wind3264/cs499' }],
			editLink: { baseUrl: 'https://github.com/wind3264/cs499/edit/main/site/' },
			customCss: ['katex/dist/katex.min.css', './src/styles/custom.css'],
			components: {
				Header: './src/components/Header.astro',
				Hero: './src/components/Hero.astro',
				PageTitle: './src/components/PageTitle.astro',
				SocialIcons: './src/components/SocialIcons.astro',
			},
			sidebar: [
				{
					label: 'Start here',
					items: [
						{ label: 'How this course works', slug: 'start/how-it-works' },
						{ label: 'Setting up your workspace', slug: 'start/setup' },
						{ label: 'Course map', slug: 'start/course-map' },
						{ label: 'Dashboard', link: '/dashboard/' },
					],
				},
				...unitGroups,
			],
		}),
	],
});
