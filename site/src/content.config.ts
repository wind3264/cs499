import { defineCollection } from 'astro:content';
import { z } from 'astro/zod';
import { docsLoader } from '@astrojs/starlight/loaders';
import { docsSchema } from '@astrojs/starlight/schema';

// Lesson metadata. Pages without `lesson` (home, unit overviews, solutions) are ordinary docs pages.
const lesson = z.object({
	// "UU.LL", for example "05.03".
	id: z.string().regex(/^\d{2}\.\d{2}$/),
	hours: z.number().positive(),
	prereqs: z
		.object({
			hard: z.array(z.string()).default([]),
			soft: z.array(z.string()).default([]),
		})
		.default({ hard: [], soft: [] }),
	// The skill map used by the socratic tutor for this lesson (4-10 items).
	subskills: z.array(z.string()).min(4).max(10),
	accurateAsOf: z.string().regex(/^\d{4}-\d{2}-\d{2}$/),
	// Which of the four steps this lesson has (some lessons have no lab, for example).
	steps: z.array(z.enum(['read', 'tutor', 'problems', 'lab'])).default(['read', 'tutor', 'problems', 'lab']),
});

export const collections = {
	docs: defineCollection({
		loader: docsLoader(),
		schema: docsSchema({ extend: z.object({ lesson: lesson.optional() }) }),
	}),
};
