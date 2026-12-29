import { createFileRoute } from '@tanstack/react-router';
import { renderLlmsIndex } from '@/lib/llm';

export const Route = createFileRoute('/llms.txt')({
	server: {
		handlers: {
			GET: () =>
				new Response(renderLlmsIndex(), {
					headers: { 'Content-Type': 'text/plain; charset=utf-8' },
				}),
		},
	},
});
