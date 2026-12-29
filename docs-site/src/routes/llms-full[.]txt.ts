import { createFileRoute } from '@tanstack/react-router';
import { getLLMText } from '@/lib/llm';
import { SYMBOL_INDEX_URL } from '@/lib/rust-api/items';
import { source } from '@/lib/source';

export const Route = createFileRoute('/llms-full.txt')({
	server: {
		handlers: {
			GET: async () => {
				// Keep llms-full.txt focused on prose guides, reference specs, and
				// HTTP/CLI API pages; agents can look up individual Rust symbols via
				// the compact symbol index and fetch their `.md` pages on demand.
				const includedPages = source
					.getPages()
					.filter((page) => page.type !== 'rust' || page.url === '/docs/api/latest');
				const pages = await Promise.all(includedPages.map(getLLMText));
				const footer = `# Rust API\n\nFor individual Rust items, fetch the symbol index at ${SYMBOL_INDEX_URL} and request any item's \`.md\` URL.\n`;

				return new Response([...pages, footer].join('\n\n'), {
					headers: { 'Content-Type': 'text/plain; charset=utf-8' },
				});
			},
		},
	},
});
