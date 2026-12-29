import type { Node, Root } from 'fumadocs-core/page-tree';
import { SYMBOL_INDEX_URL } from '@/lib/rust-api/items';
import { rustApiModel } from '@/lib/rust-api/load';
import { renderRustPageMarkdown } from '@/lib/rust-api/markdown';
import { source } from '@/lib/source';

/**
 * Return a page in the portable Markdown form exposed to agents.
 */
export async function getLLMText(page: (typeof source)['$inferPage']) {
	// Rust API pages render from the API model, with `.md` links between them.
	if (page.type === 'rust' && rustApiModel) {
		return `# ${page.data.title} (${page.url})\n\n${renderRustPageMarkdown(rustApiModel, page.data.rustKey)}`;
	}

	// Virtual OpenAPI pages expose searchable structured text instead of
	// compiled MDX text.
	const processed = 'getText' in page.data
		? await page.data.getText('processed')
		: page.data.structuredData.contents
			.map(({ content }) => content)
			.join('\n\n');

	return `# ${page.data.title} (${page.url})\n\n${processed}`;
}

/**
 * Translate a Markdown endpoint path back to the slugs used by the docs source.
 */
export function decodeMarkdownUrl(segments: string[]) {
	if (segments.length === 0) return [];

	const slugs = [...segments];
	slugs[slugs.length - 1] = slugs.at(-1)?.replace(/\.md$/, '') ?? '';
	if (slugs.length === 1 && slugs[0] === 'index') slugs.pop();

	return slugs;
}

/**
 * Return the stable Markdown endpoint for a rendered documentation page.
 */
export function getMarkdownUrl(pageUrl: string) {
	return pageUrl === '/docs' ? '/docs/index.md' : `${pageUrl}.md`;
}

function escapeLinkTitle(title: string) {
	return title.replace(/([[\]])/g, '\\$1');
}

function escapeLinkUrl(url: string) {
	return url.replace(/([()])/g, '\\$1');
}

/**
 * Render a spec-compliant `llms.txt` index with `.md` links grouped by section.
 *
 * Individual Rust API item pages are omitted in favor of the compact symbol
 * index at `SYMBOL_INDEX_URL`, keeping `llms.txt` small enough for any agent
 * or online chat context window.
 */
export function renderLlmsIndex(): string {
	const tree: Root = source.getPageTree();
	const lines: string[] = [
		'# Byte Engine',
		'',
		'> Byte Engine is a modular Rust engine for games and interactive applications, covering graphics, audio, input, resources, networking, physics, and retained UI.',
		'',
		'Every documentation page is available as clean Markdown: append `.md` to any `/docs/...` URL (or `/docs/index.md` for `/docs`), or send `Accept: text/markdown`.',
		'',
		`- [Full documentation](/llms-full.txt): All prose guides, reference specifications, and HTTP/CLI API pages in one Markdown document.`,
		`- [Rust API symbol index](${SYMBOL_INDEX_URL}): One public Rust item per line with its summary and \`.md\` URL.`,
	];

	function appendNode(node: Node, indent: number) {
		if (node.type === 'separator') {
			const name = typeof node.name === 'string' ? node.name.trim() : '';
			if (name) {
				lines.push('', `## ${name}`, '');
			}
			return;
		}

		if (node.type === 'page') {
			// Skip individual Rust API item pages; agents use `symbols.txt` to locate them.
			if (node.url.startsWith('/docs/api/latest/byte_engine')) return;

			const page = source.getNodePage(node);
			const title = page?.data.title ?? (typeof node.name === 'string' ? node.name : node.url);
			const description = page?.data.description?.trim() ?? '';
			const prefix = '  '.repeat(indent);
			const link = `[${escapeLinkTitle(title)}](${escapeLinkUrl(getMarkdownUrl(node.url))})`;
			lines.push(description ? `${prefix}- ${link}: ${description}` : `${prefix}- ${link}`);
			return;
		}

		if (node.type === 'folder') {
			if (node.index?.url.startsWith('/docs/api/latest/byte_engine')) return;

			if (node.index) {
				appendNode(node.index, indent);
			}
			for (const child of node.children) {
				appendNode(child, node.index ? indent + 1 : indent);
			}
		}
	}

	for (const child of tree.children) {
		appendNode(child, 0);
	}

	lines.push('');
	return lines.join('\n');
}
