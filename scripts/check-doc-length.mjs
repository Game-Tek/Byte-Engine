// Rejects documentation pages longer than the charter allows, so a page that
// grows past one topic gets split instead of scrolled.
import { readdir, readFile } from 'node:fs/promises';
import { dirname, relative, resolve } from 'node:path';

const MAX_LINES = 1500;
const scriptDirectory = dirname(new URL(import.meta.url).pathname);
const repositoryRoot = resolve(scriptDirectory, '..');
const docsRoot = resolve(repositoryRoot, 'docs');

const entries = await readdir(docsRoot, { recursive: true, withFileTypes: true });
const failures = [];
for (const entry of entries) {
	if (!entry.isFile() || !entry.name.endsWith('.mdx')) continue;
	const file = resolve(entry.parentPath, entry.name);
	const text = await readFile(file, 'utf8');
	// Count lines the way `wc -l` does, ignoring a trailing newline.
	const lines = text.split('\n').length - (text.endsWith('\n') ? 1 : 0);
	if (lines > MAX_LINES) failures.push(`${relative(repositoryRoot, file)}: ${lines} lines`);
}

if (failures.length > 0) {
	console.error(`These documentation pages are longer than ${MAX_LINES} lines:`);
	for (const failure of failures) console.error(`  ${failure}`);
	console.error('A page this long usually covers more than one topic.');
	console.error('Split it into a folder with an index page and one page per topic; see "Split a long page" in docs/develop/documentation.mdx.');
	process.exit(1);
}

console.log(`Checked the length of every documentation page: none is longer than ${MAX_LINES} lines.`);
