// Rejects parameter values written in any form but `name = value`. The docs
// write a value the reader sets as a plain block of `name = value` lines, and a
// value in a sentence as inline `name = value`; Notation in
// docs/reference/parameters.mdx maps that form to config.json and the other
// sources.
import { readdir, readFile } from 'node:fs/promises';
import { dirname, relative, resolve } from 'node:path';

const scriptDirectory = dirname(new URL(import.meta.url).pathname);
const docsRoot = resolve(scriptDirectory, '..', 'docs');

const entries = await readdir(docsRoot, { recursive: true, withFileTypes: true });
const pages = [];
for (const entry of entries) {
	if (!entry.isFile() || !entry.name.endsWith('.mdx')) continue;
	const file = resolve(entry.parentPath, entry.name);
	pages.push({ path: `docs/${relative(docsRoot, file)}`, text: await readFile(file, 'utf8') });
}

// Every system lists its parameters in a table whose first cell is the name,
// so the names and their first segments come from those rows.
const names = new Set();
for (const { text } of pages) {
	// Only the rows under a page's Parameters heading, up to the next H2.
	for (const section of text.matchAll(/^## Parameters\n([\s\S]*?)(?=^## |(?![\s\S]))/gm)) {
		for (const match of section[1].matchAll(/^\|\s*`([a-z][\w-]*(?:\.[\w-]+)+)`\s*\|/gm)) names.add(match[1]);
	}
}
const roots = new Set([...names].map((name) => name.split('.')[0]));

const lineOf = (text, index) => text.slice(0, index).split('\n').length;
const failures = [];
for (const { path, text } of pages) {
	// A JSON block that opens with a parameter root is a config.json object.
	for (const match of text.matchAll(/^[ \t]*```json5?[^\n]*\n[ \t]*\{\s*"?([a-z][\w-]*)"?\s*:/gm)) {
		if (roots.has(match[1])) failures.push(`${path}:${lineOf(text, match.index)}: a config.json object; write name = value lines`);
	}
	// "`name` to `value`", "`name` is `value`" and the like, for a known name.
	const phrase = /`([a-z][\w-]*(?:\.[\w-]+)+)`(?:\s+in\s+`config\.json`)?\s+(?:set\s+to|to|is|was)\s+`[^`]+`/g;
	for (const match of text.matchAll(phrase)) {
		if (names.has(match[1])) failures.push(`${path}:${lineOf(text, match.index)}: "${match[0].replace(/\s+/g, ' ')}"; write \`${match[1]} = value\``);
	}
	// `name=value` without the spaces, unless it's a --name=value argument.
	for (const match of text.matchAll(/`(?!--)([a-z][\w-]*(?:\.[\w-]+)+)=[^`\s]+`/g)) {
		failures.push(`${path}:${lineOf(text, match.index)}: "${match[0]}"; put spaces around =`);
	}
}

if (failures.length > 0) {
	console.error('These pages write a parameter value in a form other than name = value:');
	for (const failure of failures) console.error(`  ${failure}`);
	console.error('See "Write parameter values as name = value" in docs/develop/documentation.mdx.');
	process.exit(1);
}

console.log(`Checked every documentation page: ${names.size} parameters are written as name = value.`);
