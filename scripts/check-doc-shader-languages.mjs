// Rejects lowered shader code outside the BESL pages. Applications and engine
// systems write BESL; only the pages about BESL lowering may show the MSL, HLSL,
// or GLSL that BESL becomes.
import { readdir, readFile } from 'node:fs/promises';
import { dirname, relative, resolve, sep } from 'node:path';

const scriptDirectory = dirname(new URL(import.meta.url).pathname);
const repositoryRoot = resolve(scriptDirectory, '..');
const docsRoot = resolve(repositoryRoot, 'docs');
// The pages that specify BESL and how it lowers.
const allowed = [`develop${sep}besl${sep}`, `reference${sep}besl${sep}`];

// Each pattern marks platform shader code: a fenced block in a shader
// language, or a construct that exists only in lowered MSL, HLSL, or GLSL.
const patterns = [
	[/^\s*```\s*(hlsl|glsl|msl|metal)\b/im, 'a code block in a platform shader language'],
	[/\bgl_[A-Z]\w*/, 'a GLSL built-in'],
	[/\bSV_[A-Z]\w*/, 'an HLSL system value'],
	[/\[\[\s*(buffer|position|visible|thread_position_in_grid|stage_in|invariant)\b/, 'an MSL attribute'],
	[/\b(metal_stdlib|executeCallableEXT|traceRayEXT|ResourceDescriptorHeap|NonUniformResourceIndex)\b/, 'a platform shader construct'],
];

const entries = await readdir(docsRoot, { recursive: true, withFileTypes: true });
const failures = [];
for (const entry of entries) {
	if (!entry.isFile() || !entry.name.endsWith('.mdx')) continue;
	const file = resolve(entry.parentPath, entry.name);
	const path = relative(docsRoot, file);
	if (allowed.some((prefix) => path.startsWith(prefix))) continue;
	const lines = (await readFile(file, 'utf8')).split('\n');
	lines.forEach((line, index) => {
		for (const [pattern, what] of patterns) {
			if (pattern.test(line)) failures.push(`docs/${path}:${index + 1}: ${what}`);
		}
	});
}

if (failures.length > 0) {
	console.error('These pages show lowered shader code outside the BESL pages:');
	for (const failure of failures) console.error(`  ${failure}`);
	console.error('Applications and engine systems only write BESL, so other pages describe shaders in BESL terms.');
	console.error('Move what the lowered code looks like into docs/develop/besl/compilation.mdx, or the BESL reference, and link it.');
	process.exit(1);
}

console.log('Checked every documentation page: lowered shader code appears only in the BESL pages.');
