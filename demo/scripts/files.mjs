// The source files of this app, one a line, for oxlint and oxfmt.
// The repository's .gitignore ignores runs/ (what is tracked there was added by force), and both tools skip
// ignored files when they are given a folder, so `oxlint .` finds nothing here. Files named one by one are read.
import fs from 'node:fs';
import path from 'node:path';
const root = path.resolve(import.meta.dirname, '..');
const wanted = /\.(ts|mjs|js|svelte|json|css|html|md)$/;
const out = [];
function walk(dir) {
	for (const entry of fs.readdirSync(path.join(root, dir), { withFileTypes: true })) {
		const file = path.join(dir, entry.name);
		if (entry.isDirectory()) walk(file);
		else if (wanted.test(entry.name)) out.push(file);
	}
}
for (const dir of ['src', 'scripts', 'test', 'e2e']) walk(dir);
for (const name of fs.readdirSync(root)) {
	if (wanted.test(name) && fs.statSync(path.join(root, name)).isFile() && name !== 'bun.lock') out.push(name);
}
const only = process.argv[2] ? new RegExp(`\\.(${process.argv[2]})$`) : undefined;
console.log(out.filter((file) => !only || only.test(file)).join('\n'));
