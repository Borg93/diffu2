// What the page shows while it loads and reads: the status line and the token count, every second, written
// whenever they change, with the seconds since the start. Ends with a screenshot.
//
//   e2e/docker.sh status-watch.mjs pack=fp16 backend=auto image=/work/ref/made_dense_512x384.png [name=status_fp16]
import fs from 'node:fs';
import path from 'node:path';
import { BASE, launch } from './browser.mjs';

const args = Object.fromEntries(
	process.argv.slice(2).map((a) => [a.slice(0, a.indexOf('=')), a.slice(a.indexOf('=') + 1)]),
);
const name = args.name ?? `status_${args.pack ?? 'fp16'}`;
const outDir = process.env.OUT_DIR ?? '.';
const query = new URLSearchParams({
	pack: args.pack ?? 'fp16',
	backend: args.backend ?? 'auto',
	max: args.max ?? '300',
});
if (args.cache) query.set('cache', args.cache);
if (args.side) query.set('side', args.side);
const lines = [];
const started = Date.now();
const note = (text) => {
	const line = `${((Date.now() - started) / 1000).toFixed(1).padStart(7)} s  ${text}`;
	lines.push(line);
	console.log(line);
};
const browser = await launch();
try {
	const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
	page.on('pageerror', (e) => note(`pageerror: ${e.message}`));
	// Requests for the packs' files: method, range, from where.
	let packRequests = [];
	page.on('request', (r) => {
		if (r.url().includes('/packs/'))
			packRequests.push(`${r.method()} ${r.url().split('/packs/')[1]} ${r.headers().range ?? ''}`);
	});
	await page.goto(`${BASE}/?${query}`);
	await page.waitForFunction(() => globalThis.__htr?.probe !== undefined, null, { timeout: 30000 });
	const shown = () =>
		page.evaluate(() => {
			const status = document.querySelector('[data-testid=state]')?.textContent?.replace(/\s+/g, ' ').trim();
			const failure = document.querySelector('[data-testid=failure]')?.textContent?.trim();
			const answer = document.querySelector('[data-testid=answer]')?.textContent?.length ?? 0;
			const boxes = document.querySelectorAll('[data-testid=boxes] rect').length;
			const h = globalThis.__htr;
			return {
				status,
				failure,
				answer,
				boxes,
				done: !h.reading && !!(h.result || h.failure),
				loaded: !!h.loaded,
			};
		});
	let last = '';
	const watch = async (until, limitSeconds) => {
		const end = Date.now() + limitSeconds * 1000;
		for (;;) {
			const s = await shown();
			// Timers in the status line change every second: compare without digits, print the full line.
			const key = JSON.stringify({ ...s, status: s.status?.replace(/[\d.,]+/g, '#') });
			if (key !== last) {
				last = key;
				note(
					`${s.status} | answer ${s.answer} chars, ${s.boxes} boxes${s.failure ? ` | FAILURE ${s.failure}` : ''}`,
				);
			}
			if (until(s) || s.failure || Date.now() > end) return s;
			await new Promise((r) => setTimeout(r, 1000));
		}
	};
	// The page loads the model by itself as it opens.
	const afterLoad = await watch((s) => s.loaded, 1800);
	note(
		`pack requests during the load: ${packRequests.length} (${packRequests.filter((r) => r.startsWith('GET')).length} GET)`,
	);
	if (afterLoad.loaded && args.example) {
		await page.locator('[data-testid=examples] button').nth(Number(args.example)).click();
		await watch((s) => s.done, 7200);
	} else if (afterLoad.loaded && args.image) {
		await page.setInputFiles('[data-testid=file]', args.image);
		// Choosing a file starts the read.
		await watch((s) => s.done, 7200);
	}
	if (args.reload) {
		// A second visit: the files should come from the browser's cache (only HEAD requests reach the server).
		await page.screenshot({ path: path.join(outDir, `${name}.png`) });
		packRequests = [];
		await page.reload();
		await page.waitForFunction(() => globalThis.__htr?.probe !== undefined, null, { timeout: 30000 });
		// The page loads the model by itself as it opens.
		await watch((s) => s.loaded, 1800);
		note(`second load, pack requests: ${JSON.stringify(packRequests)}`);
		note(
			`second load sessions: ${JSON.stringify(await page.evaluate(() => globalThis.__htr.loaded?.sessions?.map((x) => [x.graph, x.fromCache, x.downloadSeconds])))}`,
		);
	}
	const timings = await page
		.locator('[data-testid=timings]')
		.textContent()
		.catch(() => null);
	if (timings) note(`timings panel:\n${timings}`);
	note(`final status: ${(await shown()).status}`);
	await page.screenshot({ path: path.join(outDir, args.reload ? `${name}_second.png` : `${name}.png`) });
} finally {
	await browser.close();
	fs.writeFileSync(path.join(outDir, `${name}.txt`), lines.join('\n') + '\n');
}
