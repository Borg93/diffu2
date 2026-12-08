// Load a pack in the page, read one image with it, and write what happened as JSON (and a screenshot).
//
//   e2e/docker.sh read-check.mjs pack=q4 backend=webgpu-software image=/work/ref/made_crop_512x384.png \
//       max=300 [cpu=vision,embed] [side=1024] [verbose=1] [ref=/work/ref/cases.json] [case=made_crop_512x384]
//       [name=q4_software]
//
// With ref= and case=, the new token ids are compared with the Python ONNX runner's for the same pack
// (cases.json of test/reference.py) and the decoded pixels with Pillow's (SHA-256).
// Timings on a software adapter say nothing about speed on a GPU.
import fs from 'node:fs';
import path from 'node:path';
import { BASE, FLAGS, echo, launch } from './browser.mjs';

const args = Object.fromEntries(
	process.argv.slice(2).map((a) => [a.slice(0, a.indexOf('=')), a.slice(a.indexOf('=') + 1)]),
);
const pack = args.pack ?? 'q4';
const backend = args.backend ?? 'webgpu-software';
const name = args.name ?? `${pack}_${backend}`;
const outDir = process.env.OUT_DIR ?? '.';
const loadTimeout = Number(args.loadTimeout ?? 1800) * 1000;
const readTimeout = Number(args.readTimeout ?? 3600) * 1000;

const query = new URLSearchParams({ pack, backend, max: args.max ?? '300', cache: args.cache ?? '0' });
if (args.cpu) query.set('cpu', args.cpu);
if (args.side) query.set('side', args.side);
if (args.bufferLimit) query.set('bufferLimit', args.bufferLimit);
if (args.verbose) query.set('verbose', args.verbose);
if (args.rule) query.set('rule', args.rule);

const report = {
	name,
	pack,
	backend,
	cpu: args.cpu ?? '',
	flags: FLAGS.join(' '),
	image: args.image,
	console: [],
};
const browser = await launch();
try {
	report.chromium = browser.version();
	const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
	echo(page);
	page.on('console', (m) => {
		if (['error', 'warning'].includes(m.type()))
			report.console.push(`${m.type()}: ${m.text().slice(0, 3000)}`);
	});
	page.on('pageerror', (e) => report.console.push(`pageerror: ${e.message.slice(0, 3000)}`));
	page.on('crash', () => report.console.push('page crashed'));
	await page.goto(`${BASE}/?${query}`);
	await page.waitForFunction(() => globalThis.__htr?.probe !== undefined, null, { timeout: 30000 });
	report.probe = await page.evaluate(() => globalThis.__htr.probe);

	const started = Date.now();
	// The page loads the model by itself as it opens.
	await page
		.waitForFunction(() => globalThis.__htr.loaded || globalThis.__htr.failure, null, {
			timeout: loadTimeout,
		})
		.catch((e) => (report.loadTimeout = String(e).slice(0, 300)));
	const afterLoad = await page.evaluate(() => globalThis.__htr);
	report.loaded = afterLoad.loaded ?? null;
	report.loadFailure = afterLoad.failure || null;
	report.loadWallSeconds = (Date.now() - started) / 1000;
	report.log = afterLoad.log;
	console.log(
		'load:',
		report.loadFailure ??
			JSON.stringify(report.loaded?.sessions?.map((s) => [s.graph, s.backend, s.placement?.nodes])),
	);

	if (report.loaded && args.image) {
		await page.setInputFiles('[data-testid=file]', args.image);
		// Choosing a file starts the read.
		let last = -1;
		const watch = setInterval(async () => {
			const n = await page.evaluate(() => globalThis.__htr.tokens).catch(() => last);
			if (n !== last) console.log('tokens:', (last = n));
		}, 15000);
		await page
			.waitForFunction(
				() => !globalThis.__htr.reading && (globalThis.__htr.result || globalThis.__htr.failure),
				null,
				{
					timeout: readTimeout,
				},
			)
			.catch((e) => (report.readTimeout = String(e).slice(0, 300)));
		clearInterval(watch);
		let after = await page.evaluate(() => globalThis.__htr);
		if (args.scaled && after.failure) {
			// A page too large for the adapter: the page offers to read it scaled down.
			report.tooLarge = after.failure;
			await page.screenshot({ path: path.join(outDir, `${name}_refused.png`) });
			await page.click('[data-testid=read-scaled]');
			await page
				.waitForFunction(() => globalThis.__htr.reading, null, { timeout: 30000 })
				.catch(() => undefined);
			await page
				.waitForFunction(
					() => !globalThis.__htr.reading && (globalThis.__htr.result || globalThis.__htr.failure),
					null,
					{
						timeout: readTimeout,
					},
				)
				.catch((e) => (report.readTimeout = String(e).slice(0, 300)));
			after = await page.evaluate(() => globalThis.__htr);
		}
		report.page = after.page ?? null;
		report.result = after.result ?? null;
		report.readFailure = after.failure || null;
		report.tokensStreamed = after.tokens;
		report.boxesDrawn = await page.locator('[data-testid=boxes] rect').count();
		if (args.ref && args.case) {
			const item = JSON.parse(fs.readFileSync(args.ref, 'utf-8')).find((x) => x.name === args.case);
			const theirs = item?.new_ids_by_pack?.[pack];
			report.pixelsEqualPillow = report.page ? report.page.pixelHash === item?.pixel_sha256 : null;
			if (theirs && report.result) {
				const mine = report.result.newIds;
				let first = null;
				const shared = Math.min(mine.length, theirs.length);
				for (let i = 0; i < shared && first === null; i++) if (mine[i] !== theirs[i]) first = i;
				// The Python ids stop at its limit; ids past it are not compared.
				if (first === null && mine.length < theirs.length) first = shared;
				report.python = {
					tokens: theirs.length,
					compared: shared,
					identical: first === null,
					firstDifference: first,
				};
			}
		}
	}
	await page
		.screenshot({ path: path.join(outDir, `${name}.png`) })
		.catch((e) => report.console.push(`screenshot: ${e}`));
} catch (e) {
	report.error = String(e?.stack ?? e).slice(0, 3000);
} finally {
	await browser.close();
}
fs.writeFileSync(path.join(outDir, `${name}.json`), JSON.stringify(report, null, 1) + '\n');
const { log: _log, ...short } = report;
if (short.result)
	short.result = {
		...short.result,
		newIds: `${short.result.newIds.length} ids`,
		blocks: `${short.result.blocks.length} blocks`,
		raw: short.result.raw.slice(0, 200),
	};
console.log(JSON.stringify(short, null, 1));
