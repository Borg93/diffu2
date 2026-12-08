// Screenshots of the page at 1440 x 900: empty, a page chosen while the model loads, the vision step, mid-read (boxes
// and streaming text), finished, the export menu, Details open; then at `narrow` px wide (default 820): finished and
// empty.
//
//   e2e/docker.sh ui-shots.mjs [example=2] [side=1024] [pack=fp16] [backend=auto] [prefix=ui] [narrow=820]
import path from 'node:path';
import { BASE, echo, launch } from './browser.mjs';

const args = Object.fromEntries(
	process.argv.slice(2).map((a) => [a.slice(0, a.indexOf('=')), a.slice(a.indexOf('=') + 1)]),
);
const outDir = process.env.OUT_DIR ?? '.';
const prefix = args.prefix ?? 'ui';
const query = new URLSearchParams({
	pack: args.pack ?? 'fp16',
	backend: args.backend ?? 'auto',
	side: args.side ?? '1024',
});
const shot = (page, name) => page.screenshot({ path: path.join(outDir, `${prefix}_${name}.png`) });
const browser = await launch();
try {
	const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
	echo(page);
	// The main thread's long tasks (over 50 ms), to show whether the page ever blocks the worker's messages.
	await page.addInitScript(() => {
		globalThis.__longTasks = [];
		new PerformanceObserver((list) => {
			for (const e of list.getEntries()) globalThis.__longTasks.push(Math.round(e.duration));
		}).observe({ type: 'longtask', buffered: true });
	});
	const t0 = Date.now();
	const times = {};
	await page.goto(`${BASE}/?${query}`);
	await page.waitForSelector('[data-testid=examples] button', { timeout: 30000 });
	await page.waitForTimeout(800);
	await shot(page, '1_empty');
	// A page chosen while the model is still loading: the page lies still and dimmed, the wait is in words.
	await page
		.locator('[data-testid=examples] button')
		.nth(Number(args.example ?? 2))
		.click();
	await page
		.waitForFunction(() => globalThis.__htr.reading && globalThis.__htr.state.phase === 'loading', null, {
			timeout: 20000,
			polling: 100,
		})
		.then(() => page.waitForTimeout(600))
		.then(() => shot(page, '0_loading'))
		.catch(() => console.log('the model finished loading before a page was chosen'));
	// The vision encoder at work: the lamp sweep and the glyph marks.
	await page
		.waitForFunction(
			() => globalThis.__htr.state.phase === 'reading' && globalThis.__htr.state.step === 'vision',
			null,
			{
				timeout: 900000,
				polling: 200,
			},
		)
		.then(() => page.waitForTimeout(1200))
		.then(() => shot(page, '2a_vision'))
		.catch(() => console.log('no vision moment seen'));
	// Mid-read: at least one box drawn while the text is still being written. A page whose only box is closed by
	// its last token may never show one mid-read (token messages are throttled), so the end of the read also ends
	// this wait instead of leaving it to its timeout.
	const midRead = await page.waitForFunction(
		() =>
			globalThis.__htr.reading && document.querySelectorAll('[data-testid=boxes] rect').length >= 1
				? 'box'
				: !globalThis.__htr.reading && (globalThis.__htr.result || globalThis.__htr.failure)
					? 'ended'
					: false,
		null,
		{ timeout: 1800000, polling: 200 },
	);
	if ((await midRead.jsonValue()) === 'box') await shot(page, '2_reading');
	else
		console.log('the read ended before a box was drawn mid-read (its only box closed with the last tokens)');
	times.boxOrEnd = Date.now() - t0;
	await page.waitForFunction(
		() => !globalThis.__htr.reading && (globalThis.__htr.result || globalThis.__htr.failure),
		null,
		{
			timeout: 3600000,
		},
	);
	times.done = Date.now() - t0;
	await page.waitForTimeout(500);
	await shot(page, '3_done');
	if (await page.locator('[data-testid=export]').count()) {
		await page.click('[data-testid=export]');
		await page.waitForTimeout(300);
		await shot(page, '3b_export');
		await page.keyboard.press('Escape');
	}
	const r = await page.evaluate(() => globalThis.__htr.result);
	const long = await page.evaluate(() => globalThis.__longTasks);
	console.log(
		JSON.stringify({
			tokens: r?.tokens,
			blocks: r?.blocks?.length,
			finish: r?.finish,
			ms: times,
			longTasks: {
				count: long.length,
				maxMs: Math.max(0, ...long),
				totalMs: long.reduce((a, b) => a + b, 0),
			},
		}),
	);
	await page.click('[data-testid=details-button]');
	await page.waitForTimeout(400);
	await shot(page, '4_details');
	await page.keyboard.press('Escape');
	await page.click('[data-testid=details] button[aria-label=Close]').catch(() => undefined);
	await page.setViewportSize({ width: Number(args.narrow ?? 820), height: 1000 });
	await page.waitForTimeout(500);
	// The viewport, not the full page: a full-page capture draws the sticky bar where the first viewport ended.
	await shot(page, '5_narrow_done');
	await page.click('[data-testid=another]');
	await page.waitForTimeout(500);
	await page.screenshot({ path: path.join(outDir, `${prefix}_5_narrow_empty.png`), fullPage: true });
} finally {
	await browser.close();
}
