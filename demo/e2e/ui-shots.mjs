// Screenshots of the page at 1440 x 900: empty, a page chosen while the model loads, the vision step, mid-read (boxes and streaming text), finished, Details open.
//
//   e2e/docker.sh ui-shots.mjs [example=2] [side=1024] [pack=fp16] [backend=auto] [prefix=ui]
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
	// Mid-read: at least one box drawn while the text is still being written.
	await page
		.waitForFunction(
			() => globalThis.__htr.reading && document.querySelectorAll('[data-testid=boxes] rect').length >= 1,
			null,
			{ timeout: 1800000, polling: 200 },
		)
		.then(() => shot(page, '2_reading'))
		.catch(() => console.log('no mid-read moment with a box'));
	await page.waitForFunction(
		() => !globalThis.__htr.reading && (globalThis.__htr.result || globalThis.__htr.failure),
		null,
		{
			timeout: 3600000,
		},
	);
	await page.waitForTimeout(500);
	await shot(page, '3_done');
	await page.click('[data-testid=details-button]');
	await page.waitForTimeout(400);
	await shot(page, '4_details');
	const r = await page.evaluate(() => globalThis.__htr.result);
	console.log(JSON.stringify({ tokens: r?.tokens, blocks: r?.blocks?.length, finish: r?.finish }));
} finally {
	await browser.close();
}
