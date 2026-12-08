// The Riksarkivet import, the archival exports, the storage row and the Swedish interface, in a browser whose
// language is Swedish. Needs the network: NETWORK=bridge e2e/docker.sh ra-check.mjs [id=R0001203] [page=12]
//   [code=SE/RA/310187/1] [side=1024] [pack=fp16]
// Writes ra_1_sv.png (Swedish start page), ra_2_volume.png (thumbnails), ra_3_done.png, ra_4_details.png and the
// exports ra_alto.xml, ra_page.xml to OUT_DIR.
import fs from 'node:fs';
import path from 'node:path';
import { BASE, echo, launch } from './browser.mjs';

const args = Object.fromEntries(
	process.argv.slice(2).map((a) => [a.slice(0, a.indexOf('=')), a.slice(a.indexOf('=') + 1)]),
);
const outDir = process.env.OUT_DIR ?? '.';
const query = new URLSearchParams({ pack: args.pack ?? 'fp16', side: args.side ?? '1024', autoload: '0' });
const shot = (page, name) => page.screenshot({ path: path.join(outDir, `ra_${name}.png`) });
const report = {};
const browser = await launch();
try {
	const context = await browser.newContext({
		locale: 'sv-SE',
		viewport: { width: 1440, height: 900 },
		acceptDownloads: true,
	});
	const page = await context.newPage();
	echo(page);
	const requests = { proxy: 0, direct: 0 };
	page.on('request', (r) => {
		if (r.url().includes('/ra-proxy/')) requests.proxy++;
		else if (r.url().includes('riksarkivet.se')) requests.direct++;
	});
	page.on('requestfailed', (r) => {
		if (r.url().includes('riksarkivet'))
			console.log('request failed:', r.url().slice(0, 120), r.failure()?.errorText);
	});
	await page.goto(`${BASE}/?${query}`);
	await page.waitForSelector('[data-testid=riksarkivet]');
	report.heading = await page.locator('h1').textContent();
	report.lang = await page.evaluate(() => document.documentElement.lang);
	await shot(page, '1_sv');

	// A reference code through OAI-PMH: may not be reachable from every network.
	if (args.code !== '') {
		await page.fill('[data-testid=ra-input]', args.code ?? 'SE/RA/310187/1');
		await page.click('[data-testid=ra-open]');
		report.reference = await Promise.race([
			page.waitForSelector('[data-testid=ra-pages] img', { timeout: 90000 }).then(() => 'pages listed'),
			page.waitForSelector('[data-testid=ra-error]', { timeout: 90000 }).then((e) => e.textContent()),
		]).catch(() => 'no answer in 90 s');
	}

	// An image id: the manifest directly.
	await page.fill('[data-testid=ra-input]', args.id ?? 'R0001203');
	await page.click('[data-testid=ra-open]');
	await page.waitForSelector('[data-testid=ra-pages] img', { timeout: 60000 });
	await page.waitForFunction(
		() =>
			[...document.querySelectorAll('[data-testid=ra-pages] img')]
				.slice(0, 8)
				.every((i) => i.complete && i.naturalWidth > 0),
		null,
		{ timeout: 60000 },
	);
	report.pagesListed = await page.locator('[data-testid=ra-pages] button').count();
	await shot(page, '2_volume');
	await page
		.locator('[data-testid=ra-pages] button')
		.nth(Number(args.page ?? 12) - 1)
		.click();
	await page.waitForFunction(() => globalThis.__htr?.page || globalThis.__htr?.failure, null, {
		timeout: 900000,
	});
	report.page = await page.evaluate(
		() => globalThis.__htr.page && { w: globalThis.__htr.page.width, h: globalThis.__htr.page.height },
	);
	// A wide opening: read its right half, as a person would.
	const half = page.getByRole('button', { name: /högra halvan|right half/ });
	await page.waitForFunction(() => !globalThis.__htr.reading, null, { timeout: 3600000 });
	if (await half.count()) {
		await half.click();
		await page
			.waitForFunction(() => globalThis.__htr.reading, null, { timeout: 10000 })
			.catch(() => undefined);
		await page.waitForFunction(() => !globalThis.__htr.reading, null, { timeout: 3600000 });
	}
	const result = await page.evaluate(() => globalThis.__htr.result);
	report.result = result && { tokens: result.tokens, blocks: result.blocks.length, finish: result.finish };
	await page.waitForTimeout(500);
	await shot(page, '3_done');
	for (const [kind, name] of [
		['alto', 'ra_alto.xml'],
		['page', 'ra_page.xml'],
	]) {
		const [download] = await Promise.all([
			page.waitForEvent('download'),
			page.click('[data-testid=export]').then(() => page.click(`[data-testid=save-${kind}]`)),
		]);
		await download.saveAs(path.join(outDir, name));
		report[name] = { file: download.suggestedFilename(), bytes: fs.statSync(path.join(outDir, name)).size };
	}
	await page.click('[data-testid=details-button]');
	await page
		.waitForFunction(
			() => document.querySelector('[data-testid=storage]')?.textContent?.trim() !== '–',
			null,
			{ timeout: 10000 },
		)
		.catch(() => undefined);
	report.storage = (await page.locator('[data-testid=storage]').textContent())?.replace(/\s+/g, ' ').trim();
	await shot(page, '4_details');
	report.requests = requests;
} finally {
	console.log(JSON.stringify(report, null, 1));
	await browser.close();
}
