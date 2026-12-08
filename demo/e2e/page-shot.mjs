// Screenshot the page as it opens (no model loaded).  e2e/docker.sh page-shot.mjs [out.png] [query]
import path from 'node:path';
import { BASE, echo, launch } from './browser.mjs';
const [out = 'page.png', query = ''] = process.argv.slice(2);
const browser = await launch();
try {
	const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
	echo(page);
	await page.goto(`${BASE}/${query ? `?${query}` : ''}`);
	await page.waitForFunction(() => globalThis.__htr?.probe !== undefined, null, { timeout: 30000 });
	await page.screenshot({ path: path.resolve(process.env.OUT_DIR ?? '.', out) });
	console.log(JSON.stringify(await page.evaluate(() => globalThis.__htr.probe)));
} finally {
	await browser.close();
}
