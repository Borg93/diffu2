// Which WebGPU adapters does the container's Chromium give? Prints each adapter's info, features and limits.
//   e2e/docker.sh adapter-probe.mjs
import { BASE, FLAGS, echo, launch } from './browser.mjs';
const browser = await launch();
try {
	console.log('chromium', browser.version(), 'flags', FLAGS.join(' '));
	const page = await browser.newPage();
	echo(page);
	await page.goto(BASE);
	console.log(
		await page.evaluate(async () => {
			const out = [
				`secure=${isSecureContext} crossOriginIsolated=${crossOriginIsolated} gpu=${'gpu' in navigator}`,
			];
			if (!navigator.gpu) return out.join('\n');
			for (const opts of [
				undefined,
				{ powerPreference: 'high-performance' },
				{ forceFallbackAdapter: true },
			]) {
				try {
					const a = await navigator.gpu.requestAdapter(opts);
					out.push(
						`${JSON.stringify(opts)} -> ${
							a
								? JSON.stringify({
										vendor: a.info.vendor,
										architecture: a.info.architecture,
										device: a.info.device,
										description: a.info.description,
										fallback: a.info.isFallbackAdapter,
										shaderF16: a.features.has('shader-f16'),
										features: [...a.features].sort(),
										maxBufferSize: a.limits.maxBufferSize,
										maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize,
									})
								: 'null'
						}`,
					);
				} catch (e) {
					out.push(`${JSON.stringify(opts)} threw ${e}`);
				}
			}
			return out.join('\n');
		}),
	);
} finally {
	await browser.close();
}
