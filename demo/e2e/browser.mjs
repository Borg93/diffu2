// A headless Chromium with WebGPU on its software adapter (SwiftShader), for the checks in this folder.
//
// These checks run ONLY inside a container that has no GPU (e2e/docker.sh starts it without --gpus and without
// --privileged): a browser must never reach this server's NVIDIA GPUs. launch() refuses to start anywhere else.
import fs from 'node:fs';
import { chromium } from 'playwright-core';

export const BASE = process.env.BASE_URL ?? 'http://127.0.0.1:8765';

/** Why a browser may not start here, or undefined inside a container without a GPU. */
export function refusal() {
	if (!fs.existsSync('/.dockerenv')) return 'not inside a Docker container (use e2e/docker.sh)';
	const devices = fs.readdirSync('/dev').filter((name) => /^(nvidia|dri$)/.test(name));
	if (devices.length) return `GPU devices are visible in this container: /dev/${devices.join(', /dev/')}`;
	// /proc/driver/nvidia may still be listed: /proc is the host kernel's, and those are read-only text files.
	// Reaching a GPU takes a device node (above) and the driver's libraries, and neither may be here.
	const libraries = ['/usr/lib/x86_64-linux-gnu', '/usr/local/nvidia/lib64', '/usr/lib64']
		.filter((dir) => fs.existsSync(dir))
		.flatMap((dir) =>
			fs.readdirSync(dir).filter((name) => /^lib(nvidia|cuda|EGL_nvidia|GLX_nvidia)/.test(name)),
		);
	if (libraries.length) return `NVIDIA libraries are in this container: ${libraries.slice(0, 3).join(', ')}`;
	return undefined;
}

/**
 * Flags for WebGPU on SwiftShader, from Chromium's own WebGPU-on-SwiftShader test configuration
 * (third_party/blink/web_tests/FlagSpecificConfig: webgpu-swiftshader) and docs/gpu/swiftshader.md.
 * WEBGPU_FLAGS (space-separated) replaces them, for trying another set.
 */
export const FLAGS = (
	process.env.WEBGPU_FLAGS ??
	[
		'--enable-unsafe-webgpu',
		'--use-webgpu-adapter=swiftshader',
		'--enable-features=Vulkan',
		'--use-angle=swiftshader',
		'--enable-unsafe-swiftshader',
		'--ignore-gpu-blocklist',
	].join(' ')
)
	.split(' ')
	.filter(Boolean);

export async function launch() {
	const why = refusal();
	if (why) throw new Error(`No browser here: ${why}.`);
	// channel 'chromium' is the full browser in its new headless mode; the default headless shell has no WebGPU.
	return chromium.launch({ channel: process.env.CHANNEL ?? 'chromium', headless: true, args: FLAGS });
}

/** Print the page's console and errors, shortened. */
export function echo(page, { verbose = false } = {}) {
	page.on('console', (m) => {
		if (verbose || ['error', 'warning'].includes(m.type())) {
			console.log(`console.${m.type()}:`, m.text().slice(0, 1500));
		}
	});
	page.on('pageerror', (e) => console.log('pageerror:', e.message.slice(0, 1500)));
	page.on('worker', (w) => console.log('worker:', w.url().split('/').pop()));
}
