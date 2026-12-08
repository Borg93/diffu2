import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vite';

export default defineConfig({
	plugins: [
		sveltekit({
			compilerOptions: {
				// Force runes mode for the project, except for libraries. Can be removed in svelte 6.
				runes: ({ filename }) => (filename.split(/[/\\]/).includes('node_modules') ? undefined : true),
			},
			// A static site: the page is prerendered and everything runs in the browser.
			adapter: adapter({ fallback: '200.html' }),
		}),
	],
	worker: { format: 'es' },
	// onnxruntime-web loads its own wasm build (served from static/ort); pre-bundling it breaks the wasm paths.
	optimizeDeps: { exclude: ['onnxruntime-web'] },
});
