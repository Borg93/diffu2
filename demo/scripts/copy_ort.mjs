// Serve ONNX Runtime's wasm build from this site (static/ort), the build of the installed onnxruntime-web,
// instead of a CDN. Runs before dev and build.
import fs from 'node:fs';
import path from 'node:path';
const root = path.resolve(import.meta.dirname, '..');
const dist = path.join(root, 'node_modules/onnxruntime-web/dist');
const out = path.join(root, 'static/ort');
fs.mkdirSync(out, { recursive: true });
for (const f of ['ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm']) {
	fs.copyFileSync(path.join(dist, f), path.join(out, f));
}
