// The static server of the test app: the built site (build/), the ONNX packs and the tokenizer files.
//
//   bun run build && bun scripts/serve.mjs          (or: node scripts/serve.mjs)
//
//   /                 build/ (SvelteKit's static output; unknown paths get 200.html)
//   /packs/<pack>/<graph>.onnx[_data]   HTR_PACKS/<pack>/..., symbolic links followed
//   /model/<file>     tokenizer.json, tokenizer_config.json from HTR_MODEL
//   /ra-proxy/<host>/<path>   GET forwarded to Riksarkivet, for browsers the host's CORS headers do not admit;
//                     only oai-pmh.riksarkivet.se and lbiiif.riksarkivet.se, no redirects followed (RA_PROXY=0: off)
//
// Bound to 127.0.0.1 only. Range requests are answered (a browser resumes or caches large files with them), and
// every response carries the COOP/COEP headers that make the page cross-origin isolated, which the ONNX
// runtime's WASM threads need.
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const BUILD = path.join(root, 'build');
const PACKS = process.env.HTR_PACKS ?? '/mnt/scratch/gabriel/htr/onnx_1207';
const MODEL = process.env.HTR_MODEL ?? '/mnt/scratch/gabriel/htr/hub_stage_1207/from_hub/reader';
const PORT = Number(process.env.PORT ?? 8765);
const HOST = '127.0.0.1';

const PACK_NAMES = new Set(['fp32_web', 'fp32_web_g4', 'fp16', 'fp16_g4', 'q8', 'q4', 'q8v', 'int8dyn']);
const PACK_FILE = /^(vision_encoder|embed_tokens|decoder_model_merged)\.onnx(_data)?$/;
const MODEL_FILES = new Set(['tokenizer.json', 'tokenizer_config.json']);
const RA_HOSTS = new Set(['oai-pmh.riksarkivet.se', 'lbiiif.riksarkivet.se']);
const RA_PROXY = process.env.RA_PROXY !== '0';
const RA_LIMIT = 64 * 2 ** 20;

/** Forward a GET to one of RA_HOSTS and stream the answer back, at most RA_LIMIT bytes. */
async function proxy(request, response, pathname, search, headers) {
	const [, , host, ...rest] = pathname.split('/');
	if (!RA_PROXY || !RA_HOSTS.has(host) || request.method !== 'GET') {
		response.writeHead(404, { ...headers, 'Content-Type': 'text/plain; charset=utf-8' });
		return response.end('Not found\n');
	}
	const target = new URL(`https://${host}/${rest.map(encodeURIComponent).join('/')}${search}`);
	try {
		const upstream = await fetch(target, { redirect: 'error', signal: AbortSignal.timeout(60000) });
		const type = upstream.headers.get('content-type') ?? 'application/octet-stream';
		response.writeHead(upstream.status, { ...headers, 'Content-Type': type });
		let sent = 0;
		for await (const chunk of upstream.body ?? []) {
			sent += chunk.length;
			if (sent > RA_LIMIT) return response.destroy();
			response.write(chunk);
		}
		response.end();
	} catch (error) {
		if (response.headersSent) return response.destroy();
		response.writeHead(502, { ...headers, 'Content-Type': 'text/plain; charset=utf-8' });
		response.end(`${host}: ${error.cause?.code ?? error.name}\n`);
	}
}
const TYPES = {
	'.html': 'text/html; charset=utf-8',
	'.js': 'text/javascript; charset=utf-8',
	'.mjs': 'text/javascript; charset=utf-8',
	'.css': 'text/css; charset=utf-8',
	'.json': 'application/json; charset=utf-8',
	'.svg': 'image/svg+xml',
	'.png': 'image/png',
	'.jpg': 'image/jpeg',
	'.wasm': 'application/wasm',
	'.txt': 'text/plain; charset=utf-8',
};

/** The file a path stands for, or undefined. */
function resolve(pathname) {
	const parts = pathname.split('/').filter(Boolean);
	if (parts[0] === 'packs') {
		if (parts.length !== 3 || !PACK_NAMES.has(parts[1]) || !PACK_FILE.test(parts[2])) return undefined;
		return path.join(PACKS, parts[1], parts[2]);
	}
	if (parts[0] === 'model') {
		if (parts.length !== 2 || !MODEL_FILES.has(parts[1])) return undefined;
		return path.join(MODEL, parts[1]);
	}
	const file = path.join(BUILD, path.normalize(pathname));
	if (file !== BUILD && !file.startsWith(BUILD + path.sep)) return undefined;
	for (const candidate of [file, path.join(file, 'index.html'), `${file}.html`]) {
		if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return candidate;
	}
	// A route of the app that is not a file: the app's fallback page. A missing asset stays a 404.
	return path.extname(pathname) ? undefined : path.join(BUILD, '200.html');
}

const server = http.createServer((request, response) => {
	const headers = {
		'Cross-Origin-Opener-Policy': 'same-origin',
		'Cross-Origin-Embedder-Policy': 'require-corp',
		'Cross-Origin-Resource-Policy': 'same-origin',
		'Accept-Ranges': 'bytes',
		'Cache-Control': 'no-cache',
	};
	const end = (status, text) => {
		response.writeHead(status, { ...headers, 'Content-Type': 'text/plain; charset=utf-8' });
		response.end(text);
	};
	if (request.method !== 'GET' && request.method !== 'HEAD') return end(405, 'Method not allowed\n');
	let pathname;
	let search;
	try {
		const url = new URL(request.url, `http://${HOST}`);
		pathname = decodeURIComponent(url.pathname);
		search = url.search;
	} catch {
		return end(400, 'Bad request\n');
	}
	if (pathname.startsWith('/ra-proxy/')) return void proxy(request, response, pathname, search, headers);
	const file = resolve(pathname);
	let stat;
	try {
		stat = file && fs.statSync(file);
	} catch {
		stat = undefined;
	}
	if (!stat || !stat.isFile()) return end(404, 'Not found\n');
	const etag = `"${stat.size.toString(16)}-${Math.floor(stat.mtimeMs).toString(16)}"`;
	headers['Content-Type'] = TYPES[path.extname(file)] ?? 'application/octet-stream';
	headers.ETag = etag;
	headers['Last-Modified'] = stat.mtime.toUTCString();
	if (request.headers['if-none-match'] === etag) {
		response.writeHead(304, headers);
		return response.end();
	}
	let start = 0;
	let last = stat.size - 1;
	let status = 200;
	const range = /^bytes=(\d*)-(\d*)$/.exec(request.headers.range ?? '');
	if (
		range &&
		(range[1] || range[2]) &&
		(!request.headers['if-range'] || request.headers['if-range'] === etag)
	) {
		if (range[1]) {
			start = Number(range[1]);
			if (range[2]) last = Math.min(Number(range[2]), stat.size - 1);
		} else {
			start = Math.max(0, stat.size - Number(range[2]));
		}
		if (start > last || start >= stat.size) {
			response.writeHead(416, { ...headers, 'Content-Range': `bytes */${stat.size}` });
			return response.end();
		}
		status = 206;
		headers['Content-Range'] = `bytes ${start}-${last}/${stat.size}`;
	}
	headers['Content-Length'] = stat.size === 0 ? 0 : last - start + 1;
	response.writeHead(status, headers);
	if (request.method === 'HEAD' || stat.size === 0) return response.end();
	const stream = fs.createReadStream(file, { start, end: last });
	stream.on('error', () => response.destroy());
	response.on('close', () => stream.destroy());
	stream.pipe(response);
});

if (!fs.existsSync(path.join(BUILD, 'index.html'))) {
	console.error(`No built site in ${BUILD}: run "bun run build" first.`);
	process.exit(1);
}
server.listen(PORT, HOST, () => {
	console.log(
		`http://localhost:${PORT}  (bound to ${HOST}; site ${BUILD}; packs ${PACKS}; tokenizer ${MODEL})`,
	);
});
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => server.close(() => process.exit(0)));
