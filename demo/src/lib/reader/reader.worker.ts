/// <reference lib="webworker" />
/**
 * The reader worker: the three ONNX graphs of one pack on onnxruntime-web (WebGPU, or WASM on the CPU), and pages
 * read with them. The model lives here so that the page stays responsive; the page talks to it through
 * `ReaderClient` (`reader.svelte.ts`).
 *
 * A worker holds one pack on one backend for its life: the page starts a new worker for another choice, which
 * frees the old one's GPU buffers and WASM memory at once. Requests run one at a time, a request can be
 * cancelled, and every tensor is disposed after use (the KV cache at every step).
 */
import { Tokenizer } from '@huggingface/tokenizers';
import * as ort from 'onnxruntime-web/webgpu';
import { CONNECTIONS, Pool, download, head, openStore } from './download';
import { gridOf, preprocess, resizeBilinear } from './preprocess';
import { GRAPHS, MAX_NEW, PLAIN, PUBLISHED, Runner, decoderOutputLocations, type Graph } from './runner';
import {
	PACKS,
	PAGE_TOO_LARGE,
	type AdapterReport,
	type Backend,
	type BackendChoice,
	type InitializeOptions,
	type InitializeResult,
	type LoadStep,
	type PageReport,
	type Placement,
	type ReadOptions,
	type ReadResult,
	type SessionReport,
	type WorkerRequest,
	type WorkerResponse,
	type WorkerState,
} from './types';

const ORT_BUILD = 'ort-wasm-simd-threaded.asyncify';
/** At most this often is the text so far decoded and posted while the answer is written. */
const TOKENS_EVERY_MS = 80;

const scope = self as unknown as DedicatedWorkerGlobalScope;
const post = (msg: WorkerResponse) => scope.postMessage(msg);

// The runtime writes its log through the console (every level through console.error). Its node placement (which
// execution provider each node of a graph got) is only in that log, at verbose level, so the console is tapped
// here, before the runtime starts. A session made at verbose level also logs every GPU program of every run at
// info level; those lines are dropped here, the runtime's warnings and errors are shown.
let collecting: string[] | undefined;
let forward = false;
for (const level of ['log', 'info', 'debug', 'warn', 'error'] as const) {
	const original = console[level].bind(console);
	console[level] = (...args: unknown[]) => {
		const line = args.map((x) => (typeof x === 'string' ? x : String(x))).join(' ');
		if (collecting) {
			collecting.push(line);
			if (forward) post({ type: 'log', line });
		}
		if (/\[[VI]:onnxruntime:/.test(line)) return;
		original(...args);
	};
}

let backend: Backend = 'webgpu';
/** With the vision encoder on WebGPU: bytes of one value of its attention and the device's largest buffer. */
let visionOnGpu: { bytesPerValue: number; limit: number } | undefined;
let loadedPack: (typeof PACKS)[number] | undefined;
/** Tokens beside the patches in the vision encoder's attention (its class tokens), rounded up. */
const VISION_EXTRA_TOKENS = 16;
let configured: string | undefined;
let reader: Promise<{ runner: Runner; result: InitializeResult }> | undefined;
let queue: Promise<unknown> = Promise.resolve();

interface Job {
	id: string;
	cancelled: boolean;
	complete: boolean;
	/** The answer is being written: a cancel stops the loop and the request ends with what was written. */
	writing: boolean;
}
const jobs = new Map<string, Job>();

function state(phase: WorkerState['phase'], label: string, progress?: number, step?: WorkerState['step']) {
	post({
		type: 'state',
		state: { phase, label, backend, ...(progress == null ? {} : { progress }), step, since: Date.now() },
	});
}

function asError(e: unknown): Error {
	if (e instanceof Error) return e;
	// The runtime throws numbers (a C++ exception's address) and strings.
	return new Error(typeof e === 'string' ? e : `The ONNX runtime failed (${String(e)}).`);
}

function abortError() {
	const e = new Error('The request was cancelled.');
	e.name = 'AbortError';
	return e;
}
function checkCancelled(job: Job) {
	if (job.cancelled) throw abortError();
}

function fail(job: Job, e: unknown) {
	if (job.complete) return;
	job.complete = true;
	jobs.delete(job.id);
	const err = asError(e);
	const fitSide = (err as Error & { fitSide?: number }).fitSide;
	post({ type: 'error', id: job.id, error: { name: err.name, message: err.message, fitSide } });
}

function succeed(job: Job, result: unknown) {
	if (job.complete) return;
	if (!job.writing) checkCancelled(job);
	job.complete = true;
	jobs.delete(job.id);
	post({ type: 'result', id: job.id, result });
}

/** Run model work one request at a time. */
function serial<T>(job: Job, work: () => Promise<T>): Promise<T> {
	const run = queue.then(async () => {
		checkCancelled(job);
		return work();
	});
	queue = run.catch(() => undefined);
	return run;
}

function describe(adapter: GPUAdapter | GPUDevice, info: GPUAdapterInfo): AdapterReport {
	return {
		vendor: info.vendor,
		architecture: info.architecture,
		device: info.device,
		description: info.description,
		fallback: info.isFallbackAdapter,
		shaderF16: adapter.features.has('shader-f16'),
		features: [...adapter.features].sort(),
		maxBufferSize: adapter.limits.maxBufferSize,
		maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
	};
}

/**
 * WebGPU when the browser has a hardware adapter; a software fallback (SwiftShader) is slower than WASM, so
 * `auto` takes WASM there. The other choices are the page's manual override.
 */
async function pickBackend(
	choice: BackendChoice,
): Promise<{ backend: Backend; adapter?: GPUAdapter; device?: GPUDevice }> {
	if (choice === 'wasm') return { backend: 'wasm' };
	const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
	if (!gpu) {
		if (choice === 'auto') return { backend: 'wasm' };
		throw new Error('This browser has no WebGPU (navigator.gpu is missing).');
	}
	if (choice === 'webgpu-software') {
		const adapter = await gpu.requestAdapter({ forceFallbackAdapter: true });
		if (!adapter) throw new Error('This browser gave no software (fallback) WebGPU adapter.');
		// The runtime asks for its own adapter by power preference only, so the software adapter's device is made
		// here and handed over, with the features and limits the runtime's WebGPU provider asks for itself
		// (onnxruntime/core/providers/webgpu/webgpu_context.cc).
		const wanted = [
			'chromium-experimental-subgroup-matrix',
			'timestamp-query',
			'shader-f16',
			'subgroups',
		] as GPUFeatureName[];
		const limits = adapter.limits;
		const device = await adapter.requestDevice({
			requiredFeatures: wanted.filter((name) => adapter.features.has(name)),
			requiredLimits: {
				maxBindGroups: limits.maxBindGroups,
				maxComputeWorkgroupStorageSize: limits.maxComputeWorkgroupStorageSize,
				maxComputeWorkgroupsPerDimension: limits.maxComputeWorkgroupsPerDimension,
				maxStorageBuffersPerShaderStage: limits.maxStorageBuffersPerShaderStage,
				maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
				maxBufferSize: limits.maxBufferSize,
				maxComputeInvocationsPerWorkgroup: limits.maxComputeInvocationsPerWorkgroup,
				maxComputeWorkgroupSizeX: limits.maxComputeWorkgroupSizeX,
				maxComputeWorkgroupSizeY: limits.maxComputeWorkgroupSizeY,
				maxComputeWorkgroupSizeZ: limits.maxComputeWorkgroupSizeZ,
			},
		});
		return { backend: 'webgpu', adapter, device };
	}
	const adapter =
		(await gpu.requestAdapter({ powerPreference: 'high-performance' })) ?? (await gpu.requestAdapter());
	if (choice === 'webgpu') {
		if (!adapter) throw new Error('This browser gave no WebGPU adapter.');
		return { backend: 'webgpu', adapter };
	}
	return adapter && !adapter.info.isFallbackAdapter ? { backend: 'webgpu', adapter } : { backend: 'wasm' };
}

/** A buffer of `size` bytes; past what the browser allows for an ArrayBuffer, a WebAssembly memory instead. */
function allocate(size: number): ArrayBuffer {
	try {
		return new ArrayBuffer(size);
	} catch (e) {
		if (!(e instanceof RangeError)) throw e;
		const pages = Math.ceil(size / 65536);
		return new WebAssembly.Memory({ initial: pages, maximum: pages }).buffer;
	}
}

/**
 * The runtime's log of a session's node placement (verbose level, session_state.cc):
 *   "Node placements" / " All nodes placed on [P]. Number of nodes: N", or, for each provider,
 *   " Node(s) placed on [P]. Number of nodes: N" followed by one line "  Op (node name)" for each node.
 * Counts the operators of the nodes that did not get the WebGPU provider.
 */
function placementOf(lines: readonly string[]): Placement | undefined {
	const nodes: Record<string, number> = {};
	const cpuOperators: Record<string, number> = {};
	let provider: string | undefined;
	for (const line of lines) {
		if (!line.includes('VerifyEachNodeIsAssignedToAnEp]')) continue;
		const placed = line.match(/placed on \[(\w+)\]\. Number of nodes: (\d+)/);
		if (placed) {
			provider = placed[1]!;
			nodes[provider] = Number(placed[2]);
			continue;
		}
		const node = line.match(/VerifyEachNodeIsAssignedToAnEp\]\s+([A-Za-z0-9_.:]+) \(/);
		if (node && provider && provider !== 'WebGpuExecutionProvider') {
			cpuOperators[node[1]!] = (cpuOperators[node[1]!] ?? 0) + 1;
		}
	}
	return Object.keys(nodes).length ? { nodes, cpuOperators } : undefined;
}

/**
 * Whether the decoder's key/value cache stays in GPU buffers between steps. Not with a device handed to the
 * runtime: its WebGPU provider then names its device by a context id of 1 or more, while the runtime's WASM
 * API binds GPU outputs to device 0 (onnxruntime/wasm/api.cc, "WebGPU_Buf"), and the run fails with
 * "Failed to find allocator for device". The cache is then read back to the CPU after every step.
 */
const kvOnGpu = (on: Backend, device: GPUDevice | undefined) => on === 'webgpu' && !device;

async function createSession(
	graph: Graph,
	on: Backend,
	model: Uint8Array,
	weights: Uint8Array,
	weightsName: string,
	device: GPUDevice | undefined,
): Promise<{ session: ort.InferenceSession; placement: Placement | undefined; seconds: number }> {
	const started = performance.now();
	const lines: string[] = [];
	collecting = lines;
	try {
		const session = await ort.InferenceSession.create(model, {
			executionProviders: [on === 'webgpu' ? (device ? { name: 'webgpu', device } : 'webgpu') : 'wasm'],
			externalData: [{ path: weightsName, data: weights }],
			// Verbose while the session is made, for the node placement; the runs log warnings only.
			logSeverityLevel: 0,
			...(graph === 'decoder_model_merged' && kvOnGpu(on, device)
				? { preferredOutputLocation: decoderOutputLocations() }
				: {}),
		});
		return { session, placement: placementOf(lines), seconds: (performance.now() - started) / 1000 };
	} finally {
		collecting = undefined;
	}
}

function load(options: InitializeOptions): Promise<{ runner: Runner; result: InitializeResult }> {
	reader ??= (async () => {
		const started = performance.now();
		const pack = PACKS.find((x) => x.name === options.pack);
		if (!pack) throw new Error(`Unknown pack: ${options.pack}`);
		loadedPack = pack;
		const picked = await pickBackend(options.backend);
		backend = picked.backend;
		forward = options.verbose ?? false;
		state('loading', 'Starting');
		let adapter = picked.adapter ? describe(picked.adapter, picked.adapter.info) : undefined;

		const isolated = scope.crossOriginIsolated;
		const onCpu = new Set<Graph>(options.cpuGraphs ?? []);
		// A float16 graph on an adapter without shader-f16: in `auto` it goes to the CPU without being tried.
		const needsF16 = (graph: Graph) =>
			pack.float16[GRAPHS.indexOf(graph)]! &&
			picked.adapter !== undefined &&
			!picked.adapter.features.has('shader-f16');
		const someOnCpu =
			backend === 'wasm' || onCpu.size > 0 || (options.backend === 'auto' && GRAPHS.some(needsF16));
		const threads =
			options.threads || (someOnCpu && isolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1);
		ort.env.wasm.numThreads = isolated ? threads : 1;
		// The runtime is served from this site, the build that matches the installed onnxruntime-web.
		ort.env.wasm.wasmPaths = {
			mjs: `${options.ortBase}${ORT_BUILD}.mjs`,
			wasm: `${options.ortBase}${ORT_BUILD}.wasm`,
		};
		ort.env.logLevel = 'warning';

		const text = async (name: string) => {
			const res = await fetch(`${options.tokenizerBase}${name}`);
			if (!res.ok) throw new Error(`Could not load ${name} (${res.status}).`);
			return (await res.json()) as object;
		};
		const tokenizer = new Tokenizer(await text('tokenizer.json'), await text('tokenizer_config.json'));

		// All six files at once over one pool of connections (large files in range chunks), each graph's session
		// made as soon as its two files are in. All of a pack's bytes are in JavaScript memory at the peak.
		const store = (options.cache ?? false) ? await openStore() : undefined;
		const pool = new Pool(CONNECTIONS);
		const urls = GRAPHS.flatMap((graph) => {
			const base = `${options.modelBase}${pack.name}/${graph}.onnx`;
			return [base, `${base}_data`];
		});
		const heads = await Promise.all(urls.map(head));
		const total = heads.reduce((sum, h) => sum + h.size, 0) || pack.bytes.reduce((a, b) => a + b, 0);
		let loaded = 0;
		let fromDisk = 0;
		const downloadStarted = performance.now();
		let label = `Downloading ${pack.label}`;
		let step: LoadStep = 'download';
		let since = Date.now();
		let lastPost = 0;
		const report = (force = false) => {
			const now = performance.now();
			if (!force && now - lastPost < 100) return;
			lastPost = now;
			const seconds = (now - downloadStarted) / 1000;
			post({
				type: 'state',
				state: {
					phase: 'loading',
					label,
					backend,
					progress: Math.min(100, (100 * loaded) / total),
					step,
					since,
					bytes: {
						done: loaded,
						total,
						perSecond: seconds > 0 ? loaded / seconds : 0,
						fromDisk: loaded > 0 && fromDisk >= loaded / 2,
					},
				},
			});
		};
		const files = heads.map((h) =>
			download(h, {
				pool,
				store,
				allocate,
				onBytes: (n) => {
					loaded += n;
					report();
				},
			}).then((d) => {
				if (d.fromCache) fromDisk += d.data.byteLength;
				return d;
			}),
		);
		// No unhandled rejection for files not awaited yet when an earlier one fails.
		for (const f of files) f.catch(() => undefined);
		report(true);
		const sessions: Partial<Record<Graph, ort.InferenceSession>> = {};
		const reports: SessionReport[] = [];
		for (const [index, graph] of GRAPHS.entries()) {
			label = `Downloading ${pack.label}`;
			step = 'download';
			report(true);
			const model = await files[2 * index]!;
			const weights = await files[2 * index + 1]!;
			let on: Backend = onCpu.has(graph) ? 'wasm' : backend;
			let fallbackReason: string | undefined;
			if (on === 'webgpu' && options.backend === 'auto' && needsF16(graph)) {
				on = 'wasm';
				fallbackReason = 'the adapter has no shader-f16, which this float16 graph needs';
			}
			let made: Awaited<ReturnType<typeof createSession>>;
			label = `Creating session ${index + 1} of 3, ${graph.replace(/_/g, ' ')}, on ${on === 'webgpu' ? 'WebGPU' : 'WASM'}`;
			step = 'session';
			since = Date.now();
			report(true);
			try {
				made = await createSession(graph, on, model.data, weights.data, `${graph}.onnx_data`, picked.device);
			} catch (e) {
				if (on !== 'webgpu' || options.backend !== 'auto') throw asError(e);
				// `auto` only: a graph that WebGPU refuses runs on the CPU, and the page says so.
				fallbackReason = asError(e).message;
				on = 'wasm';
				label = `Creating session ${index + 1} of 3, ${graph.replace(/_/g, ' ')}, on WASM (WebGPU refused it)`;
				since = Date.now();
				report(true);
				made = await createSession(graph, on, model.data, weights.data, `${graph}.onnx_data`, undefined);
			}
			sessions[graph] = made.session;
			reports.push({
				graph,
				backend: on,
				fallbackReason,
				placement: made.placement,
				bytes: model.data.byteLength + weights.data.byteLength,
				fromCache: weights.fromCache,
				keepError: weights.keepError ?? model.keepError,
				downloadSeconds: model.seconds + weights.seconds,
				createSeconds: made.seconds,
			});
			if (on === 'webgpu') {
				// The device the runtime really runs on: the one handed in (the software adapter's), else its own.
				const used = picked.device ?? ((await ort.env.webgpu.device) as GPUDevice | undefined);
				if (used) adapter = describe(used, used.adapterInfo);
				if (used && graph === 'vision_encoder') {
					const limit = Math.min(used.limits.maxStorageBufferBindingSize, used.limits.maxBufferSize);
					visionOnGpu = {
						bytesPerValue: (pack.float16[0] ? 2 : 4) * (pack.headsPerStep ?? 1),
						limit: options.bufferLimit ? Math.min(limit, options.bufferLimit) : limit,
					};
				}
			}
		}
		const runner = new Runner(
			ort.Tensor,
			{
				vision: sessions.vision_encoder!,
				embed: sessions.embed_tokens!,
				decoder: sessions.decoder_model_merged!,
			},
			tokenizer,
			{ logSeverityLevel: 2 },
		);
		// A warm-up read of a blank 64 x 64 image (vision, first step, one more token): WebGPU compiles its shaders
		// on first use, and this way that is paid here rather than on the first page. Shapes that differ on a real
		// page may still compile a few more.
		let warmupSeconds: number | undefined;
		if (reports.some((r) => r.backend === 'webgpu')) {
			label = 'Warming up (compiling GPU shaders)';
			step = 'session';
			since = Date.now();
			report(true);
			const warmStarted = performance.now();
			const blank = preprocess(new Uint8ClampedArray(64 * 64 * 4).fill(255), 64, 64, 4);
			await runner.read(blank, { maxNewTokens: 2 });
			warmupSeconds = (performance.now() - warmStarted) / 1000;
		}
		const result: InitializeResult = {
			warmupSeconds,
			pack: pack.name,
			backend,
			adapter: backend === 'webgpu' ? adapter : undefined,
			sessions: reports,
			kvOnGpu: kvOnGpu(reports.find((r) => r.graph === 'decoder_model_merged')!.backend, picked.device),
			wasmThreads: ort.env.wasm.numThreads ?? 1,
			crossOriginIsolated: isolated,
			loadSeconds: (performance.now() - started) / 1000,
			runtime: `onnxruntime-web ${ort.env.versions.web ?? ''}`,
		};
		state('ready', `${pack.label} ready`);
		return { runner, result };
	})().catch((e) => {
		reader = undefined;
		const err = asError(e);
		state('error', err.message);
		throw err;
	});
	return reader;
}

/** SHA-256 (hex) of the decoded R, G, B bytes: a test compares the browser's decoding with Pillow's. */
async function pixelHash(pixels: Uint8ClampedArray): Promise<string> {
	const rgb = new Uint8Array((pixels.length / 4) * 3);
	for (let i = 0, j = 0; i < pixels.length; i += 4, j += 3) {
		rgb[j] = pixels[i]!;
		rgb[j + 1] = pixels[i + 1]!;
		rgb[j + 2] = pixels[i + 2]!;
	}
	const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', rgb));
	return [...digest].map((byte) => byte.toString(16).padStart(2, '0')).join('');
}

/** The image's pixels as stored: no colour management, no alpha premultiplication. */
async function decodeImage(image: Blob): Promise<ImageData> {
	const bitmap = await createImageBitmap(image, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
	try {
		const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
		const context = canvas.getContext('2d', { willReadFrequently: true });
		if (!context) throw new Error('This browser gave no 2D canvas in the worker.');
		context.drawImage(bitmap, 0, 0);
		return context.getImageData(0, 0, bitmap.width, bitmap.height);
	} finally {
		bitmap.close();
	}
}

interface Decoded {
	data: Uint8ClampedArray | Uint8Array;
	width: number;
	height: number;
}

/** The image scaled down so that its longer side is at most `maxSide` pixels (Pillow's bilinear), or itself. */
function scaleToSide(pixels: Decoded, maxSide: number): Decoded {
	const longer = Math.max(pixels.width, pixels.height);
	if (!(maxSide > 0) || longer <= maxSide) return pixels;
	const width = Math.max(1, Math.round((pixels.width * maxSide) / longer));
	const height = Math.max(1, Math.round((pixels.height * maxSide) / longer));
	// Three channels come back; the fourth is filled in so that the rest sees the same layout.
	const rgb = resizeBilinear(pixels.data, pixels.width, pixels.height, 4, width, height);
	const data = new Uint8Array(width * height * 4);
	for (let i = 0, j = 0; j < rgb.length; i += 4, j += 3) {
		data[i] = rgb[j]!;
		data[i + 1] = rgb[j + 1]!;
		data[i + 2] = rgb[j + 2]!;
		data[i + 3] = 255;
	}
	return { data, width, height };
}

/** The vision encoder's largest buffer: one head's attention, (patches + class tokens) squared values. */
function attentionBytes(grid: { rows: number; cols: number }, bytesPerValue: number): number {
	const tokens = grid.rows * grid.cols + VISION_EXTRA_TOKENS;
	return tokens * tokens * bytesPerValue;
}

/** The longest side (a multiple of 16 px) at which the page's attention matrix fits the device. */
function sideThatFits(
	width: number,
	height: number,
	vision: { bytesPerValue: number; limit: number },
): number {
	const longer = Math.max(width, height);
	for (let side = Math.floor(Math.min(longer, 2048) / 16) * 16; side > 16; side -= 16) {
		const w = Math.max(1, Math.round((width * side) / longer));
		const h = Math.max(1, Math.round((height * side) / longer));
		if (attentionBytes(gridOf(w, h), vision.bytesPerValue) <= vision.limit) return side;
	}
	return 16;
}

async function read(image: Blob, options: ReadOptions, job: Job): Promise<ReadResult> {
	if (!reader) throw new Error('Load a pack before reading a page.');
	const { runner } = await reader;
	return serial(job, async () => {
		state('reading', 'Preparing the page', undefined, 'prepare');
		const started = performance.now();
		const pixels = await decodeImage(image);
		const given = scaleToSide(pixels, options.maxSide ?? 0);
		const largestBuffer = visionOnGpu && {
			bytes: attentionBytes(gridOf(given.width, given.height), visionOnGpu.bytesPerValue),
			limit: visionOnGpu.limit,
		};
		if (visionOnGpu && largestBuffer && largestBuffer.bytes > largestBuffer.limit) {
			const { rows, cols } = gridOf(given.width, given.height);
			const fitSide = sideThatFits(given.width, given.height, visionOnGpu);
			const mb = (n: number) => `${(n / 2 ** 20).toFixed(0)} MiB`;
			throw Object.assign(
				new Error(
					`This page is too large for this WebGPU adapter: ${rows} x ${cols} patches need one buffer of ` +
						`${mb(largestBuffer.bytes)} in the vision encoder, and the adapter allows ${mb(largestBuffer.limit)}. ` +
						`Scaled down to ${fitSide} px on its longer side it fits.` +
						(visionOnGpu.bytesPerValue > 2 && loadedPack?.headsPerStep
							? ' Or load the fp16 pack (one head at a time, a quarter of the buffer).'
							: ''),
				),
				{ name: PAGE_TOO_LARGE, fitSide },
			);
		}
		const page = preprocess(given.data, given.width, given.height, 4);
		const report: PageReport = {
			width: pixels.width,
			height: pixels.height,
			readWidth: given.width,
			readHeight: given.height,
			largestBuffer,
			contentSize: page.contentSize,
			imageSize: page.imageSize,
			rows: page.rows,
			cols: page.cols,
			pixelHash: await pixelHash(pixels.data),
		};
		const preprocessSeconds = (performance.now() - started) / 1000;
		post({ type: 'page', id: job.id, page: report });
		checkCancelled(job);
		state('reading', `Encoding the page (${page.rows} x ${page.cols} patches)`, undefined, 'vision');
		const decodeStarted = { at: 0 };
		let posted = 0;
		try {
			const result = await runner.read(page, {
				maxNewTokens: options.maxNewTokens ?? MAX_NEW,
				rule: options.rule === 'plain' ? PLAIN : PUBLISHED,
				cancelled: () => job.cancelled,
				onVisionDone: () =>
					state('reading', 'First decoder step (the whole page at once)', undefined, 'prefill'),
				onToken: async (_token, ids, step) => {
					const now = performance.now();
					if (step === 0) {
						decodeStarted.at = now;
						job.writing = true;
						state('reading', 'Writing', undefined, 'decode');
					}
					// A turn of the event loop between steps, so that a Stop from the page reaches this worker.
					await new Promise((resolve) => setTimeout(resolve, 0));
					if (step > 0 && now - posted < TOKENS_EVERY_MS && (step + 1) % 8 !== 0) return;
					posted = now;
					post({
						type: 'tokens',
						id: job.id,
						tokens: { tokens: step + 1, raw: runner.answer(ids), seconds: (now - decodeStarted.at) / 1000 },
					});
				},
			});
			const after = result.decodeSeconds - result.firstStepSeconds;
			return {
				page: report,
				newIds: result.newIds,
				raw: result.raw,
				blocks: result.blocks,
				tokens: result.tokens,
				finish: result.finish,
				ended: result.ended,
				prefixLength: result.prefixLength,
				preprocessSeconds,
				visionSeconds: result.visionSeconds,
				firstStepSeconds: result.firstStepSeconds,
				decodeSeconds: result.decodeSeconds,
				runSeconds: result.runSeconds,
				tokensPerSecond: result.tokens > 1 && after > 0 ? (result.tokens - 1) / after : 0,
			};
		} finally {
			state('ready', 'Ready');
		}
	});
}

async function handle(msg: WorkerRequest, job: Job) {
	try {
		if (msg.type === 'initialize') {
			const key = JSON.stringify([msg.modelBase, msg.pack, msg.backend, msg.cpuGraphs ?? []]);
			if (configured && configured !== key) throw new Error('This worker already holds another pack.');
			configured = key;
			const { result } = await load(msg);
			succeed(job, result);
		} else if (msg.type === 'read') {
			succeed(job, await read(msg.image, msg, job));
		}
	} catch (e) {
		fail(job, e);
	}
}

scope.addEventListener('message', ({ data }: MessageEvent<WorkerRequest>) => {
	if (data.type === 'cancel') {
		const job = jobs.get(data.targetId);
		if (job) {
			job.cancelled = true;
			if (!job.writing) fail(job, abortError());
		}
		return;
	}
	if (jobs.has(data.id)) {
		post({
			type: 'error',
			id: data.id,
			error: { name: 'Error', message: 'A request with this ID is already running.' },
		});
		return;
	}
	const job: Job = { id: data.id, cancelled: false, complete: false, writing: false };
	jobs.set(data.id, job);
	void handle(data, job);
});
