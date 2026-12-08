/**
 * The packs of the reader and the messages between the page and the reader worker
 * (initialize / read / cancel, one id per request; `state` and `tokens` messages while a request runs).
 */
import type { Block } from './answer';
import type { Graph } from './runner';

/** WebGPU, or the ONNX runtime's WebAssembly build on the CPU. */
export type Backend = 'webgpu' | 'wasm';

/**
 * How the backend is chosen.
 * - `auto`: WebGPU when the browser has a hardware adapter, else WASM (a software adapter is slower than WASM);
 *   a graph that cannot be created on WebGPU is created on WASM instead.
 * - `webgpu`: WebGPU on whatever adapter the browser gives, no falling back.
 * - `webgpu-software`: WebGPU on the browser's software (fallback) adapter, for tests without a GPU.
 * - `wasm`: the CPU.
 */
export type BackendChoice = 'auto' | 'webgpu' | 'webgpu-software' | 'wasm';

export type PackName = 'fp16' | 'fp16_g4' | 'q8' | 'q8v' | 'q4' | 'fp32_web';

export interface Pack {
	name: PackName;
	label: string;
	/** The plain name the page shows. */
	title: string;
	/** What is inside and how it reads, in a few words. */
	note: string;
	/** Bytes of the three weight files (vision, token table, decoder), as exported on 7 December. */
	bytes: [number, number, number];
	/** Which graphs (vision, token table, decoder) compute in float16: WebGPU needs `shader-f16` for those. */
	float16: [boolean, boolean, boolean];
	/**
	 * Vision attention heads computed together (export_onnx.py --attention-heads-per-step): fewer, larger GPU
	 * dispatches, and a largest buffer that many times one head's [tokens, tokens] matrix.
	 */
	headsPerStep?: number;
}

/**
 * runs/htr/onnx/make_packs.py; sizes from /mnt/scratch/gabriel/htr/onnx_1207. In the order to try them; the
 * notes on accuracy are from the measurements on the test pages with the CPU runtime (7-8 December).
 * The int8dyn pack is left out: its MatMulInteger and DynamicQuantizeLinear have no WebGPU kernel.
 */
export const PACKS: readonly Pack[] = [
	{
		name: 'fp16',
		title: 'Best quality',
		label: 'fp16',
		note: 'float16 throughout; reads as the PyTorch model on the test pages. Needs shader-f16.',
		bytes: [877_957_344, 148_504_576, 379_445_248],
		float16: [true, true, true],
	},
	{
		name: 'fp16_g4',
		title: 'Best quality, faster vision on large GPUs',
		label: 'fp16, 4 heads at once',
		note: 'fp16 with the vision attention 4 heads at a time: fewer GPU steps, 4x the largest buffer. Needs shader-f16.',
		bytes: [877_957_344, 148_504_576, 379_445_248],
		float16: [true, true, true],
		headsPerStep: 4,
	},
	{
		name: 'q8',
		title: 'Smaller',
		label: 'q8',
		note: 'float16 vision and token table, 8-bit decoder; same tokens as fp16 on 4 pages of 5. Needs shader-f16.',
		bytes: [877_957_344, 148_504_576, 219_727_872],
		float16: [true, true, false],
	},
	{
		name: 'q8v',
		title: 'Smallest, works without shader-f16',
		label: 'q8v',
		note: '8-bit vision and decoder in float32 arithmetic, float16 token table; the smallest vision encoder.',
		bytes: [584_992_512, 148_504_576, 219_727_872],
		float16: [false, true, false],
	},
	{
		name: 'q4',
		title: 'Compact, boxes less reliable',
		label: 'q4',
		note: 'float16 vision, 4-bit decoder and token table; the smallest, but box tags change on half the pages.',
		bytes: [877_957_344, 47_567_872, 121_967_616],
		float16: [true, false, false],
	},
	{
		name: 'fp32_web',
		title: 'Reference float32 (testing)',
		label: 'fp32 (test)',
		note: 'float32, the reference export: 2.8 GB, for tests and adapters without shader-f16.',
		bytes: [1_755_914_688, 297_009_152, 758_890_496],
		float16: [false, false, false],
	},
];

export type WorkerPhase = 'idle' | 'loading' | 'ready' | 'reading' | 'error';

export interface WorkerState {
	phase: WorkerPhase;
	label: string;
	backend: Backend;
	/** Percent of the bytes to download, while loading. */
	progress?: number | undefined;
	/** What is happening now, for the status line. */
	step?: LoadStep | ReadStep | undefined;
	/** Date.now() when that step began: the page ticks a timer from it. */
	since?: number | undefined;
	/** Bytes over all files of the pack, while loading. */
	bytes?: { done: number; total: number; perSecond: number; fromDisk: boolean } | undefined;
}

export type LoadStep = 'download' | 'session';
export type ReadStep = 'prepare' | 'vision' | 'prefill' | 'decode';

/** The WebGPU adapter the worker runs on (or would run on). */
export interface AdapterReport {
	vendor: string;
	architecture: string;
	device: string;
	description: string;
	/** A software adapter (SwiftShader in Chrome). */
	fallback: boolean;
	shaderF16: boolean;
	features: string[];
	/** Limits of the device the runtime uses (it asks for the adapter's maxima, not WebGPU's defaults). */
	maxBufferSize: number;
	maxStorageBufferBindingSize: number;
}

/** Where the nodes of one graph run, from the runtime's own log of its node placement. */
export interface Placement {
	/** Nodes by execution provider, e.g. { WebGpuExecutionProvider: 5040, CPUExecutionProvider: 12 }. */
	nodes: Record<string, number>;
	/** The operators of the nodes that are not on WebGPU, with their counts. */
	cpuOperators: Record<string, number>;
}

export interface SessionReport {
	graph: Graph;
	/** What the session was created on. */
	backend: Backend;
	/** The error of the attempt on WebGPU, when the graph fell back to WASM. */
	fallbackReason?: string | undefined;
	placement?: Placement | undefined;
	bytes: number;
	fromCache: boolean;
	/** Why the files could not be kept in the browser for the next visit. */
	keepError?: string | undefined;
	downloadSeconds: number;
	createSeconds: number;
}

export interface InitializeOptions {
	/** The folder of the packs, ending in `/`: `<modelBase><pack>/<graph>.onnx`. */
	modelBase: string;
	/** The folder with tokenizer.json and tokenizer_config.json, ending in `/`. */
	tokenizerBase: string;
	/** The folder with the ONNX runtime's wasm build (static/ort), ending in `/`. */
	ortBase: string;
	pack: PackName;
	backend: BackendChoice;
	/** Graphs to run on the CPU (WASM) even when the others are on WebGPU. */
	cpuGraphs?: Graph[];
	/** Keep the downloaded files in the browser's Cache Storage. */
	cache?: boolean;
	/** Post every line the runtime logs while it creates the sessions. */
	verbose?: boolean;
	/** WASM threads; 0 lets the worker choose. */
	threads?: number;
	/** For tests: treat the device's largest buffer as this many bytes when checking a page's size. */
	bufferLimit?: number;
}

export interface InitializeResult {
	pack: PackName;
	backend: Backend;
	adapter?: AdapterReport | undefined;
	sessions: SessionReport[];
	/** The decoder's key/value cache stays in GPU buffers between steps (else it is read back each step). */
	kvOnGpu: boolean;
	wasmThreads: number;
	crossOriginIsolated: boolean;
	loadSeconds: number;
	/** The warm-up read at the end of the load (WebGPU only), included in loadSeconds. */
	warmupSeconds?: number | undefined;
	runtime: string;
}

export interface ReadOptions {
	maxNewTokens?: number;
	/** `published`: penalty 1.1, no 10-gram twice, forced end at the limit. `plain`: argmax only. */
	rule?: 'published' | 'plain';
	/** Scale the image down to at most this many pixels on its longer side before reading; 0: as it is. */
	maxSide?: number;
}

/** The image as the model sees it. */
export interface PageReport {
	width: number;
	height: number;
	/** The size the model was given: the image's, unless `maxSide` scaled it down. */
	readWidth: number;
	readHeight: number;
	contentSize: [number, number];
	imageSize: [number, number];
	rows: number;
	cols: number;
	/** SHA-256 (hex) of the decoded R, G, B bytes: a test compares it with Pillow's decoding. */
	pixelHash: string;
	/**
	 * With the vision encoder on WebGPU: the bytes of its largest buffer for this page (one attention matrix,
	 * patches x patches values) and the largest buffer the device allows.
	 */
	largestBuffer?: { bytes: number; limit: number } | undefined;
}

/** The name of the error of a page whose attention matrix is larger than the device's largest buffer. */
export const PAGE_TOO_LARGE = 'PageTooLarge';

/** The answer so far, while it is being written. */
export interface TokensReport {
	tokens: number;
	raw: string;
	seconds: number;
}

export interface ReadResult {
	page: PageReport;
	newIds: number[];
	raw: string;
	blocks: Block[];
	tokens: number;
	finish: 'stop' | 'length' | 'stopped';
	ended: boolean;
	prefixLength: number;
	preprocessSeconds: number;
	visionSeconds: number;
	firstStepSeconds: number;
	decodeSeconds: number;
	/** Steps after the first: seconds inside `session.run`, summed; the rest of decodeSeconds is JavaScript. */
	runSeconds: number;
	/** New tokens a second after the first decoder call (which reads the whole page at once). */
	tokensPerSecond: number;
}

export type WorkerRequest =
	| ({ type: 'initialize'; id: string } & InitializeOptions)
	| ({ type: 'read'; id: string; image: Blob } & ReadOptions)
	| { type: 'cancel'; id: string; targetId: string };

export type WorkerResponse =
	| { type: 'state'; state: WorkerState }
	| { type: 'log'; line: string }
	| { type: 'page'; id: string; page: PageReport }
	| { type: 'tokens'; id: string; tokens: TokensReport }
	| { type: 'result'; id: string; result: unknown }
	| { type: 'error'; id: string; error: { name: string; message: string; fitSide?: number | undefined } };
