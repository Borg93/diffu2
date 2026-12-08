/**
 * The reader's three ONNX graphs driven as `runs/htr/onnx/run_onnx.py` drives them: the vision encoder with the
 * position weights computed here, the token table, and the greedy loop over the decoder with its KV cache, under
 * the decoding rule of the published scores (`runs/htr/onnx/read_split.py`).
 *
 * The ONNX runtime and the tokenizer are handed in, so the same code runs on onnxruntime-web in the worker and on
 * onnxruntime-node in the Node check (`test/step_a.ts`), which compares its token ids with the Python runner's.
 */
import type { Tokenizer } from '@huggingface/tokenizers';
import type { InferenceSession, Tensor as OrtTensor, TensorConstructor } from 'onnxruntime-common';
import { PROMPT, answerOf, splitBlocks, type Block } from './answer';
import { PATCH, SOURCE_GRID, positionWeights, type Page } from './preprocess';

export const LAYERS = 10;
export const KV_HEADS = 8;
export const HEAD_DIM = 64;
export const HIDDEN = 1024;
export const EOS = 2;
/** read_split.py MAX_NEW. */
export const MAX_NEW = 4000;
export const GRAPHS = ['vision_encoder', 'embed_tokens', 'decoder_model_merged'] as const;
export type Graph = (typeof GRAPHS)[number];

/** What is added to argmax. */
export interface Rule {
	repetitionPenalty: number;
	/** No n-gram of this size twice; 0 switches it off. */
	noRepeatNgram: number;
	/** The last token allowed by the limit is `</s>`, as `generate` forces it. */
	forcedEos: boolean;
}
export const PLAIN: Rule = { repetitionPenalty: 1.0, noRepeatNgram: 0, forcedEos: false };
/** The rule of the published scores (read_split.py, hf_norepeat10); at most MAX_NEW new tokens there. */
export const PUBLISHED: Rule = { repetitionPenalty: 1.1, noRepeatNgram: 10, forcedEos: true };

const PRESENT: string[] = [];
const PAST: string[] = [];
for (let index = 0; index < LAYERS; index++) {
	for (const kind of ['key', 'value']) {
		PRESENT.push(`present.${index}.${kind}`);
		PAST.push(`past_key_values.${index}.${kind}`);
	}
}

/**
 * The outputs of the decoder that stay in GPU buffers on WebGPU: the KV cache. Only the logits come back to
 * JavaScript at each step.
 */
export function decoderOutputLocations(): Record<string, 'cpu' | 'gpu-buffer'> {
	const locations: Record<string, 'cpu' | 'gpu-buffer'> = { logits: 'cpu' };
	for (const name of PRESENT) locations[name] = 'gpu-buffer';
	return locations;
}

/**
 * run_onnx.apply_rule on the logits, in place: Transformers' RepetitionPenaltyLogitsProcessor, then
 * NoRepeatNGramLogitsProcessor, over prompt + generated. `seen` holds the ids so far.
 */
export function applyRule(
	logits: Float32Array,
	ids: readonly number[],
	seen: ReadonlySet<number>,
	followers: ReadonlyMap<string, Set<number>>,
	rule: Rule,
): Float32Array {
	if (rule.repetitionPenalty !== 1.0) {
		const penalty = Math.fround(rule.repetitionPenalty); // float32 arithmetic, as numpy and torch do it
		for (const id of seen) {
			const value = logits[id]!;
			logits[id] = value < 0 ? value * penalty : value / penalty;
		}
	}
	const size = rule.noRepeatNgram;
	if (size && ids.length + 1 >= size) {
		const banned = followers.get(ids.slice(ids.length + 1 - size).join(','));
		if (banned) for (const id of banned) logits[id] = -Infinity;
	}
	return logits;
}

/** run_onnx.remember: record the n-gram that the last id completed. */
function remember(ids: readonly number[], followers: Map<string, Set<number>>, size: number): void {
	if (!size || ids.length < size) return;
	const key = ids.slice(ids.length - size, ids.length - 1).join(',');
	let set = followers.get(key);
	if (!set) {
		set = new Set();
		followers.set(key, set);
	}
	set.add(ids[ids.length - 1]!);
}

/** numpy argmax: the first index of the largest value. */
export function argmax(values: Float32Array): number {
	let best = 0;
	let bestValue = values[0]!;
	for (let i = 1; i < values.length; i++) {
		if (values[i]! > bestValue) {
			bestValue = values[i]!;
			best = i;
		}
	}
	return best;
}

function dispose(tensors: readonly (OrtTensor | undefined)[]): void {
	for (const tensor of tensors) {
		try {
			tensor?.dispose();
		} catch {
			// already released
		}
	}
}

export interface Sessions {
	vision: InferenceSession;
	embed: InferenceSession;
	decoder: InferenceSession;
}

export interface GreedyOptions {
	maxNewTokens?: number;
	rule?: Rule;
	/** Called after each new token with all ids so far (prompt + generated); awaited. */
	onToken?: (token: number, ids: readonly number[], step: number) => void | Promise<void>;
	/** Checked after each token: true stops the loop. */
	cancelled?: () => boolean;
}

export interface Decoded {
	/** Prompt + generated, like `model.generate`. */
	ids: number[];
	promptLength: number;
	/** The first decoder call: the whole prefix (page + prompt) at once. */
	firstStepSeconds: number;
	decodeSeconds: number;
	/** Steps after the first: seconds inside `session.run` (decoder and token table), summed. */
	runSeconds: number;
	stopped: boolean;
}

/** read_split.py's row for one page, in short. */
export interface Read {
	ids: number[];
	newIds: number[];
	raw: string;
	blocks: Block[];
	tokens: number;
	finish: 'stop' | 'length' | 'stopped';
	ended: boolean;
	prefixLength: number;
	visionSeconds: number;
	firstStepSeconds: number;
	decodeSeconds: number;
	/** Steps after the first: seconds inside `session.run`, summed (the rest is JavaScript and messages). */
	runSeconds: number;
}

export class Runner {
	readonly #Tensor: TensorConstructor;
	readonly #sessions: Sessions;
	readonly #tokenizer: Tokenizer;
	readonly #runOptions: InferenceSession.RunOptions;
	#ones = new BigInt64Array(0);

	/** `Tensor` is the runtime's tensor class (`ort.Tensor`); `runOptions` go to every `session.run`. */
	constructor(
		Tensor: TensorConstructor,
		sessions: Sessions,
		tokenizer: Tokenizer,
		runOptions: InferenceSession.RunOptions = {},
	) {
		this.#Tensor = Tensor;
		this.#sessions = sessions;
		this.#tokenizer = tokenizer;
		this.#runOptions = runOptions;
	}

	promptIds(prompt: string = PROMPT): number[] {
		return this.#tokenizer.encode(prompt, { add_special_tokens: false }).ids.map(Number);
	}

	/** Token ids -> text, special tokens kept (`batch_decode(skip_special_tokens=False)`). */
	decode(ids: readonly number[]): string {
		return this.#tokenizer.decode([...ids], {
			skip_special_tokens: false,
			clean_up_tokenization_spaces: false,
		});
	}

	/** The answer so far: the text of prompt + generated ids, cut after the prompt and cleaned. */
	answer(ids: readonly number[], prompt: string = PROMPT): string {
		return answerOf(this.decode(ids), prompt);
	}

	/** run_onnx.encode_page: the page's prefix embeddings [1, rows * cols / 4 + 1, 1024], on the CPU. */
	async encodePage(page: Page): Promise<OrtTensor> {
		const Tensor = this.#Tensor;
		const [contentHeight, contentWidth] = page.contentSize;
		if (Math.min(contentHeight, contentWidth) <= PATCH) {
			throw new Error('A page of at most 16 px on a side cannot be read (that branch is not exported).');
		}
		const feeds: Record<string, OrtTensor> = {
			pixel_values: new Tensor('float32', page.pixelValues, [page.rows, page.cols, 768]),
		};
		if (this.#sessions.vision.inputNames.includes('pos_wy')) {
			feeds.pos_wy = new Tensor('float32', positionWeights(page.rows, contentHeight), [
				page.rows,
				SOURCE_GRID,
			]);
			feeds.pos_wx = new Tensor('float32', positionWeights(page.cols, contentWidth), [
				page.cols,
				SOURCE_GRID,
			]);
		} else {
			const sizes = BigInt64Array.from([BigInt(contentHeight), BigInt(contentWidth)]);
			feeds.content_sizes = new Tensor('int64', sizes, [1, 2]);
		}
		try {
			const outputs = await this.#sessions.vision.run(feeds, this.#runOptions);
			return outputs.image_features!;
		} finally {
			dispose(Object.values(feeds));
		}
	}

	async embed(ids: readonly number[]): Promise<OrtTensor> {
		const input = new this.#Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]);
		try {
			const outputs = await this.#sessions.embed.run({ input_ids: input }, this.#runOptions);
			return outputs.inputs_embeds!;
		} finally {
			dispose([input]);
		}
	}

	/** run_onnx.decoder_step: the logits of the last position and the new cache. */
	async step(
		embeds: OrtTensor,
		total: number,
		past: readonly OrtTensor[],
	): Promise<{ logits: Float32Array; present: OrtTensor[] }> {
		if (this.#ones.length < total) this.#ones = new BigInt64Array(total + 4096).fill(1n);
		const mask = new this.#Tensor('int64', this.#ones.subarray(0, total), [1, total]);
		const feeds: Record<string, OrtTensor> = { inputs_embeds: embeds, attention_mask: mask };
		for (let index = 0; index < PAST.length; index++) feeds[PAST[index]!] = past[index]!;
		const outputs = await this.#sessions.decoder.run(feeds, this.#runOptions);
		const logits = outputs.logits!.data as Float32Array;
		return { logits, present: PRESENT.map((name) => outputs[name]!) };
	}

	/** run_onnx.greedy: argmax decoding under `rule`; stops after the end token or at `maxNewTokens`. */
	async greedy(
		features: OrtTensor,
		promptIds: readonly number[],
		{ maxNewTokens = MAX_NEW, rule = PUBLISHED, onToken, cancelled }: GreedyOptions = {},
	): Promise<Decoded> {
		const Tensor = this.#Tensor;
		const started = performance.now();
		const ids: number[] = [];
		const seen = new Set<number>();
		const followers = new Map<string, Set<number>>();
		for (const id of promptIds) {
			ids.push(id);
			seen.add(id);
			remember(ids, followers, rule.noRepeatNgram);
		}
		const promptEmbeds = await this.embed(promptIds);
		const prefix = features.dims[1]!;
		const joined = new Float32Array((prefix + promptIds.length) * HIDDEN);
		joined.set(features.data as Float32Array, 0);
		joined.set(promptEmbeds.data as Float32Array, prefix * HIDDEN);
		dispose([promptEmbeds]);
		let total = prefix + promptIds.length;
		let embeds: OrtTensor = new Tensor('float32', joined, [1, total, HIDDEN]);
		// A tensor with a zero dimension has no data: onnxruntime-web keeps it on the CPU whatever the session.
		let past: OrtTensor[] = PAST.map(
			() => new Tensor('float32', new Float32Array(0), [1, KV_HEADS, 0, HEAD_DIM]),
		);
		let firstStepSeconds = 0;
		let runSeconds = 0;
		let stopped = false;
		try {
			for (let step = 0; step < maxNewTokens; step++) {
				const runStarted = performance.now();
				const { logits, present } = await this.step(embeds, total, past);
				if (step > 0) runSeconds += (performance.now() - runStarted) / 1000;
				dispose(past);
				dispose([embeds]);
				past = present;
				if (step === 0) firstStepSeconds = (performance.now() - started) / 1000;
				const token =
					rule.forcedEos && step === maxNewTokens - 1
						? EOS
						: argmax(applyRule(logits, ids, seen, followers, rule));
				ids.push(token);
				seen.add(token);
				remember(ids, followers, rule.noRepeatNgram);
				if (onToken) await onToken(token, ids, step);
				if (token === EOS) break;
				if (cancelled?.()) {
					stopped = true;
					break;
				}
				const embedStarted = performance.now();
				embeds = await this.embed([token]);
				runSeconds += (performance.now() - embedStarted) / 1000;
				total += 1;
			}
		} finally {
			dispose(past);
		}
		return {
			ids,
			promptLength: promptIds.length,
			firstStepSeconds,
			decodeSeconds: (performance.now() - started) / 1000,
			runSeconds,
			stopped,
		};
	}

	/** One preprocessed page -> token ids, text and blocks. */
	async read(
		page: Page,
		options: GreedyOptions & { prompt?: string; onVisionDone?: (seconds: number) => void } = {},
	): Promise<Read> {
		const prompt = options.prompt ?? PROMPT;
		const maxNewTokens = options.maxNewTokens ?? MAX_NEW;
		const promptIds = this.promptIds(prompt);
		const visionStarted = performance.now();
		const features = await this.encodePage(page);
		const visionSeconds = (performance.now() - visionStarted) / 1000;
		options.onVisionDone?.(visionSeconds);
		const prefixLength = features.dims[1]!;
		let decoded: Decoded;
		try {
			decoded = await this.greedy(features, promptIds, { ...options, maxNewTokens });
		} finally {
			dispose([features]);
		}
		const newIds = decoded.ids.slice(decoded.promptLength);
		const raw = this.answer(decoded.ids, prompt);
		const capped = newIds.length >= maxNewTokens;
		return {
			ids: decoded.ids,
			newIds,
			raw,
			blocks: splitBlocks(raw),
			tokens: newIds.length,
			finish: decoded.stopped ? 'stopped' : capped ? 'length' : 'stop',
			ended: newIds[newIds.length - 1] === EOS && !capped,
			prefixLength,
			visionSeconds,
			firstStepSeconds: decoded.firstStepSeconds,
			decodeSeconds: decoded.decodeSeconds,
			runSeconds: decoded.runSeconds,
		};
	}

	async release(): Promise<void> {
		for (const session of Object.values(this.#sessions)) await (session as InferenceSession).release();
	}
}
