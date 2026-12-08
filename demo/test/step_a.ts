/**
 * The Node check, no browser: the JavaScript preprocessing, text and token ids against Python's.
 *
 *   bun test/step_a.ts --ref DIR [--pack fp32_web] [--tokens 100] [--threads 8] [--no-decode] [--out FILE.json]
 *
 * DIR is what test/reference.py wrote. Three parts:
 *   1. preprocess() and positionWeights() against the Python processor's tensors (largest absolute difference);
 *   2. the tokenizer's decoding and splitBlocks() against the rows of the read files (text and blocks equal);
 *   3. the runner's token ids on onnxruntime-node (CPU) against the Python ONNX runner's, same pack, same rule.
 */
import fs from 'node:fs';
import path from 'node:path';
import { Tokenizer } from '@huggingface/tokenizers';
import { PROMPT, answerOf, splitBlocks } from '../src/lib/reader/answer';
import { positionWeights, preprocess } from '../src/lib/reader/preprocess';
import { PUBLISHED, Runner } from '../src/lib/reader/runner';

const MODEL = process.env.HTR_MODEL ?? '/mnt/scratch/gabriel/htr/hub_stage_1207/from_hub/reader';
const PACKS = process.env.HTR_PACKS ?? '/mnt/scratch/gabriel/htr/onnx_1207';

function option(name: string, fallback?: string): string | undefined {
	const at = process.argv.indexOf(`--${name}`);
	return at < 0 ? fallback : process.argv[at + 1];
}
const ref = option('ref');
if (!ref) throw new Error('--ref DIR (the folder test/reference.py wrote) is required');
const pack = option('pack', 'fp32_web')!;
const tokens = Number(option('tokens', '100'));
const threads = Number(option('threads', '8'));
const decode = !process.argv.includes('--no-decode');
const out = option('out');

interface Case {
	name: string;
	width: number;
	height: number;
	image_size: [number, number];
	content_size: [number, number];
	prompt: string;
	input_ids: number[];
	pack: string;
	new_ids: number[] | null;
}

function floats(file: string): Float32Array {
	const bytes = fs.readFileSync(path.join(ref!, file));
	return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

function maxAbsDifference(a: Float32Array, b: Float32Array): number {
	if (a.length !== b.length) return Infinity;
	let worst = 0;
	for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i]! - b[i]!));
	return worst;
}

function firstDifference(a: readonly number[], b: readonly number[]): number | null {
	const shared = Math.min(a.length, b.length);
	for (let i = 0; i < shared; i++) if (a[i] !== b[i]) return i;
	return a.length === b.length ? null : shared;
}

const report: Record<string, unknown> = { pack, tokens, threads };
const cases = JSON.parse(fs.readFileSync(path.join(ref, 'cases.json'), 'utf-8')) as Case[];
const tokenizer = new Tokenizer(
	JSON.parse(fs.readFileSync(path.join(MODEL, 'tokenizer.json'), 'utf-8')),
	JSON.parse(fs.readFileSync(path.join(MODEL, 'tokenizer_config.json'), 'utf-8')),
);

// 1. Preprocessing.
const pages = new Map<string, ReturnType<typeof preprocess>>();
const preprocessing = [];
for (const item of cases) {
	const rgb = new Uint8Array(fs.readFileSync(path.join(ref, `${item.name}.rgb`)));
	const page = preprocess(rgb, item.width, item.height, 3);
	pages.set(item.name, page);
	const row = {
		name: item.name,
		image: `${item.width}x${item.height}`,
		sizes_equal:
			page.imageSize.join() === item.image_size.join() &&
			page.contentSize.join() === item.content_size.join(),
		pixel_values_max_abs_diff: maxAbsDifference(page.pixelValues, floats(`${item.name}.pixel_values.f32`)),
		pos_wy_max_abs_diff: maxAbsDifference(
			positionWeights(page.rows, page.contentSize[0]),
			floats(`${item.name}.pos_wy.f32`),
		),
		pos_wx_max_abs_diff: maxAbsDifference(
			positionWeights(page.cols, page.contentSize[1]),
			floats(`${item.name}.pos_wx.f32`),
		),
	};
	preprocessing.push(row);
	console.log('preprocess', JSON.stringify(row));
}
report.preprocessing = preprocessing;

// 2. Text and blocks.
interface Answer {
	file: string;
	id: string;
	new_ids: number[] | null;
	raw: string;
	blocks: { cls: string; box: number[]; text: string }[];
}
const answers = JSON.parse(fs.readFileSync(path.join(ref, 'answers.json'), 'utf-8')) as Answer[];
const promptIds = tokenizer.encode(PROMPT, { add_special_tokens: false }).ids.map(Number);
const text = {
	rows: 0,
	with_ids: 0,
	text_equal: 0,
	blocks_equal: 0,
	blocks: 0,
	first_text_mismatch: null as unknown,
};
for (const row of answers) {
	text.rows += 1;
	if (row.new_ids) {
		text.with_ids += 1;
		const decoded = tokenizer.decode([...promptIds, ...row.new_ids], {
			skip_special_tokens: false,
			clean_up_tokenization_spaces: false,
		});
		if (answerOf(decoded) === row.raw) text.text_equal += 1;
		else text.first_text_mismatch ??= { file: row.file, id: row.id };
	}
	const blocks = splitBlocks(row.raw).map(({ cls, box, text: body }) => ({ cls, box, text: body }));
	text.blocks += blocks.length;
	if (JSON.stringify(blocks) === JSON.stringify(row.blocks)) text.blocks_equal += 1;
}
report.prompt_ids_equal = cases.every((item) => item.input_ids.join() === promptIds.join());
report.text = text;
console.log('prompt ids equal', report.prompt_ids_equal, JSON.stringify(promptIds));
console.log('text', JSON.stringify(text));

// 3. Token ids on onnxruntime-node.
const decoding = [];
if (decode && cases.some((item) => item.new_ids)) {
	const ort = await import('onnxruntime-node');
	const options = {
		executionProviders: ['cpu'],
		intraOpNumThreads: threads,
		graphOptimizationLevel: 'all' as const,
	};
	const load = (graph: string) =>
		ort.InferenceSession.create(path.join(PACKS, pack, `${graph}.onnx`), options);
	const started = performance.now();
	const sessions = {
		vision: await load('vision_encoder'),
		embed: await load('embed_tokens'),
		decoder: await load('decoder_model_merged'),
	};
	console.log(`sessions ${pack} loaded in ${((performance.now() - started) / 1000).toFixed(1)} s`);
	const runner = new Runner(ort.Tensor, sessions, tokenizer);
	for (const item of cases) {
		if (!item.new_ids) continue;
		// One more than compared: the last token of the limit is the forced </s>, not the model's choice.
		const read = await runner.read(pages.get(item.name)!, {
			prompt: item.prompt,
			maxNewTokens: tokens + 1,
			rule: PUBLISHED,
		});
		const mine = read.newIds.length > tokens ? read.newIds.slice(0, tokens) : read.newIds;
		const row = {
			name: item.name,
			python_pack: item.pack,
			compared: Math.min(mine.length, item.new_ids.length),
			identical: firstDifference(mine, item.new_ids) === null,
			first_difference: firstDifference(mine, item.new_ids),
			vision_seconds: Number(read.visionSeconds.toFixed(1)),
			decode_seconds: Number(read.decodeSeconds.toFixed(1)),
			text_start: runner.answer([...promptIds, ...mine]).slice(0, 80),
		};
		decoding.push(row);
		console.log('decode', JSON.stringify(row));
	}
	await runner.release();
}
report.decoding = decoding;
if (out) fs.writeFileSync(out, JSON.stringify(report, null, 1) + '\n');
