<script lang="ts">
	/**
	 * The handwriting reader: the model loads as the page opens; a page dropped, chosen or picked from the examples is
	 * read at once (after the load, if that is still going), its text streamed beside it and its blocks drawn on it.
	 * Everything technical is in Details.
	 */
	import { onMount } from 'svelte';
	import { splitBlocks, boxToPixels, type Block } from '#lib/reader/answer.ts';
	import { STORE_DIR } from '#lib/reader/download.ts';
	import { ReaderClient } from '#lib/reader/reader.svelte.ts';
	import { MAX_NEW, type Graph } from '#lib/reader/runner.ts';
	import {
		PAGE_TOO_LARGE,
		type BackendChoice,
		type PackName,
		type PageReport,
		type ReadResult,
		type TokensReport,
	} from '#lib/reader/types.ts';
	import DetailsDrawer from '#lib/ui/DetailsDrawer.svelte';
	import Dropzone from '#lib/ui/Dropzone.svelte';
	import Examples, { type Example } from '#lib/ui/Examples.svelte';
	import Icon from '#lib/ui/Icon.svelte';
	import LoadToast from '#lib/ui/LoadToast.svelte';
	import PageView from '#lib/ui/PageView.svelte';
	import Transcript from '#lib/ui/Transcript.svelte';

	const params = new URLSearchParams(location.search);
	const env = import.meta.env as Record<string, string | undefined>;
	const absolute = (base: string) => new URL(base.endsWith('/') ? base : `${base}/`, location.href).href;

	const client = new ReaderClient();

	// Settings; each can be given in the address (?pack=q4&backend=wasm&max=200&side=1280 ...).
	let pack = $state<PackName>((params.get('pack') as PackName | null) ?? 'fp16');
	const packChosen = params.has('pack');
	let backend = $state<BackendChoice>((params.get('backend') as BackendChoice | null) ?? 'auto');
	let maxNewTokens = $state(Number(params.get('max') ?? MAX_NEW));
	const rule: 'published' | 'plain' = params.get('rule') === 'plain' ? 'plain' : 'published';
	const modelBase = params.get('modelBase') ?? env.VITE_MODEL_BASE ?? '/packs/';
	const tokenizerBase = params.get('tokenizerBase') ?? env.VITE_TOKENIZER_BASE ?? '/model/';
	let cache = $state(params.get('cache') !== '0');
	const cpuParam = (params.get('cpu') ?? '').split(',');
	let visionOnCpu = $state(cpuParam.includes('vision'));
	let embedOnCpu = $state(cpuParam.includes('embed'));
	let decoderOnCpu = $state(cpuParam.includes('decoder'));
	let maxSide = $state(Number(params.get('side') ?? 0));
	const verbose = params.get('verbose') === '1';

	let probe = $state<
		| {
				name: string;
				fallback: boolean;
				shaderF16: boolean;
				maxBufferSize: number;
				maxStorageBufferBindingSize: number;
		  }
		| { name: null; reason: string }
		| undefined
	>();

	let file = $state<File>();
	let imageUrl = $state<string>();
	let naturalWidth = $state(0);
	let naturalHeight = $state(0);
	let pageReport = $state<PageReport>();
	let tokens = $state<TokensReport>();
	let result = $state<ReadResult>();
	let failure = $state('');
	let loadFailure = $state('');
	let fitSide = $state<number>();
	let reading = $state(false);
	let readStarted = $state(0);
	let hovered = $state<number>();
	let detailsOpen = $state(false);
	let bannerClosed = $state(false);
	let examples = $state<Example[]>([]);
	let now = $state(Date.now());
	let lastActivity = $state(Date.now());
	let copiedText = $state(false);
	let abort: AbortController | undefined;
	let loading: Promise<void> | undefined;
	let appliedBackend = $state<BackendChoice>();

	const loaded = $derived(client.loaded);
	const loadBusy = $derived(client.state.phase === 'loading');
	const busy = $derived(loadBusy || reading);
	const raw = $derived(result?.raw ?? tokens?.raw ?? '');
	const blocks = $derived<Block[]>(result ? result.blocks : splitBlocks(raw, { open: true }));
	const classes = $derived([...new Set(blocks.map((b) => b.cls).filter((c) => c !== null))]);
	const words = $derived(blocks.reduce((n, b) => n + (b.text.match(/\S+/g)?.length ?? 0), 0));
	const size = $derived(
		pageReport
			? { width: pageReport.width, height: pageReport.height }
			: naturalWidth && naturalHeight
				? { width: naturalWidth, height: naturalHeight }
				: undefined,
	);
	const wide = $derived(naturalWidth && naturalHeight ? naturalWidth / naturalHeight > 1.2 : false);
	const step = $derived(client.state.phase === 'reading' ? client.state.step : undefined);
	const scanning = $derived(
		reading && (!tokens || step === 'vision' || step === 'prefill' || step === 'prepare'),
	);
	const newest = $derived.by(() => {
		if (!reading) return undefined;
		for (let i = blocks.length - 1; i >= 0; i--) if (blocks[i]!.box) return i;
		return undefined;
	});
	const onCpu = $derived(
		loaded !== undefined && (loaded.backend === 'wasm' || loaded.sessions.some((s) => s.backend === 'wasm')),
	);
	const software = $derived(loaded?.adapter?.fallback ?? false);
	const visionKey = $derived(`htr-vision:${loaded?.pack}:${loaded?.sessions[0]?.backend}`);
	const visionEstimate = $derived.by(() => {
		if (!pageReport || !loaded) return undefined;
		const perPatch = Number(localStorage.getItem(visionKey) ?? 0);
		return perPatch > 0 ? perPatch * pageReport.rows * pageReport.cols : undefined;
	});
	const stalled = $derived(busy && now - lastActivity > 30000 ? Math.round((now - lastActivity) / 1000) : 0);
	const since = (t: number | undefined) => (t ? Math.max(0, Math.round((now - t) / 1000)) : 0);
	/** The phase in words, for the line under the header. */
	const phase = $derived.by(() => {
		if (!reading) return '';
		if (loadBusy || !loaded) return 'Waiting for the model to finish loading…';
		if (!step || step === 'prepare') return 'Preparing the page…';
		if (step === 'vision' || step === 'prefill') {
			// One long call with no inner progress: a clock, never a percentage.
			const t = since(client.state.since);
			return `Looking at the page… ${t} s${visionEstimate && step === 'vision' ? ` · usually about ${Math.round(visionEstimate)} s here` : ''}`;
		}
		return `Reading… ${words.toLocaleString('en')} ${words === 1 ? 'word' : 'words'}`;
	});
	const colour = (cls: string | null) => `var(--cls-${cls === null ? 0 : classes.indexOf(cls) % 6})`;
	const mb = (bytes: number) => `${Math.round(bytes / 1e6)} MB`;
	const mib = (bytes: number) => `${Math.round(bytes / 2 ** 20)} MiB`;
	const secs = (s: number) => (s < 10 ? `${s.toFixed(2)} s` : `${s.toFixed(1)} s`);

	/** Everything about speed, as text to copy and send. */
	const timings = $derived.by(() => {
		if (!loaded) return '';
		const a = loaded.adapter;
		const lines = [
			`runtime: ${loaded.runtime}, pack ${loaded.pack}, backend ${loaded.backend}, ${navigator.userAgent}`,
			a
				? `adapter: ${[a.vendor, a.architecture, a.device, a.description].filter(Boolean).join(' / ')}; fallback ${a.fallback}; shader-f16 ${a.shaderF16}; maxStorageBufferBindingSize ${mib(a.maxStorageBufferBindingSize)}; maxBufferSize ${mib(a.maxBufferSize)}`
				: 'adapter: none (WASM)',
			`decoder cache on the GPU: ${loaded.kvOnGpu}; WASM threads ${loaded.wasmThreads}; load ${secs(loaded.loadSeconds)}${loaded.warmupSeconds != null ? ` (warm-up ${secs(loaded.warmupSeconds)})` : ''}`,
			...loaded.sessions.map(
				(x) =>
					`${x.graph}: ${x.backend}${x.fallbackReason ? ` (fell back: ${x.fallbackReason.slice(0, 120)})` : ''}; ${mb(x.bytes)}${x.fromCache ? ' from this browser' : ''}${x.keepError ? ` (not kept: ${x.keepError.slice(0, 100)})` : ''}; download ${secs(x.downloadSeconds)}; session ${secs(x.createSeconds)}${
						x.placement
							? `; nodes ${Object.entries(x.placement.nodes)
									.map(([k, v]) => `${k.replace('ExecutionProvider', '')} ${v}`)
									.join(', ')}`
							: ''
					}`,
			),
		];
		if (result) {
			const steps = Math.max(1, result.tokens - 1);
			const later = result.decodeSeconds - result.firstStepSeconds;
			lines.push(
				`page: ${result.page.readWidth} x ${result.page.readHeight} px read, ${result.page.rows} x ${result.page.cols} patches, ${result.prefixLength} positions`,
				`preprocess ${secs(result.preprocessSeconds)}; vision ${secs(result.visionSeconds)}; first token ${secs(result.firstStepSeconds)}; ${result.tokens} tokens in ${secs(result.decodeSeconds)}; ${result.tokensPerSecond.toFixed(2)} tokens/s after the first`,
				`per step after the first: ${((1000 * result.runSeconds) / steps).toFixed(1)} ms in session.run, ${((1000 * Math.max(0, later - result.runSeconds)) / steps).toFixed(1)} ms else`,
			);
		}
		return lines.join('\n');
	});

	onMount(() => {
		const ticker = setInterval(() => (now = Date.now()), 500);
		void fetch('/examples/examples.json')
			.then((r) => (r.ok ? r.json() : []))
			.then((list: Example[]) => (examples = list))
			.catch(() => undefined);
		void (async () => {
			const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
			if (!gpu) probe = { name: null, reason: 'this browser has no WebGPU' };
			else {
				const adapter =
					(await gpu.requestAdapter({ powerPreference: 'high-performance' })) ?? (await gpu.requestAdapter());
				probe = adapter
					? {
							name: [adapter.info.vendor, adapter.info.architecture, adapter.info.description]
								.filter(Boolean)
								.join(' · '),
							fallback: adapter.info.isFallbackAdapter,
							shaderF16: adapter.features.has('shader-f16'),
							maxBufferSize: adapter.limits.maxBufferSize,
							maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
						}
					: { name: null, reason: 'the browser gave no WebGPU adapter' };
			}
			// Without shader-f16 the vision encoder that fits in float32 is the 8-bit one.
			if (!packChosen && probe.name !== null && !probe.shaderF16 && !probe.fallback) pack = 'q8v';
			// The model loads while the visitor chooses a page.
			if (params.get('autoload') !== '0') void load();
		})();
		return () => {
			clearInterval(ticker);
			client.destroy();
		};
	});

	// Any news from the worker counts as progress, for the watchdog.
	$effect(() => {
		void client.state.label;
		void client.state.bytes?.done;
		void tokens?.tokens;
		lastActivity = Date.now();
	});
	// The vision time per patch, for the next page's estimate.
	$effect(() => {
		if (result && result.page.rows * result.page.cols > 0)
			localStorage.setItem(visionKey, String(result.visionSeconds / (result.page.rows * result.page.cols)));
	});
	// For the browser checks in e2e/: the page's state, readable from outside.
	$effect(() => {
		(globalThis as Record<string, unknown>).__htr = {
			state: $state.snapshot(client.state),
			loaded: $state.snapshot(client.loaded),
			log: $state.snapshot(client.log),
			probe: $state.snapshot(probe),
			page: $state.snapshot(pageReport),
			tokens: tokens?.tokens ?? 0,
			result: $state.snapshot(result),
			failure: failure || loadFailure,
			reading,
		};
	});

	function load(): Promise<void> {
		loadFailure = '';
		appliedBackend = backend;
		loading = client
			.initialize({
				modelBase: absolute(modelBase),
				tokenizerBase: absolute(tokenizerBase),
				ortBase: absolute('/ort/'),
				pack,
				backend,
				cpuGraphs: [
					...(visionOnCpu ? (['vision_encoder'] as Graph[]) : []),
					...(embedOnCpu ? (['embed_tokens'] as Graph[]) : []),
					...(decoderOnCpu ? (['decoder_model_merged'] as Graph[]) : []),
				],
				cache,
				verbose,
				bufferLimit: Number(params.get('bufferLimit') ?? 0),
			})
			.then(() => undefined)
			.catch((e: Error) => {
				if (e.name !== 'AbortError') loadFailure = e.message;
			});
		return loading;
	}

	function choose(next: File) {
		if (imageUrl) URL.revokeObjectURL(imageUrl);
		file = next;
		imageUrl = URL.createObjectURL(next);
		naturalWidth = naturalHeight = 0;
		const img = new Image();
		img.onload = () => {
			naturalWidth = img.naturalWidth;
			naturalHeight = img.naturalHeight;
		};
		img.src = imageUrl;
		pageReport = undefined;
		tokens = undefined;
		result = undefined;
		failure = '';
		fitSide = undefined;
		hovered = undefined;
	}

	async function read() {
		if (!file || reading) return;
		failure = '';
		fitSide = undefined;
		tokens = undefined;
		result = undefined;
		reading = true;
		readStarted = Date.now();
		abort = new AbortController();
		try {
			if (!loading || (!client.loaded && !loadBusy)) await load();
			else await loading;
			if (!client.loaded) {
				failure = loadFailure || 'The model did not load.';
				return;
			}
			result = await client.read(
				file,
				{ maxNewTokens, rule, maxSide },
				{ onPage: (p) => (pageReport = p), onTokens: (t) => (tokens = t) },
				abort.signal,
			);
		} catch (e) {
			const error = e as Error & { fitSide?: number };
			if (error.name !== 'AbortError') failure = error.message;
			if (error.name === PAGE_TOO_LARGE) fitSide = error.fitSide;
		} finally {
			reading = false;
		}
	}

	function start(next: File) {
		if (reading) abort?.abort();
		choose(next);
		void read();
	}

	async function pickExample(example: Example) {
		const res = await fetch(`/examples/${example.file}`);
		const blob = await res.blob();
		start(new File([blob], example.file, { type: blob.type || 'image/jpeg' }));
	}

	/** The left or the right half of a two-page opening, read as a page of its own. */
	async function readHalf(side: 'left' | 'right') {
		if (!file) return;
		const bitmap = await createImageBitmap(file);
		const half = Math.floor(bitmap.width / 2);
		const canvas = new OffscreenCanvas(side === 'left' ? half : bitmap.width - half, bitmap.height);
		canvas.getContext('2d')!.drawImage(bitmap, side === 'left' ? 0 : -half, 0);
		bitmap.close();
		const blob = await canvas.convertToBlob({ type: 'image/png' });
		start(new File([blob], `${file.name.replace(/\.[^.]+$/, '')}_${side}.png`, { type: 'image/png' }));
	}

	function readScaled() {
		if (!fitSide) return;
		maxSide = fitSide;
		void read();
	}

	function reset() {
		if (reading) abort?.abort();
		if (imageUrl) URL.revokeObjectURL(imageUrl);
		file = undefined;
		imageUrl = undefined;
		pageReport = tokens = result = undefined;
		failure = '';
	}

	function select(i: number, where: 'text' | 'box') {
		hovered = i;
		document
			.querySelector(where === 'text' ? `[data-block="${i}"]` : `[data-box="${i}"]`)
			?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
	}

	const plainText = () => blocks.map((b) => b.text.trim()).join('\n\n');

	async function copyText() {
		await navigator.clipboard.writeText(plainText()).catch(() => undefined);
		copiedText = true;
		setTimeout(() => (copiedText = false), 1500);
	}

	function save(kind: 'txt' | 'json') {
		const base = file?.name.replace(/\.[^.]+$/, '') ?? 'page';
		const body =
			kind === 'txt'
				? plainText()
				: JSON.stringify(
						{
							image: file?.name,
							width: size?.width,
							height: size?.height,
							model: loaded?.pack,
							blocks: blocks.map((b) => ({
								class: b.cls,
								bbox: b.box,
								bbox_pixels: b.box && size ? boxToPixels(b.box, size.width, size.height) : null,
								text: b.text,
							})),
							raw,
						},
						null,
						1,
					);
		const url = URL.createObjectURL(
			new Blob([body], { type: kind === 'txt' ? 'text/plain' : 'application/json' }),
		);
		const a = document.createElement('a');
		a.href = url;
		a.download = `${base}.${kind}`;
		a.click();
		setTimeout(() => URL.revokeObjectURL(url), 1000);
	}

	async function clearCache(): Promise<string> {
		await caches.delete('htr-reader-packs-v1').catch(() => false);
		const root = await navigator.storage.getDirectory().catch(() => undefined);
		const gone = await root
			?.removeEntry(STORE_DIR, { recursive: true })
			.then(() => true)
			.catch(() => false);
		const left = await navigator.storage.estimate().catch(() => undefined);
		return `${gone ? 'Removed.' : 'Nothing was kept.'}${left?.usage != null ? ` This site now keeps ${mb(left.usage)}.` : ''}`;
	}
</script>

<svelte:window
	ondragover={(e) => e.preventDefault()}
	ondrop={(e) => {
		e.preventDefault();
		const dropped = e.dataTransfer?.files[0];
		if (dropped?.type.startsWith('image/')) start(dropped);
	}}
/>

<div class="app">
	<header>
		<div>
			<h1>Handwriting reader</h1>
			<p>Reads a handwritten page in your browser, on your GPU. Nothing is uploaded.</p>
		</div>
		<button class="btn quiet" onclick={() => (detailsOpen = true)} data-testid="details-button">
			<Icon name="settings" /> Details
		</button>
	</header>

	<div class="progress" class:active={reading} data-testid="state">
		<div class="line" aria-hidden="true"><i></i></div>
		<div class="phase">
			{#if reading}
				<span>{phase}</span>
				{#if stalled}<span class="quiet" data-testid="stalled"
						>· no news for {stalled} s{step === 'vision' || step === 'prefill'
							? ' (this step reports nothing until it ends)'
							: ''}</span
					>{/if}
				<button class="btn small" onclick={() => abort?.abort()} data-testid="stop">
					<Icon name="stop" size={12} /> Stop
				</button>
			{:else if result}
				<span class="done"
					><Icon name="check" size={16} /> Done in {Math.round((result.preprocessSeconds + result.visionSeconds + result.decodeSeconds) * 10) / 10} s{result.finish === 'length'
						? ' (stopped at the length limit)'
						: result.finish === 'stopped'
							? ' (stopped)'
							: ''}</span
				>
			{/if}
		</div>
	</div>

	{#if (onCpu || software) && !bannerClosed}
		<div class="banner" data-testid="slow">
			<Icon name="alert" />
			<span
				>{software
					? 'Only a software GPU is available in this browser'
					: 'No GPU acceleration available in this browser'} — reading will take minutes.</span
			>
			<button class="link" onclick={() => (detailsOpen = true)}>Why?</button>
			<button class="btn quiet small" aria-label="Dismiss" onclick={() => (bannerClosed = true)}
				><Icon name="x" size={14} /></button
			>
		</div>
	{/if}

	{#if loadFailure && !reading}
		<div class="card error" data-testid="failure">
			<strong>The model could not be loaded.</strong>
			<pre>{loadFailure}</pre>
			<div class="actions">
				<button class="btn primary" onclick={load}><Icon name="refresh" size={16} /> Retry</button>
				<button class="btn" onclick={() => (detailsOpen = true)}>Details</button>
			</div>
		</div>
	{/if}

	<main style="--ar: {imageUrl && size ? size.width / size.height : 0.75}">
		<section class="left">
			{#if !imageUrl}
				<Dropzone onfile={start} />
				<Examples {examples} onpick={pickExample} />
			{:else if size}
				<PageView
					src={imageUrl}
					width={size.width}
					height={size.height}
					{blocks}
					{scanning}
					{newest}
					bind:hovered
					{colour}
					onselect={(i) => select(i, 'text')}
				/>
			{/if}
			{#if imageUrl && classes.length}
				<p class="caption">
					The model marks one rectangle per block (its two corners and a class), not lines:
					{#each classes as cls (cls)}<span class="chip" style="--c: {colour(cls)}">{cls}</span>{/each}
				</p>
			{/if}
		</section>
		<section class="right">
			{#if wide && !reading}
				<div class="card note">
					This image is wider than tall; the model was trained on single pages.
					<div class="actions">
						<button class="btn" onclick={() => readHalf('left')}>Read the left half</button>
						<button class="btn" onclick={() => readHalf('right')}>Read the right half</button>
					</div>
				</div>
			{/if}
			{#if failure}
				<div class="card error" data-testid="failure">
					<strong>{fitSide ? 'This page is too large for this GPU.' : 'Reading failed.'}</strong>
					<pre>{failure}</pre>
					<div class="actions">
						{#if fitSide}
							<button class="btn primary" onclick={readScaled} data-testid="read-scaled"
								>Read it at {fitSide} px</button
							>
						{:else}
							<button class="btn primary" onclick={read} data-testid="retry"
								><Icon name="refresh" size={16} /> Retry</button
							>
						{/if}
						<button class="btn" onclick={reset}>Choose another page</button>
					</div>
				</div>
			{/if}
			<Transcript
				placeholder={!imageUrl}
				{blocks}
				waiting={reading && !tokens}
				streaming={reading && !!tokens}
				bind:hovered
				{colour}
				onselect={(i) => select(i, 'box')}
			/>
			{#if result && !reading}
				<div class="actions finished">
					<button class="btn" onclick={copyText} data-testid="copy-text"
						><Icon name={copiedText ? 'check' : 'copy'} size={16} />
						{copiedText ? 'Copied' : 'Copy text'}</button
					>
					<button class="btn" onclick={() => save('txt')}><Icon name="download" size={16} /> .txt</button>
					<button class="btn" onclick={() => save('json')}
						><Icon name="download" size={16} /> JSON with boxes</button
					>
					<button class="btn primary" onclick={reset} data-testid="another"
						><Icon name="image" size={16} /> Read another page</button
					>
				</div>
			{/if}
		</section>
	</main>
</div>

<LoadToast state={client.state} {now} />

<DetailsDrawer
	bind:open={detailsOpen}
	bind:pack
	bind:backend
	bind:maxSide
	bind:cache
	bind:maxNewTokens
	bind:visionOnCpu
	bind:embedOnCpu
	bind:decoderOnCpu
	{busy}
	{appliedBackend}
	{probe}
	{loaded}
	{timings}
	log={client.log}
	onapply={load}
	onclearcache={clearCache}
/>

<style>
	.app {
		display: flex;
		flex-direction: column;
		height: 100vh;
		max-width: 1600px;
		margin: 0 auto;
		padding: var(--s4) var(--s5) var(--s5);
		gap: var(--s3);
	}
	header {
		display: flex;
		justify-content: space-between;
		align-items: flex-start;
		gap: var(--s4);
	}
	h1 {
		margin: 0;
		font-size: 22px;
		font-weight: 650;
		letter-spacing: -0.01em;
	}
	header p {
		margin: 2px 0 0;
		color: var(--muted);
	}
	.progress {
		display: flex;
		flex-direction: column;
		gap: var(--s2);
		min-height: 34px;
	}
	.progress .line {
		position: relative;
		height: 2px;
		border-radius: 1px;
		background: rgb(255 255 255 / 0.06);
		overflow: hidden;
	}
	.progress.active .line i {
		position: absolute;
		inset: 0 auto 0 0;
		width: 30%;
		background: linear-gradient(90deg, transparent, var(--accent), transparent);
		animation: slide 1.8s ease-in-out infinite;
	}
	.phase {
		display: flex;
		align-items: center;
		gap: var(--s3);
		font-size: 14px;
		color: var(--muted);
	}
	.phase .btn {
		font: 13px/1.2 var(--font);
	}
	.phase .quiet {
		color: var(--faint);
	}
	.done {
		display: inline-flex;
		align-items: center;
		gap: var(--s2);
		color: var(--ok);
	}
	.btn.small {
		padding: 4px 10px;
		font-size: 13px;
	}
	.banner {
		display: flex;
		align-items: center;
		gap: var(--s3);
		padding: var(--s2) var(--s3) var(--s2) var(--s4);
		border: 1px solid var(--line);
		border-radius: var(--radius-sm);
		background: var(--panel);
		color: var(--muted);
		font-size: 14px;
	}
	.banner span {
		flex: 1;
	}
	.link {
		padding: 0;
		border: 0;
		background: none;
		color: var(--accent);
		text-decoration: underline;
	}
	main {
		flex: 1;
		min-height: 0;
		display: grid;
		/* The page as wide as its height allows (at most 60 %), the paper beside it. */
		grid-template-columns: minmax(0, min(60%, max(46%, calc((100vh - 190px) * var(--ar))))) minmax(0, 1fr);
		gap: var(--s5);
	}
	.caption {
		margin: 0;
		font-size: 13px;
		color: var(--faint);
		text-align: center;
	}
	.chip {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		margin-left: var(--s2);
		color: var(--muted);
	}
	.chip::before {
		content: '';
		width: 10px;
		height: 10px;
		border: 1.5px solid var(--c);
	}
	.left,
	.right {
		min-height: 0;
		display: flex;
		flex-direction: column;
		gap: var(--s3);
	}
	.card {
		display: flex;
		flex-direction: column;
		gap: var(--s2);
		padding: var(--s4);
		border: 1px solid var(--line);
		border-radius: var(--radius);
		background: var(--panel);
	}
	.card.error {
		border-color: color-mix(in srgb, var(--danger) 60%, var(--line));
	}
	.card.error strong {
		color: var(--danger);
	}
	.card pre {
		margin: 0;
		max-height: 140px;
		overflow: auto;
		font: 12px/1.5 var(--mono);
		white-space: pre-wrap;
		color: var(--muted);
	}
	.card.note {
		color: var(--muted);
	}
	.actions {
		display: flex;
		flex-wrap: wrap;
		gap: var(--s2);
	}
	.finished {
		flex: none;
	}
	@keyframes slide {
		from {
			transform: translateX(-100%);
		}
		to {
			transform: translateX(260%);
		}
	}
	@media (max-width: 900px) {
		.app {
			height: auto;
			min-height: 100vh;
		}
		main {
			grid-template-columns: minmax(0, 1fr);
		}
		.left {
			height: 70vh;
		}
	}
</style>
