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
	import ExportMenu from '#lib/ui/ExportMenu.svelte';
	import Dropzone from '#lib/ui/Dropzone.svelte';
	import Examples, { type Example } from '#lib/ui/Examples.svelte';
	import type { ExportKind } from '#lib/ui/ExportMenu.svelte';
	import Icon from '#lib/ui/Icon.svelte';
	import LoadToast from '#lib/ui/LoadToast.svelte';
	import PageView from '#lib/ui/PageView.svelte';
	import Transcript from '#lib/ui/Transcript.svelte';
	import RiksarkivetImport from '#lib/ui/RiksarkivetImport.svelte';
	import { toAlto, toPageXml } from '#lib/export.ts';
	import { locale, num, setLocale, t } from '#lib/i18n.svelte.ts';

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
	let storage = $state<{ used: number; quota: number; persisted: boolean }>();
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
	/** The worker is running the model on this page right now (not loading it, not waiting for it). */
	const inferring = $derived(reading && client.state.phase === 'reading');
	/** Motion follows the worker's real step: the sweep only while the vision encoder runs. */
	const scanning = $derived(inferring && (step === 'vision' || step === 'prefill'));
	/** A page is chosen but the model is still on its way: the page lies still and dimmed. */
	const waitingForModel = $derived(reading && !inferring);
	/** The loupe rests where the open block is being written, or on the last finished one. */
	const focus = $derived.by(() => {
		if (!inferring || !tokens) return undefined;
		const last = blocks.at(-1);
		if (!last) return undefined;
		if (last.box) {
			const [x1, y1, x2, y2] = boxToPixels(last.box, 1, 1);
			return { x: (x1 + x2) / 2, y: (y1 + y2) / 2 };
		}
		if (!last.start) return undefined;
		// About 50 characters to a line, 2.5 % of the page a line: an estimate, since only the corners are known.
		const lines = Math.floor(last.text.length / 50);
		return { x: Math.min(1, last.start[0] + 0.12), y: Math.min(1, last.start[1] + 0.012 + lines * 0.025) };
	});
	const newest = $derived.by(() => {
		if (!reading) return undefined;
		for (let i = blocks.length - 1; i >= 0; i--) if (blocks[i]!.box) return i;
		return undefined;
	});
	/**
	 * Slow only when the vision encoder or the decoder runs on the CPU. embed_tokens is a table lookup: on an adapter
	 * without shader-f16 it alone falls back to WASM and costs nothing worth a warning.
	 */
	const onCpu = $derived(
		loaded !== undefined &&
			(loaded.backend === 'wasm' ||
				loaded.sessions.some((s) => s.graph !== 'embed_tokens' && s.backend === 'wasm')),
	);
	const doneSeconds = $derived(
		result
			? Math.round((result.preprocessSeconds + result.visionSeconds + result.decodeSeconds) * 10) / 10
			: 0,
	);
	const software = $derived(loaded?.adapter?.fallback ?? false);
	const slow = $derived((onCpu || software) && !bannerClosed);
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
		if (!inferring) {
			const bytes = client.state.phase === 'loading' ? client.state.bytes : undefined;
			if (bytes && client.state.step === 'download' && bytes.done < bytes.total)
				return t('phase.waitingBytes', { done: mbNumber(bytes.done), total: mbNumber(bytes.total) });
			return t('phase.waitingSetup');
		}
		if (!step || step === 'prepare') return t('phase.prepare');
		if (step === 'vision' || step === 'prefill') {
			// One long call with no inner progress: a clock, never a percentage.
			const usual =
				visionEstimate && step === 'vision' ? t('phase.visionUsual', { t: Math.round(visionEstimate) }) : '';
			return t('phase.vision', { t: since(client.state.since) }) + usual;
		}
		const elapsed = since(readStarted);
		return words === 1
			? t('phase.decodeOne', { t: elapsed })
			: t('phase.decode', { n: num(words), t: elapsed });
	});
	const colour = (cls: string | null) => `var(--cls-${cls === null ? 0 : classes.indexOf(cls) % 6})`;
	const mb = (bytes: number) => `${Math.round(bytes / 1e6)} MB`;
	const mbNumber = (bytes: number) => num(Math.round(bytes / 1e6));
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

	/** Ask the browser to keep this site's storage (the 1.4 GB model) from eviction; a second at most. */
	async function persistStorage() {
		if (!navigator.storage?.persist) return;
		const asked = navigator.storage.persist().catch(() => false);
		await Promise.race([asked, new Promise((resolve) => setTimeout(resolve, 1000))]);
	}

	async function measureStorage() {
		const estimate = await navigator.storage?.estimate?.().catch(() => undefined);
		const persisted = (await navigator.storage?.persisted?.().catch(() => false)) ?? false;
		if (estimate?.quota != null) storage = { used: estimate.usage ?? 0, quota: estimate.quota, persisted };
	}

	$effect(() => {
		if (detailsOpen) void measureStorage();
	});
	$effect(() => {
		document.documentElement.lang = locale();
	});

	function load(): Promise<void> {
		loadFailure = '';
		appliedBackend = backend;
		loading = (cache ? persistStorage() : Promise.resolve())
			.then(() =>
				client.initialize({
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
				}),
			)
			.then(() => void measureStorage())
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

	function save(kind: ExportKind) {
		const base = file?.name.replace(/\.[^.]+$/, '') ?? 'page';
		const exportPage = {
			blocks,
			width: size?.width ?? 0,
			height: size?.height ?? 0,
			fileName: file?.name ?? 'page',
		};
		const body =
			kind === 'alto'
				? toAlto(exportPage)
				: kind === 'page'
					? toPageXml(exportPage)
					: kind === 'txt'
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
			new Blob([body], {
				type: kind === 'txt' ? 'text/plain' : kind === 'json' ? 'application/json' : 'application/xml',
			}),
		);
		const a = document.createElement('a');
		a.href = url;
		a.download = kind === 'alto' || kind === 'page' ? `${base}_${kind}.xml` : `${base}.${kind}`;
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
		void measureStorage();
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

{#snippet slowNote()}
	<div
		class="note warn"
		data-testid="slow"
		role="status"
		title="{software ? t('banner.software') : t('banner.cpu')}{t('banner.minutes')}"
	>
		<Icon name="alert" size={15} />
		<span>{software ? t('banner.shortSoftware') : t('banner.short')}</span>
		<button class="link" onclick={() => (detailsOpen = true)}>{t('banner.why')}</button>
		<button class="dismiss" aria-label={t('banner.dismiss')} onclick={() => (bannerClosed = true)}
			><Icon name="x" size={13} /></button
		>
	</div>
{/snippet}

<div class="app" class:chosen={!!imageUrl}>
	<header>
		<div class="brand">
			<h1>{t('app.title')}</h1>
			<p>{t('app.lead')}</p>
		</div>
		<div class="tools">
			<button
				class="btn quiet"
				onclick={() => setLocale(locale() === 'sv' ? 'en' : 'sv')}
				aria-label={t('app.languageLabel')}
				lang={locale() === 'sv' ? 'en' : 'sv'}
				data-testid="language">{t('app.language')}</button
			>
			<button class="btn quiet" onclick={() => (detailsOpen = true)} data-testid="details-button">
				<Icon name="settings" size={16} />
				{t('app.details')}
			</button>
		</div>
	</header>

	{#if loadFailure && !reading}
		<div class="card error" data-testid="failure">
			<strong>{t('fail.load')}</strong>
			<pre>{loadFailure}</pre>
			<div class="actions">
				<button class="btn primary" onclick={load}><Icon name="refresh" size={16} /> {t('fail.retry')}</button
				>
				<button class="btn" onclick={() => (detailsOpen = true)}>{t('app.details')}</button>
			</div>
		</div>
	{/if}

	{#if !imageUrl}
		<main class="start">
			<div class="column">
				{#if slow}{@render slowNote()}{/if}
				<Dropzone onfile={start} />
				<RiksarkivetImport onfile={start} />
				<Examples {examples} onpick={pickExample} />
			</div>
		</main>
	{:else}
		<main class="desk">
			<section class="panel page">
				{#if size}
					<PageView
						src={imageUrl}
						width={size.width}
						height={size.height}
						{blocks}
						dimmed={waitingForModel}
						{scanning}
						{focus}
						{newest}
						bind:hovered
						{colour}
						onselect={(i) => select(i, 'text')}
					/>
				{/if}
				{#if classes.length}
					<p class="legend">
						{t('legend')}
						{#each classes as cls (cls)}<span class="chip" style="--c: {colour(cls)}">{cls}</span>{/each}
					</p>
				{/if}
			</section>
			<section class="text">
				{#if wide && !reading}
					<div class="card">
						<span>{t('wide.note')}</span>
						<div class="actions">
							<button class="btn small" onclick={() => readHalf('left')}>{t('wide.left')}</button>
							<button class="btn small" onclick={() => readHalf('right')}>{t('wide.right')}</button>
						</div>
					</div>
				{/if}
				{#if failure}
					<div class="card error" data-testid="failure">
						<strong>{fitSide ? t('fail.tooLarge') : t('fail.read')}</strong>
						<pre>{failure}</pre>
						<div class="actions">
							{#if fitSide}
								<button class="btn primary small" onclick={readScaled} data-testid="read-scaled"
									>{t('fail.readAt', { px: fitSide })}</button
								>
							{:else}
								<button class="btn primary small" onclick={read} data-testid="retry"
									><Icon name="refresh" size={14} /> {t('fail.retry')}</button
								>
							{/if}
						</div>
					</div>
				{/if}
				<Transcript
					placeholder={blocks.length === 0 && !(inferring && !tokens)}
					{blocks}
					waiting={inferring && !tokens}
					streaming={inferring && !!tokens}
					bind:hovered
					{colour}
					onselect={(i) => select(i, 'box')}
				/>
			</section>
		</main>

		<footer class="bar" class:active={inferring} data-testid="state">
			<div class="status">
				{#if reading}
					<span class="dot live" aria-hidden="true"></span>
					<span class="phase">{phase}</span>
					{#if stalled}<span class="quiet" data-testid="stalled">{t('phase.stalled', { t: stalled })}{step === 'vision' || step === 'prefill'
								? t('phase.stalledLong')
								: ''}</span>{/if}
				{:else if result}
					<span class="dot ok" aria-hidden="true"></span>
					<span class="phase" data-testid="stamp"
						>{t('phase.done', { t: num(doneSeconds) })}{t('phase.words', { n: num(words) })}{result.finish ===
						'length'
							? t(
									'phase.doneLength',
								)
							: result.finish ===
								  'stopped'
								? t(
										'phase.doneStopped',
									)
								: ''}</span
					>
				{:else if failure}
					<span class="dot bad" aria-hidden="true"></span>
					<span class="phase">{fitSide ? t('fail.tooLarge') : t('fail.read')}</span>
				{/if}
				{#if slow}{@render slowNote()}{/if}
			</div>
			<div class="actions">
				{#if reading}
					<button class="btn" onclick={() => abort?.abort()} data-testid="stop">
						<Icon name="stop" size={12} />
						{t('phase.stop')}
					</button>
				{:else}
					{#if result}
						<button class="btn" onclick={copyText} data-testid="copy-text"
							><Icon name={copiedText ? 'check' : 'copy'} size={16} />
							{copiedText ? t('done.copied') : t('done.copy')}</button
						>
						<ExportMenu onsave={save} />
					{/if}
					<button class="btn primary" onclick={reset} data-testid="another"
						><Icon name="image" size={16} /> {result ? t('done.another') : t('fail.another')}</button
					>
				{/if}
			</div>
		</footer>
	{/if}
</div>

<LoadToast state={client.state} {now} lifted={!!imageUrl} />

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
	{storage}
/>

<style>
	.app {
		display: flex;
		flex-direction: column;
		min-height: 100vh;
		max-width: 1560px;
		margin: 0 auto;
		padding: 0 var(--s5);
	}
	/* With a page chosen everything fits the window: the two columns take what the header and bar leave. */
	.app.chosen {
		height: 100vh;
		height: 100dvh;
	}
	header {
		flex: none;
		display: flex;
		justify-content: space-between;
		align-items: center;
		gap: var(--s4);
		min-height: 60px;
		border-bottom: 1px solid var(--line);
	}
	.brand {
		display: flex;
		align-items: baseline;
		flex-wrap: wrap;
		gap: 2px var(--s3);
		min-width: 0;
	}
	h1 {
		margin: 0;
		font: 600 20px/1.2 var(--reading);
		letter-spacing: 0.005em;
	}
	.brand p {
		margin: 0;
		color: var(--muted);
		font-size: 14px;
	}
	.tools {
		flex: none;
		display: flex;
		gap: var(--s1);
	}
	main {
		flex: 1;
		min-height: 0;
	}
	/* The empty state: one tidy centred column. */
	.start {
		display: flex;
		justify-content: center;
		padding: var(--s6) 0 var(--s6);
	}
	.column {
		display: flex;
		flex-direction: column;
		gap: var(--s5);
		width: min(760px, 100%);
	}
	/* A page chosen: two equal columns, the page and its text. */
	.desk {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
		gap: var(--s4);
		padding-top: var(--s4);
	}
	.panel,
	.text {
		min-height: 0;
		display: flex;
		flex-direction: column;
		gap: var(--s3);
	}
	.panel {
		padding: var(--s4);
		border: 1px solid var(--line);
		border-radius: var(--radius);
		background: var(--surface);
	}
	.legend {
		flex: none;
		margin: 0;
		font-size: 12px;
		color: var(--muted);
		text-align: center;
	}
	.chip {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		margin-left: var(--s2);
		color: var(--ink);
	}
	.chip::before {
		content: '';
		width: 10px;
		height: 10px;
		border: 1.5px solid var(--c);
		border-radius: 1px;
	}
	.card {
		flex: none;
		display: flex;
		flex-direction: column;
		gap: var(--s2);
		padding: var(--s3) var(--s4);
		border: 1px solid var(--line);
		border-radius: var(--radius);
		background: var(--surface);
		color: var(--muted);
		font-size: 14px;
	}
	.app > .card {
		margin-top: var(--s4);
	}
	.card.error {
		border-color: color-mix(in srgb, var(--danger) 35%, var(--line));
		background: color-mix(in srgb, var(--danger) 4%, var(--surface));
	}
	.card.error strong {
		color: var(--danger);
		font-weight: 600;
	}
	.card pre {
		margin: 0;
		max-height: 120px;
		overflow: auto;
		font: 12px/1.5 var(--mono);
		white-space: pre-wrap;
		color: var(--muted);
	}
	.actions {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--s2);
	}
	/* One bar under both columns: what is happening on the left, what to do next on the right. */
	.bar {
		position: relative;
		flex: none;
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--s4);
		min-height: 60px;
		padding: var(--s3) 0;
	}
	/* While the model works, a thin oxblood line runs along the bar's top edge. */
	.bar.active::before {
		content: '';
		position: absolute;
		top: 0;
		left: 0;
		right: 0;
		height: 2px;
		background: linear-gradient(90deg, transparent, var(--accent), transparent) no-repeat;
		background-size: 25% 100%;
		animation: run 2.4s ease-in-out infinite;
	}
	.status {
		display: flex;
		align-items: center;
		flex-wrap: wrap;
		gap: var(--s2) var(--s3);
		min-width: 0;
		font-size: 14px;
		color: var(--ink);
	}
	.phase {
		font-variant-numeric: tabular-nums;
	}
	.quiet {
		color: var(--muted);
	}
	.dot {
		flex: none;
		width: 8px;
		height: 8px;
		border-radius: 50%;
		background: var(--faint);
	}
	.dot.live {
		background: var(--accent);
		animation: breathe 1.6s ease-in-out infinite;
	}
	.dot.ok {
		background: var(--ok);
	}
	.dot.bad {
		background: var(--danger);
	}
	.bar .actions {
		flex: none;
		justify-content: flex-end;
	}
	/* Warnings: a quiet light-amber note, never a banner. */
	.note.warn {
		display: inline-flex;
		align-items: center;
		align-self: flex-start;
		gap: var(--s2);
		padding: 4px 6px 4px 10px;
		border: 1px solid var(--warn-line);
		border-radius: 999px;
		background: var(--warn-bg);
		color: var(--warn-ink);
		font-size: 13px;
		line-height: 1.3;
	}
	.column > .note.warn {
		align-self: center;
	}
	.link {
		padding: 0;
		border: 0;
		background: none;
		color: var(--warn-ink);
		font-size: 13px;
		font-weight: 600;
		text-decoration: underline;
		text-underline-offset: 2px;
	}
	.dismiss {
		display: grid;
		place-items: center;
		width: 20px;
		height: 20px;
		padding: 0;
		border: 0;
		border-radius: 50%;
		background: none;
		color: var(--warn-ink);
		opacity: 0.7;
	}
	.dismiss:hover {
		opacity: 1;
		background: rgb(0 0 0 / 0.05);
	}
	@keyframes run {
		from {
			background-position: -40% 0;
		}
		to {
			background-position: 140% 0;
		}
	}
	@keyframes breathe {
		50% {
			opacity: 0.35;
		}
	}
	@media (max-width: 900px) {
		.app {
			padding: 0 var(--s4);
		}
		.app.chosen {
			height: auto;
			min-height: 100vh;
		}
		.desk {
			grid-template-columns: minmax(0, 1fr);
		}
		.panel {
			height: 72vh;
		}
		.text {
			min-height: 50vh;
		}
		.bar {
			position: sticky;
			bottom: 0;
			z-index: 10;
			flex-wrap: wrap;
			background: var(--bg);
			border-top: 1px solid var(--line);
			margin-top: var(--s4);
		}
	}
</style>
