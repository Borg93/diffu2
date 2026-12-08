<script lang="ts">
	/** Everything technical, closed by default: model and backend, page size, adapter facts, timings, the cache. */
	import { PACKS, type BackendChoice, type InitializeResult, type PackName } from '#lib/reader/types.ts';
	import { num, t } from '#lib/i18n.svelte.ts';
	import Icon from './Icon.svelte';

	let {
		open = $bindable(),
		pack = $bindable(),
		backend = $bindable(),
		maxSide = $bindable(),
		cache = $bindable(),
		maxNewTokens = $bindable(),
		visionOnCpu = $bindable(),
		embedOnCpu = $bindable(),
		decoderOnCpu = $bindable(),
		busy,
		appliedBackend,
		probe,
		loaded,
		timings,
		log,
		onapply,
		onclearcache,
		storage,
	}: {
		open: boolean;
		pack: PackName;
		backend: BackendChoice;
		maxSide: number;
		cache: boolean;
		maxNewTokens: number;
		visionOnCpu: boolean;
		embedOnCpu: boolean;
		decoderOnCpu: boolean;
		busy: boolean;
		/** The backend choice the loaded model was made with. */
		appliedBackend: BackendChoice | undefined;
		probe:
			| {
					name: string;
					fallback: boolean;
					shaderF16: boolean;
					maxBufferSize: number;
					maxStorageBufferBindingSize: number;
			  }
			| { name: null; reason: string }
			| undefined;
		loaded: InitializeResult | undefined;
		timings: string;
		log: string[];
		onapply: () => void;
		onclearcache: () => Promise<string>;
		/** navigator.storage: bytes used and allowed for this site, and whether it is kept from eviction. */
		storage?: { used: number; quota: number; persisted: boolean } | undefined;
	} = $props();

	let copied = $state(false);
	let cacheNote = $state('');
	const GRAPH_NAMES = {
		vision_encoder: 'Vision encoder',
		embed_tokens: 'Token table',
		decoder_model_merged: 'Decoder',
	};
	const mib = (n: number) => `${Math.round(n / 2 ** 20).toLocaleString('en')} MiB`;
	const gib = (n: number) =>
		n >= 1e9 ? `${num(Math.round(n / 1e8) / 10)} GB` : `${num(Math.round(n / 1e6))} MB`;
	const gb = (bytes: readonly number[]) => `${(bytes.reduce((a, b) => a + b, 0) / 1e9).toFixed(1)} GB`;
	const stale = $derived(loaded !== undefined && (loaded.pack !== pack || appliedBackend !== backend));

	async function copy() {
		await navigator.clipboard.writeText(timings).catch(() => undefined);
		copied = true;
		setTimeout(() => (copied = false), 1500);
	}
</script>

<svelte:window onkeydown={(e) => open && e.key === 'Escape' && (open = false)} />

{#if open}
	<button class="scrim" aria-label={t('details.close')} onclick={() => (open = false)}></button>
	<aside class="drawer" aria-label={t('details.title')} data-testid="details">
		<header>
			<h2>{t('details.title')}</h2>
			<button class="btn quiet" onclick={() => (open = false)} aria-label="Close"><Icon name="x" /></button>
		</header>

		<section>
			<h3>{t('d.model')}</h3>
			<label>
				{t('d.version')}
				<select bind:value={pack} disabled={busy} data-testid="pack">
					{#each PACKS as p (p.name)}
						<option value={p.name}>{p.title} ({gb(p.bytes)})</option>
					{/each}
				</select>
			</label>
			<p class="note">{PACKS.find((p) => p.name === pack)?.note}</p>
			<label>
				{t('d.runsOn')}
				<select bind:value={backend} disabled={busy} data-testid="backend">
					<option value="auto">Automatic (the GPU when there is one)</option>
					<option value="webgpu">GPU (WebGPU)</option>
					<option value="wasm">CPU (WebAssembly, slow)</option>
					<option value="webgpu-software">Software WebGPU (testing)</option>
				</select>
			</label>
			<details>
				<summary>{t('d.partsCpu')}</summary>
				<label class="check"
					><input type="checkbox" bind:checked={visionOnCpu} disabled={busy} /> Vision encoder</label
				>
				<label class="check"
					><input type="checkbox" bind:checked={embedOnCpu} disabled={busy} /> Token table</label
				>
				<label class="check"
					><input type="checkbox" bind:checked={decoderOnCpu} disabled={busy} /> Decoder</label
				>
			</details>
			<button class="btn" class:primary={stale} onclick={onapply} disabled={busy} data-testid="load">
				<Icon name="refresh" size={16} />
				{stale ? t('d.loadThis') : t('d.reload')}
			</button>
		</section>

		<section>
			<h3>{t('d.reading')}</h3>
			<label>
				{t('d.pageSize')}
				<select bind:value={maxSide} disabled={busy} data-testid="side">
					<option value={0}>As it is (as trained, up to 2048 px)</option>
					<option value={1536}>1536 px, faster (accuracy not measured)</option>
					<option value={1280}>1280 px, faster still (accuracy not measured)</option>
					{#if maxSide && ![1536, 1280].includes(maxSide)}<option value={maxSide}>{maxSide} px</option>{/if}
				</select>
			</label>
			<label>
				{t('d.maxTokens')}
				<input type="number" min="1" max="9000" bind:value={maxNewTokens} disabled={busy} />
			</label>
		</section>

		<section>
			<h3>{t('d.browser')}</h3>
			<dl>
				<dt>GPU adapter</dt>
				<dd>
					{#if loaded?.adapter}
						{[loaded.adapter.vendor, loaded.adapter.architecture, loaded.adapter.description]
							.filter(Boolean)
							.join(' · ')}
						{loaded.adapter.fallback ? '(software)' : ''}
					{:else if probe}
						{probe.name ?? `none: ${probe.reason}`}
					{:else}…{/if}
				</dd>
				<dt>shader-f16</dt>
				<dd>
					{loaded?.adapter
						? loaded.adapter.shaderF16
							? 'yes'
							: 'no'
						: probe && probe.name !== null
							? probe.shaderF16
								? 'yes'
								: 'no'
							: '–'}
				</dd>
				<dt>Largest buffer</dt>
				<dd>
					{loaded?.adapter
						? mib(loaded.adapter.maxStorageBufferBindingSize)
						: probe && probe.name !== null
							? mib(probe.maxStorageBufferBindingSize)
							: '–'}
					<small>maxStorageBufferBindingSize</small>
				</dd>
				<dt>{t('details.storage')}</dt>
				<dd data-testid="storage">
					{#if storage}
						{t('details.storageUse', { used: gib(storage.used), quota: gib(storage.quota) })}
						<small>{storage.persisted ? t('details.persisted') : t('details.notPersisted')}</small>
					{:else}–{/if}
				</dd>
				{#if loaded}
					{#each loaded.sessions as s (s.graph)}
						<dt>{GRAPH_NAMES[s.graph]}</dt>
						<dd class:cpu={s.backend === 'wasm'}>{s.backend === 'wasm' ? 'CPU (WASM)' : 'GPU (WebGPU)'}</dd>
					{/each}
				{/if}
			</dl>
			<label class="check"><input type="checkbox" bind:checked={cache} disabled={busy} /> {t('d.keep')}</label
			>
			<p class="row">
				<button
					class="btn"
					disabled={busy}
					data-testid="clear-cache"
					onclick={async () => (cacheNote = await onclearcache())}>{t('d.clear')}</button
				>
				<small>{cacheNote}</small>
			</p>
		</section>

		{#if timings}
			<section>
				<h3>
					{t('d.timings')}
					<button class="btn" onclick={copy} data-testid="copy-timings">
						<Icon name={copied ? 'check' : 'copy'} size={14} />{copied ? t('done.copied') : t('d.copy')}
					</button>
				</h3>
				<pre data-testid="timings">{timings}</pre>
			</section>
		{/if}
		{#if log.length}
			<details>
				<summary>{t('d.log', { n: log.length })}</summary>
				<pre>{log.slice(-400).join('\n')}</pre>
			</details>
		{/if}
	</aside>
{/if}

<style>
	.scrim {
		position: fixed;
		inset: 0;
		z-index: 30;
		border: 0;
		background: rgb(31 26 23 / 0.25);
		cursor: default;
	}
	.drawer {
		position: fixed;
		top: 0;
		right: 0;
		bottom: 0;
		z-index: 31;
		width: min(460px, 100vw);
		overflow: auto;
		padding: var(--s4) var(--s5) var(--s6);
		background: var(--surface);
		border-left: 1px solid var(--line);
		box-shadow: var(--shadow);
		animation: in 0.2s ease-out;
	}
	header {
		display: flex;
		justify-content: space-between;
		align-items: center;
	}
	h2 {
		margin: 0;
		font-size: 17px;
		font-weight: 600;
	}
	section {
		display: flex;
		flex-direction: column;
		gap: var(--s3);
		padding: var(--s4) 0;
		border-bottom: 1px solid var(--line);
	}
	h3 {
		display: flex;
		justify-content: space-between;
		align-items: center;
		margin: 0;
		font-size: 11px;
		font-weight: 600;
		color: var(--muted);
		text-transform: uppercase;
		letter-spacing: 0.08em;
	}
	label {
		display: flex;
		flex-direction: column;
		gap: var(--s1);
		font-size: 14px;
		color: var(--muted);
	}
	label.check {
		flex-direction: row;
		align-items: center;
		gap: var(--s2);
		color: var(--ink);
	}
	select,
	input[type='number'] {
		padding: 8px 10px;
		border: 1px solid var(--line);
		border-radius: var(--radius-sm);
		background: var(--surface);
		color: var(--ink);
	}
	.note {
		margin: 0;
		font-size: 13px;
		color: var(--faint);
	}
	.row {
		display: flex;
		align-items: center;
		gap: var(--s3);
		margin: 0;
	}
	dl {
		display: grid;
		grid-template-columns: 9em 1fr;
		gap: var(--s2) var(--s3);
		margin: 0;
		font-size: 14px;
	}
	dt {
		color: var(--muted);
	}
	dd {
		margin: 0;
		overflow-wrap: anywhere;
	}
	dd small {
		display: block;
		color: var(--faint);
		font-size: 12px;
	}
	dd.cpu {
		color: var(--warn-ink);
	}
	details summary {
		cursor: pointer;
		color: var(--muted);
		font-size: 14px;
	}
	pre {
		margin: 0;
		padding: var(--s3);
		max-height: 320px;
		overflow: auto;
		border-radius: var(--radius-sm);
		background: var(--surface-2);
		font: 12px/1.5 var(--mono);
		white-space: pre-wrap;
		overflow-wrap: anywhere;
	}
	@keyframes in {
		from {
			transform: translateX(24px);
			opacity: 0;
		}
	}
</style>
