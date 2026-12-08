<script lang="ts">
	/** Everything technical, closed by default: model and backend, page size, adapter facts, timings, the cache. */
	import { PACKS, type BackendChoice, type InitializeResult, type PackName } from '#lib/reader/types.ts';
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
	} = $props();

	let copied = $state(false);
	let cacheNote = $state('');
	const GRAPH_NAMES = {
		vision_encoder: 'Vision encoder',
		embed_tokens: 'Token table',
		decoder_model_merged: 'Decoder',
	};
	const mib = (n: number) => `${Math.round(n / 2 ** 20).toLocaleString('en')} MiB`;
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
	<button class="scrim" aria-label="Close details" onclick={() => (open = false)}></button>
	<aside class="drawer" aria-label="Details" data-testid="details">
		<header>
			<h2>Details</h2>
			<button class="btn quiet" onclick={() => (open = false)} aria-label="Close"><Icon name="x" /></button>
		</header>

		<section>
			<h3>Model</h3>
			<label>
				Version
				<select bind:value={pack} disabled={busy} data-testid="pack">
					{#each PACKS as p (p.name)}
						<option value={p.name}>{p.title} ({gb(p.bytes)})</option>
					{/each}
				</select>
			</label>
			<p class="note">{PACKS.find((p) => p.name === pack)?.note}</p>
			<label>
				Runs on
				<select bind:value={backend} disabled={busy} data-testid="backend">
					<option value="auto">Automatic (the GPU when there is one)</option>
					<option value="webgpu">GPU (WebGPU)</option>
					<option value="wasm">CPU (WebAssembly, slow)</option>
					<option value="webgpu-software">Software WebGPU (testing)</option>
				</select>
			</label>
			<details>
				<summary>Parts on the CPU</summary>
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
				{stale ? 'Load this version' : 'Reload the model'}
			</button>
		</section>

		<section>
			<h3>Reading</h3>
			<label>
				Page size
				<select bind:value={maxSide} disabled={busy} data-testid="side">
					<option value={0}>As it is (as trained, up to 2048 px)</option>
					<option value={1536}>1536 px, faster (accuracy not measured)</option>
					<option value={1280}>1280 px, faster still (accuracy not measured)</option>
					{#if maxSide && ![1536, 1280].includes(maxSide)}<option value={maxSide}>{maxSide} px</option>{/if}
				</select>
			</label>
			<label>
				Most new tokens
				<input type="number" min="1" max="9000" bind:value={maxNewTokens} disabled={busy} />
			</label>
		</section>

		<section>
			<h3>This browser</h3>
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
				{#if loaded}
					{#each loaded.sessions as s (s.graph)}
						<dt>{GRAPH_NAMES[s.graph]}</dt>
						<dd class:cpu={s.backend === 'wasm'}>{s.backend === 'wasm' ? 'CPU (WASM)' : 'GPU (WebGPU)'}</dd>
					{/each}
				{/if}
			</dl>
			<label class="check"
				><input type="checkbox" bind:checked={cache} disabled={busy} /> Keep the model in this browser</label
			>
			<p class="row">
				<button
					class="btn"
					disabled={busy}
					data-testid="clear-cache"
					onclick={async () => (cacheNote = await onclearcache())}>Clear cached model</button
				>
				<small>{cacheNote}</small>
			</p>
		</section>

		{#if timings}
			<section>
				<h3>
					Timings
					<button class="btn" onclick={copy} data-testid="copy-timings">
						<Icon name={copied ? 'check' : 'copy'} size={14} />{copied ? 'Copied' : 'Copy'}
					</button>
				</h3>
				<pre data-testid="timings">{timings}</pre>
			</section>
		{/if}
		{#if log.length}
			<details>
				<summary>Runtime log ({log.length} lines)</summary>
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
		background: rgb(0 0 0 / 0.45);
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
		background: var(--panel);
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
		font-size: 18px;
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
		font-size: 13px;
		font-weight: 600;
		color: var(--muted);
		text-transform: uppercase;
		letter-spacing: 0.05em;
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
		background: var(--panel-2);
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
		color: var(--warn);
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
		background: var(--bg);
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
