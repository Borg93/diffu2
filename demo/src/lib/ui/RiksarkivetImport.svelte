<script lang="ts">
	// Adapted from AI-Riksarkivet/ra-atr (frontend/src/lib/components/RiksarkivetImport.svelte), Apache-2.0.
	/**
	 * A page straight from Riksarkivet: paste a reference code, an image id or a bildvisning/IIIF link; pick a page
	 * from the volume's thumbnails (or go straight to the page the link named); the page is fetched at about 2048 px
	 * and handed on like a dropped file.
	 */
	import {
		UnreachableError,
		fetchPage,
		resolveVolume,
		thumbnailUrl,
		type Volume,
		type VolumePage,
	} from '#lib/riksarkivet.ts';
	import { num, t } from '#lib/i18n.svelte.ts';

	let { onfile }: { onfile: (file: File) => void } = $props();

	const STEP = 24;
	let input = $state('');
	let busy = $state('');
	let error = $state('');
	let volume = $state<Volume>();
	let shown = $state(STEP);
	let abort: AbortController | undefined;

	async function open() {
		const text = input.trim();
		if (!text) return;
		abort?.abort();
		const mine = (abort = new AbortController());
		error = '';
		volume = undefined;
		try {
			busy = t('ra.resolving');
			const found = await resolveVolume(
				text,
				(stage) => (busy = t(stage === 'resolving' ? 'ra.resolving' : 'ra.manifest')),
				mine.signal,
			);
			const named = found.page ? found.pages.find((p) => p.number === found.page) : undefined;
			if (mine.signal.aborted) return;
			if (named) return await pick(found, named);
			volume = found;
			shown = STEP;
		} catch (e) {
			if (!mine.signal.aborted)
				error =
					e instanceof UnreachableError
						? t('ra.unreachable', { host: e.host })
						: e instanceof Error
							? e.message
							: String(e);
		} finally {
			// A newer lookup owns the status line once it has started.
			if (abort === mine) busy = '';
		}
	}

	async function pick(from: Volume, page: VolumePage) {
		const mine = (abort ??= new AbortController());
		error = '';
		busy = t('ra.fetching', { n: page.number });
		try {
			onfile(await fetchPage(from, page, mine.signal));
			volume = undefined;
		} catch (e) {
			if (!mine.signal.aborted) error = e instanceof Error ? e.message : String(e);
		} finally {
			if (abort === mine) busy = '';
		}
	}
</script>

<section class="ra" data-testid="riksarkivet">
	<h2>{t('ra.title')}</h2>
	<form
		onsubmit={(e) => {
			e.preventDefault();
			void open();
		}}
	>
		<input
			type="text"
			bind:value={input}
			placeholder={t('ra.placeholder')}
			aria-label={t('ra.placeholder')}
			data-testid="ra-input"
			spellcheck="false"
		/>
		<button class="btn" type="submit" disabled={!input.trim()} data-testid="ra-open">{t('ra.open')}</button>
	</form>
	{#if busy}<p class="status" role="status">{busy}</p>{/if}
	{#if error}<p class="status error" data-testid="ra-error">{error}</p>{/if}
	{#if volume}
		<div class="volume">
			<div class="head">
				<span title={volume.title}>{volume.title}</span>
				<small>{t('ra.pages', { n: num(volume.pages.length) })}</small>
				<button class="btn quiet small" onclick={() => (volume = undefined)}>{t('ra.close')}</button>
			</div>
			<div class="grid" data-testid="ra-pages">
				{#each volume.pages.slice(0, shown) as page (page.number)}
					<button
						onclick={() => volume && pick(volume, page)}
						disabled={!!busy}
						title={t('ra.page', { n: page.number })}
					>
						<img src={thumbnailUrl(page)} alt="" loading="lazy" crossorigin="anonymous" />
						<span>{page.number}</span>
					</button>
				{/each}
			</div>
			{#if shown < volume.pages.length}
				<button class="btn quiet small more" onclick={() => (shown += STEP)}>{t('ra.more')}</button>
			{/if}
		</div>
	{/if}
</section>

<style>
	.ra {
		display: flex;
		flex-direction: column;
		gap: var(--s2);
	}
	h2 {
		margin: 0;
		color: var(--muted);
		font: 600 12px/1.4 var(--type);
		letter-spacing: 0.12em;
		text-transform: uppercase;
	}
	form {
		display: flex;
		gap: var(--s2);
	}
	input {
		flex: 1;
		min-width: 0;
		padding: 8px 12px;
		border: 1px solid var(--line);
		border-radius: var(--radius-sm);
		background: rgb(20 12 6 / 0.55);
		color: var(--ink);
		font: 15px/1.4 var(--type);
	}
	input::placeholder {
		color: var(--faint);
	}
	.status {
		margin: 0;
		color: var(--muted);
		font-size: 14px;
	}
	.status.error {
		color: var(--danger);
	}
	.volume {
		display: flex;
		flex-direction: column;
		gap: var(--s2);
		padding: var(--s3);
		border: 1px solid var(--line);
		border-radius: var(--radius-sm);
		background: rgb(20 12 6 / 0.45);
	}
	.head {
		display: flex;
		align-items: baseline;
		gap: var(--s2);
		min-width: 0;
	}
	.head span {
		flex: 1;
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		font: 15px/1.4 var(--reading);
	}
	.head small {
		color: var(--muted);
		white-space: nowrap;
	}
	.grid {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(84px, 1fr));
		gap: var(--s2);
		max-height: 300px;
		overflow: auto;
	}
	.grid button {
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 2px;
		padding: 4px;
		border: 1px solid transparent;
		border-radius: 4px;
		background: none;
		color: var(--muted);
		font: 12px/1.2 var(--type);
		cursor: pointer;
	}
	.grid button:hover,
	.grid button:focus-visible {
		border-color: var(--accent);
		color: var(--ink);
	}
	.grid img {
		width: 100%;
		aspect-ratio: 3 / 4;
		object-fit: contain;
		background: rgb(0 0 0 / 0.3);
	}
	.more {
		align-self: center;
	}
</style>
