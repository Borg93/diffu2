<script lang="ts" module>
	export interface Example {
		file: string;
		thumb: string;
		caption: string;
		caption_sv?: string;
		id: string;
	}
</script>

<script lang="ts">
	import { locale, t } from '#lib/i18n.svelte.ts';
	/** Example pages as thumbnails: one click (or Enter) reads one. */
	let {
		examples,
		onpick,
		compact = false,
	}: { examples: Example[]; onpick: (example: Example) => void; compact?: boolean } = $props();
	const caption = (e: Example) => (locale() === 'sv' && e.caption_sv) || e.caption;
</script>

{#if examples.length}
	<section class="examples" class:compact data-testid="examples">
		<h2 class="label">{compact ? t('examples.compact') : t('examples.title')}</h2>
		<div class="row">
			{#each examples as example (example.file)}
				<button onclick={() => onpick(example)} title={caption(example)}>
					<img src="/examples/{example.thumb}" alt="" />
					<span>{caption(example)}</span>
				</button>
			{/each}
		</div>
	</section>
{/if}

<style>
	.examples {
		display: flex;
		flex-direction: column;
		gap: var(--s3);
	}
	.row {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: var(--s4);
	}
	button {
		display: flex;
		flex-direction: column;
		padding: 0;
		overflow: hidden;
		border: 1px solid var(--line);
		border-radius: var(--radius);
		background: var(--surface);
		text-align: left;
		color: var(--ink);
		box-shadow: var(--shadow-sm);
		transition:
			border-color 0.15s,
			box-shadow 0.15s,
			transform 0.15s;
	}
	button:hover,
	button:focus-visible {
		border-color: var(--accent);
		box-shadow: var(--shadow);
		transform: translateY(-2px);
	}
	img {
		display: block;
		height: 200px;
		width: 100%;
		object-fit: cover;
		object-position: top;
		border-bottom: 1px solid var(--line);
		background: var(--surface-2);
	}
	span {
		padding: 10px 12px 12px;
		font-size: 13px;
		line-height: 1.4;
		color: var(--muted);
	}
	.compact button {
		flex-direction: row;
		align-items: center;
		width: auto;
		max-width: 240px;
	}
	.compact img {
		height: 40px;
		width: 30px;
		border-bottom: 0;
	}
	.compact span {
		padding: 4px 8px;
	}
	@media (max-width: 600px) {
		.row {
			grid-template-columns: minmax(0, 1fr);
		}
		img {
			height: 140px;
		}
	}
</style>
