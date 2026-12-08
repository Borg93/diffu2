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
		<h2>{compact ? t('examples.compact') : t('examples.title')}</h2>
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
		gap: var(--s2);
	}
	h2 {
		margin: 0;
		font: 600 12px/1.4 var(--type);
		letter-spacing: 0.12em;
		text-transform: uppercase;
		color: var(--muted);
	}
	.row {
		display: flex;
		gap: var(--s5);
	}
	.row {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
	}
	button {
		display: flex;
		flex-direction: column;
		gap: var(--s2);
		padding: 0;
		border: 0;
		background: none;
		text-align: left;
		color: var(--ink);
		transition:
			border-color 0.15s,
			transform 0.15s;
	}
	button:hover img,
	button:focus-visible img {
		transform: translateY(-3px) rotate(-0.4deg);
		box-shadow:
			0 0 0 2px var(--accent),
			var(--shadow);
	}
	img {
		height: 240px;
		width: 100%;
		object-fit: cover;
		object-position: top;
		border-radius: 2px;
		box-shadow: var(--shadow);
		transition:
			transform 0.2s,
			box-shadow 0.2s;
	}
	span {
		font: 14px/1.4 var(--reading);
		color: var(--muted);
	}
	.compact button {
		flex-direction: row;
		align-items: center;
		width: auto;
		max-width: 240px;
		padding: var(--s1) var(--s2) var(--s1) var(--s1);
	}
	.compact img {
		height: 40px;
		width: 30px;
	}
</style>
