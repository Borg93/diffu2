<script lang="ts" module>
	export type ExportKind = 'txt' | 'json' | 'alto' | 'page';
</script>

<script lang="ts">
	/** One "Export" button that opens upwards into the four downloads; Escape or a click elsewhere closes it. */
	import { t } from '#lib/i18n.svelte.ts';
	import Icon from './Icon.svelte';

	let { onsave }: { onsave: (kind: ExportKind) => void } = $props();

	let open = $state(false);
	let root: HTMLElement | undefined = $state();

	const items = $derived<{ kind: ExportKind; name: string; note: string }[]>([
		{ kind: 'txt', name: t('export.txt'), note: t('export.txtNote') },
		{ kind: 'json', name: 'JSON', note: t('done.json') },
		{ kind: 'alto', name: t('export.alto'), note: t('export.xmlNote') },
		{ kind: 'page', name: t('export.page'), note: t('export.xmlNote') },
	]);

	function choose(kind: ExportKind) {
		open = false;
		onsave(kind);
	}
</script>

<svelte:window
	onclick={(e) => {
		if (open && root && !root.contains(e.target as Node)) open = false;
	}}
	onkeydown={(e) => {
		if (open && e.key === 'Escape') open = false;
	}}
/>

<div class="export" bind:this={root}>
	<button
		class="btn"
		aria-haspopup="menu"
		aria-expanded={open}
		onclick={() => (open = !open)}
		data-testid="export"
	>
		<Icon name="download" size={16} />
		{t('export.menu')}
		<span class="chevron" class:open><Icon name="chevron" size={14} /></span>
	</button>
	{#if open}
		<div class="menu" role="menu" aria-label={t('export.title')}>
			<p class="label">{t('export.title')}</p>
			{#each items as item (item.kind)}
				<button role="menuitem" onclick={() => choose(item.kind)} data-testid="save-{item.kind}">
					<span class="name">{item.name}</span>
					<span class="note">{item.note}</span>
				</button>
			{/each}
		</div>
	{/if}
</div>

<style>
	.export {
		position: relative;
	}
	.chevron {
		display: grid;
		margin-right: -4px;
		color: var(--muted);
		transition: transform 0.15s;
	}
	.chevron.open {
		transform: rotate(180deg);
	}
	.menu {
		position: absolute;
		right: 0;
		bottom: calc(100% + 6px);
		z-index: 25;
		display: flex;
		flex-direction: column;
		min-width: 230px;
		padding: var(--s1);
		border: 1px solid var(--line);
		border-radius: var(--radius-sm);
		background: var(--surface);
		box-shadow: var(--shadow);
		animation: pop 0.12s ease-out;
	}
	.label {
		padding: 6px 10px 4px;
	}
	.menu button {
		display: flex;
		align-items: baseline;
		justify-content: space-between;
		gap: var(--s3);
		padding: 8px 10px;
		border: 0;
		border-radius: 4px;
		background: none;
		text-align: left;
		font-size: 14px;
	}
	.menu button:hover,
	.menu button:focus-visible {
		background: var(--accent-soft);
	}
	.name {
		font-weight: 500;
	}
	.note {
		color: var(--muted);
		font-size: 12px;
	}
	@keyframes pop {
		from {
			opacity: 0;
			transform: translateY(4px);
		}
	}
</style>
