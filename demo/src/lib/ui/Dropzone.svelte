<script lang="ts">
	/** The empty state: one large target to drop a page on, or to click (or Enter) to choose one. */
	import { t } from '#lib/i18n.svelte.ts';
	import Icon from './Icon.svelte';

	let { onfile }: { onfile: (file: File) => void } = $props();
	let input: HTMLInputElement | undefined = $state();
	let over = $state(false);

	function take(file: File | undefined) {
		if (file && file.type.startsWith('image/')) onfile(file);
	}
</script>

<div
	class="zone"
	class:over
	role="button"
	tabindex="0"
	aria-label={t('drop.label')}
	onclick={() => input?.click()}
	onkeydown={(e) => {
		if (e.key === 'Enter' || e.key === ' ') {
			e.preventDefault();
			input?.click();
		}
	}}
	ondragover={(e) => {
		e.preventDefault();
		over = true;
	}}
	ondragleave={() => (over = false)}
	ondrop={(e) => {
		e.preventDefault();
		over = false;
		take(e.dataTransfer?.files[0]);
	}}
>
	<span class="badge"><Icon name="upload" size={22} /></span>
	<strong>{t('drop.title')}</strong>
	<span class="formats">{t('drop.formats')}</span>
	<input
		bind:this={input}
		type="file"
		accept="image/*"
		data-testid="file"
		hidden
		onchange={(e) => {
			take(e.currentTarget.files?.[0]);
			e.currentTarget.value = '';
		}}
	/>
</div>

<style>
	.zone {
		display: flex;
		flex-direction: column;
		align-items: center;
		justify-content: center;
		gap: 6px;
		min-height: 190px;
		padding: var(--s5);
		border: 1px solid var(--line-strong);
		border-radius: var(--radius);
		background: var(--surface);
		color: var(--muted);
		text-align: center;
		cursor: pointer;
		box-shadow: var(--shadow-sm);
		transition:
			border-color 0.15s,
			background 0.15s;
	}
	.zone:hover,
	.zone.over {
		border-color: var(--accent);
		background: color-mix(in srgb, var(--accent) 3%, var(--surface));
	}
	.badge {
		display: grid;
		place-items: center;
		width: 48px;
		height: 48px;
		margin-bottom: var(--s2);
		border-radius: 50%;
		background: var(--accent-soft);
		color: var(--accent);
	}
	strong {
		color: var(--ink);
		font-size: 17px;
		font-weight: 600;
	}
	.formats {
		font-size: 13px;
	}
</style>
