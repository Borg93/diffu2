<script lang="ts">
	/** The empty state: one large target to drop a page on, or to click (or Enter) to choose one. */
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
	aria-label="Choose a page image"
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
	<span class="badge"><Icon name="upload" size={28} /></span>
	<strong>Drop a page image, or click to choose</strong>
	<span class="formats">JPEG, PNG or WebP · one page at a time</span>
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
		gap: var(--s2);
		height: 170px;
		flex: none;
		padding: var(--s4);
		border: 2px dashed var(--line);
		border-radius: var(--radius);
		background: var(--panel);
		color: var(--muted);
		text-align: center;
		cursor: pointer;
		transition:
			border-color 0.15s,
			background 0.15s;
	}
	.zone:hover,
	.zone.over {
		border-color: var(--accent);
		background: color-mix(in srgb, var(--accent) 6%, var(--panel));
	}
	.badge {
		display: grid;
		place-items: center;
		width: 52px;
		height: 52px;
		border-radius: 50%;
		background: var(--panel-2);
		color: var(--accent);
	}
	strong {
		color: var(--ink);
		font-size: 18px;
		font-weight: 600;
	}
	.formats {
		font-size: 13px;
	}
</style>
