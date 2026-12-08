<script lang="ts">
	/**
	 * The transcription on a sheet of paper: one paragraph a block, each tied to its rectangle on the page. While it
	 * is written the newest word is deciphered in place and a caret follows; a block that has just finished settles
	 * from look-alike letters to its text in one short pass; the sheet scrolls along.
	 */
	import { t } from '#lib/i18n.svelte.ts';
	import type { Block } from '#lib/reader/answer.ts';
	import Decipher from './Decipher.svelte';

	let {
		blocks,
		waiting = false,
		streaming = false,
		placeholder = false,
		stamp,
		hovered = $bindable(),
		colour,
		onselect,
	}: {
		blocks: Block[];
		/** The model is looking at the page: faint lines wait for the text. */
		waiting?: boolean;
		streaming?: boolean;
		/** No page yet: a short note where the text will appear. */
		placeholder?: boolean;
		/** "Transcribed · 14 s" once done. */
		stamp?: string | undefined;
		hovered?: number | undefined;
		colour: (cls: string | null) => string;
		onselect: (index: number) => void;
	} = $props();

	let scroller: HTMLElement | undefined = $state();

	/** A block's text split before its last word, so that only that word is deciphered. */
	const split = (text: string) => {
		const at = text.search(/\S+\s*$/);
		return at < 0
			? { head: text, tail: '', count: 0 }
			: { head: text.slice(0, at), tail: text.slice(at), count: text.slice(0, at).split(/\s+/).length };
	};

	// Back to the top once the page is read.
	let wasStreaming = false;
	$effect(() => {
		if (wasStreaming && !streaming) scroller?.scrollTo({ top: 0, behavior: 'smooth' });
		wasStreaming = streaming;
	});
	// Follow the writing: keep the newest text in view while it streams.
	$effect(() => {
		void blocks.at(-1)?.text.length;
		if (streaming && scroller) scroller.scrollTo({ top: scroller.scrollHeight, behavior: 'smooth' });
	});
</script>

<div class="paper" data-testid="answer">
	<div class="scroll" bind:this={scroller}>
		{#if stamp}<div class="stamp" data-testid="stamp">{stamp}</div>{/if}
		{#if placeholder}<p class="hint">{t('text.hint')}</p>{/if}
		{#each blocks as block, i (i)}
			{@const live = streaming && i === blocks.length - 1 && !block.box}
			<section
				role="group"
				aria-label={t('text.block', { n: i + 1 })}
				data-block={i}
				class:hovered={hovered === i}
				class:open={!block.box}
				style="--c: {colour(block.cls)}"
				onmouseenter={() => (hovered = i)}
				onmouseleave={() => (hovered = undefined)}
			>
				<button class="tag" onclick={() => onselect(i)} aria-label={t('text.show', { n: i + 1 })}>
					{block.cls ?? t('text.deciphering')}
				</button>
				{#if live}
					{@const parts = split(block.text)}
					<p>
						{parts.head}{#key parts.count}<Decipher word={parts.tail} />{/key}<span
							class="caret"
							aria-hidden="true"
						></span>
					</p>
				{:else if streaming}
					<!-- Finished during this read: settles once from look-alike letters to its text. -->
					<p><Decipher word={block.text} /></p>
				{:else}
					<p>{block.text}</p>
				{/if}
			</section>
		{:else}
			{#if waiting}
				<div class="skeleton" aria-label={t('text.waiting')}>
					{#each [92, 78, 85, 64, 88, 72, 50] as w, i (i)}<span style="width: {w}%"></span>{/each}
				</div>
			{/if}
		{/each}
	</div>
</div>

<style>
	.paper {
		position: relative;
		flex: 1;
		min-height: 0;
		border-radius: 3px;
		background:
			radial-gradient(ellipse 120% 60% at 50% 0%, rgb(255 250 235 / 0.6), transparent 70%),
			linear-gradient(180deg, var(--paper), var(--paper-2));
		color: var(--paper-ink);
		box-shadow:
			0 1px 0 rgb(0 0 0 / 0.3),
			var(--shadow);
	}
	/* The bottom edge fades, so that text never looks cut off mid-line. */
	.paper::after {
		content: '';
		position: absolute;
		left: 0;
		right: 0;
		bottom: 0;
		height: 36px;
		border-radius: 0 0 3px 3px;
		background: linear-gradient(180deg, transparent, var(--paper-2));
		pointer-events: none;
	}
	.scroll {
		height: 100%;
		overflow: auto;
		padding: var(--s5) var(--s6) var(--s6);
	}
	section {
		position: relative;
		margin: 0 calc(-1 * var(--s3)) var(--s4);
		padding: var(--s2) var(--s3);
		border-left: 2px solid transparent;
		border-radius: 2px;
		transition:
			background 0.15s,
			border-color 0.15s;
		animation: appear 0.4s ease-out;
	}
	section.hovered {
		background: color-mix(in srgb, var(--c) 9%, transparent);
		border-left-color: var(--c);
	}
	.tag {
		padding: 0;
		border: 0;
		background: none;
		color: var(--c);
		font: 600 11px/1.4 var(--type);
		letter-spacing: 0.12em;
		text-transform: uppercase;
	}
	section.open .tag {
		color: var(--paper-faint);
	}
	p {
		margin: var(--s1) 0 0;
		font: 17px/1.75 var(--reading);
		white-space: pre-line;
		overflow-wrap: anywhere;
	}
	.hint {
		margin: 0;
		font: italic 16px/1.6 var(--reading);
		color: var(--paper-faint);
	}
	.caret {
		display: inline-block;
		width: 2px;
		height: 1.05em;
		margin-left: 1px;
		vertical-align: text-bottom;
		background: var(--accent);
		animation: blink 1s steps(2) infinite;
	}
	.stamp {
		float: right;
		margin: -4px -8px var(--s3) var(--s4);
		padding: 4px 10px;
		border: 2px solid var(--accent);
		border-radius: 4px;
		color: var(--accent);
		font: 700 13px/1.3 var(--type);
		letter-spacing: 0.08em;
		text-transform: uppercase;
		transform: rotate(-4deg);
		opacity: 0.85;
		animation: stamp 0.35s cubic-bezier(0.2, 1.6, 0.4, 1);
	}
	.skeleton {
		display: flex;
		flex-direction: column;
		gap: 16px;
		padding-top: var(--s2);
	}
	.skeleton span {
		height: 11px;
		border-radius: 6px;
		background: linear-gradient(90deg, #e2d6bf 0%, #d4c5aa 50%, #e2d6bf 100%);
		background-size: 200% 100%;
		animation: shimmer 1.6s steps(48) infinite;
	}
	@keyframes shimmer {
		from {
			background-position: 100% 0;
		}
		to {
			background-position: -100% 0;
		}
	}
	@keyframes blink {
		50% {
			opacity: 0;
		}
	}
	@keyframes appear {
		from {
			opacity: 0;
		}
	}
	@keyframes stamp {
		from {
			opacity: 0;
			transform: rotate(-4deg) scale(1.6);
		}
	}
</style>
