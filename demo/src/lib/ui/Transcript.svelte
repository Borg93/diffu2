<script lang="ts">
	/**
	 * The transcription: one paragraph a block, each tied to its rectangle on the page. While it
	 * is written the newest word is deciphered in place and a caret follows; the sheet scrolls along.
	 */
	import type { Block } from '#lib/reader/answer.ts';
	import Decipher from './Decipher.svelte';

	let {
		blocks,
		waiting = false,
		streaming = false,
		placeholder = false,
		hovered = $bindable(),
		colour,
		onselect,
	}: {
		blocks: Block[];
		waiting?: boolean;
		streaming?: boolean;
		/** No page yet: a short note where the text will appear. */
		placeholder?: boolean;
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
		{#if placeholder}<p class="hint">The transcription appears here as the page is read.</p>{/if}
		{#each blocks as block, i (i)}
			{@const live = streaming && i === blocks.length - 1}
			<section
				role="group"
				aria-label="Block {i + 1}"
				data-block={i}
				class:hovered={hovered === i}
				class:open={!block.box}
				style="--c: {colour(block.cls)}"
				onmouseenter={() => (hovered = i)}
				onmouseleave={() => (hovered = undefined)}
			>
				<button class="tag" onclick={() => onselect(i)} aria-label="Show block {i + 1} on the page">
					{block.cls ?? 'reading'}
				</button>
				{#if live}
					{@const parts = split(block.text)}
					<p>
						{parts.head}{#key parts.count}<Decipher word={parts.tail} />{/key}<span
							class="caret"
							aria-hidden="true"
						></span>
					</p>
				{:else}
					<p>{block.text}</p>
				{/if}
			</section>
		{:else}
			{#if waiting}
				<div class="skeleton" aria-label="Waiting for the text">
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
		border: 1px solid var(--line);
		border-radius: var(--radius);
		background: var(--panel);
	}
	/* The bottom edge fades, so that text never looks cut off mid-line. */
	.paper::after {
		content: '';
		position: absolute;
		left: 1px;
		right: 1px;
		bottom: 1px;
		height: 36px;
		border-radius: 0 0 var(--radius) var(--radius);
		background: linear-gradient(180deg, transparent, var(--panel));
		pointer-events: none;
	}
	.scroll {
		height: 100%;
		overflow: auto;
		padding: var(--s4) var(--s5) var(--s6);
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
		font: 600 11px/1.4 var(--font);
		letter-spacing: 0.08em;
		text-transform: uppercase;
	}
	section.open .tag {
		color: var(--faint);
	}
	p {
		margin: var(--s1) 0 0;
		font: 17px/1.75 var(--reading);
		white-space: pre-line;
		overflow-wrap: anywhere;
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
	.hint {
		margin: 0;
		font: 15px/1.5 var(--font);
		color: var(--faint);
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
		background: linear-gradient(90deg, var(--panel-2) 0%, var(--line) 50%, var(--panel-2) 100%);
		background-size: 200% 100%;
		animation: shimmer 1.6s linear infinite;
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
</style>
