<script lang="ts">
	/**
	 * The transcription on a plain surface: one paragraph a block, each tied to its rectangle on the page. While it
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
		hovered = $bindable(),
		colour,
		onselect,
	}: {
		blocks: Block[];
		/** The model is looking at the page: faint lines wait for the text. */
		waiting?: boolean;
		streaming?: boolean;
		/** No text yet and none being waited for: a short note where the text will appear. */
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

	/**
	 * A finished table block's LaTeX (`\begin{tabular}{cc} a & b\\ ... \end{tabular}`, as the model writes tables) as
	 * rows of cells, or null when the block holds no table. Shown as a table; the exports keep the model's own text.
	 */
	const tableRows = (text: string): string[][] | null => {
		if (!text.includes('\\begin{tabular}')) return null;
		const body = text
			.replace(/\\begin\{tabular\}\{[^}]*\}/g, '')
			.replace(/\\end\{tabular\}/g, '')
			.replace(/\\hline/g, '')
			.replace(/\\multicolumn\{\d+\}\{[^}]*\}\{([^}]*)\}/g, '$1')
			.replace(/\\linebreak\{\}/g, ' ');
		const rows = body
			.split('\\\\')
			.map((row) => row.split('&').map((cell) => cell.trim()))
			.filter((row) => row.some((cell) => cell !== ''));
		return rows.length > 0 ? rows : null;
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
				{:else if tableRows(block.text)}
					{@const rows = tableRows(block.text) ?? []}
					<div class="table-wrap">
						<table>
							<tbody>
								{#each rows as row, r (r)}
									<tr
										>{#each row as cell, c (c)}<td>{cell}</td>{/each}</tr
									>
								{/each}
							</tbody>
						</table>
					</div>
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
		flex: 1;
		min-height: 0;
		border: 1px solid var(--line);
		border-radius: var(--radius);
		background: var(--surface);
		color: var(--ink);
	}
	.scroll {
		height: 100%;
		overflow: auto;
		padding: var(--s5) var(--s5) var(--s4);
		scrollbar-width: thin;
		scrollbar-color: var(--line-strong) transparent;
	}
	section {
		margin: 0 calc(-1 * var(--s3)) var(--s3);
		padding: var(--s1) var(--s3) 6px;
		border-left: 2px solid transparent;
		border-radius: 0 4px 4px 0;
		transition:
			background 0.15s,
			border-color 0.15s;
		animation: appear 0.3s ease-out;
	}
	section:last-child {
		margin-bottom: 0;
	}
	section.hovered {
		background: color-mix(in srgb, var(--c) 6%, transparent);
		border-left-color: var(--c);
	}
	.tag {
		padding: 0;
		border: 0;
		background: none;
		color: var(--muted);
		font: 600 10.5px/1.6 var(--font);
		letter-spacing: 0.09em;
		text-transform: uppercase;
	}
	.tag:hover,
	section.hovered .tag {
		color: var(--c);
	}
	section.open .tag {
		color: var(--faint);
	}
	.table-wrap {
		overflow-x: auto;
	}
	table {
		border-collapse: collapse;
		font-family: var(--reading);
		font-size: 16px;
		line-height: 1.4;
	}
	td {
		padding: 3px 18px 3px 0;
		border-bottom: 1px solid var(--line);
		vertical-align: top;
	}
	tr:last-child td {
		border-bottom: 0;
	}
	p {
		margin: 2px 0 0;
		font: 17px/1.55 var(--reading);
		white-space: pre-line;
		overflow-wrap: anywhere;
	}
	.hint {
		margin: 0;
		font: 14px/1.5 var(--font);
		color: var(--faint);
	}
	.caret {
		display: inline-block;
		width: 1.5px;
		height: 1em;
		margin-left: 1px;
		vertical-align: text-bottom;
		background: var(--accent);
		animation: blink 1s steps(2) infinite;
	}
	.skeleton {
		display: flex;
		flex-direction: column;
		gap: 14px;
		padding-top: var(--s2);
	}
	.skeleton span {
		height: 9px;
		border-radius: 5px;
		background: linear-gradient(90deg, var(--surface-2) 0%, var(--line) 50%, var(--surface-2) 100%);
		background-size: 200% 100%;
		animation: shimmer 1.8s steps(54) infinite;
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
