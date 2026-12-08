<script lang="ts">
	/**
	 * The page on the desk under a warm lamp, fit to its column. Every motion follows what the reader really does:
	 * - `dimmed`: the model is still loading; the page lies still and a little dark.
	 * - `scanning`: the vision encoder runs; a lamp band sweeps down and faint glyph-like strokes shimmer over the
	 *   page's line areas (found from the image's own row darkness, not from the model).
	 * - while tokens come, a loupe follows the block being read (`focus`) and each finished block is drawn as an
	 *   ink stroke; the newest one breathes.
	 * Motion is stepped to at most 30 changes a second, and none plays with reduced motion.
	 */
	import { t } from '#lib/i18n.svelte.ts';
	import { boxToPixels, type Block } from '#lib/reader/answer.ts';

	let {
		src,
		width,
		height,
		blocks,
		dimmed = false,
		scanning = false,
		focus,
		newest,
		hovered = $bindable(),
		colour,
		onselect,
	}: {
		src: string;
		width: number;
		height: number;
		blocks: Block[];
		dimmed?: boolean;
		scanning?: boolean;
		/** Where the loupe rests, as fractions of the page; none: no loupe. */
		focus?: { x: number; y: number } | undefined;
		newest?: number | undefined;
		hovered?: number | undefined;
		colour: (cls: string | null) => string;
		onselect: (index: number) => void;
	} = $props();

	const LENS = 150;
	const ZOOM = 1.8;

	let sheetWidth = $state(0);
	let sheetHeight = $state(0);
	let viewWidth = $state(0);
	let viewHeight = $state(0);
	/** Bands of the page that hold writing: [top, bottom] as fractions, from the image's row darkness. */
	let bands = $state<[number, number][]>([]);

	/** Rows darker than most of the page are writing; runs of them make the bands. */
	function findBands(img: HTMLImageElement) {
		const rows = 160;
		const cols = Math.max(1, Math.round((rows * img.naturalWidth) / Math.max(1, img.naturalHeight)));
		const canvas = document.createElement('canvas');
		canvas.width = cols;
		canvas.height = rows;
		const context = canvas.getContext('2d', { willReadFrequently: true });
		if (!context) return;
		context.drawImage(img, 0, 0, cols, rows);
		const { data } = context.getImageData(0, 0, cols, rows);
		const ink: number[] = [];
		for (let y = 0; y < rows; y++) {
			// Dark-pixel share of the middle 80 % of the row (the margins hold the binding and the edge).
			let dark = 0;
			const from = Math.floor(cols * 0.1);
			const to = Math.ceil(cols * 0.9);
			for (let x = from; x < to; x++) {
				const at = 4 * (y * cols + x);
				const grey = 0.3 * data[at]! + 0.59 * data[at + 1]! + 0.11 * data[at + 2]!;
				dark += grey;
			}
			ink.push(-dark / Math.max(1, to - from));
		}
		const sorted = [...ink].sort((a, b) => a - b);
		const threshold = sorted[Math.floor(rows * 0.55)]!;
		const found: [number, number][] = [];
		let open = -1;
		for (let y = 0; y <= rows; y++) {
			const on = y < rows && ink[y]! > threshold && y > rows * 0.03 && y < rows * 0.97;
			if (on && open < 0) open = y;
			if (!on && open >= 0) {
				if (y - open >= 1) found.push([open / rows, y / rows]);
				open = -1;
			}
		}
		bands = found.slice(0, 40);
	}

	const loupe = $derived.by(() => {
		if (!focus || !sheetWidth || !sheetHeight) return undefined;
		const half = LENS / 2;
		// The lens may hang over the page's edge but stays whole inside the column (the page is centred in it).
		const offset = Math.max(0, (viewWidth - sheetWidth) / 2);
		const margin = 4;
		const x = Math.min(
			viewWidth - offset - half - margin,
			Math.max(half + margin - offset, focus.x * sheetWidth),
		);
		const y = Math.min(
			Math.max(viewHeight, sheetHeight) - half - margin,
			Math.max(half + margin, focus.y * sheetHeight),
		);
		return { left: x - half, top: y - half, bgX: half - x * ZOOM, bgY: half - y * ZOOM };
	});
</script>

<div class="view" bind:clientWidth={viewWidth} bind:clientHeight={viewHeight}>
	<div
		class="frame"
		style="--ar: {width && height ? width / height : 0.7}"
		bind:clientWidth={sheetWidth}
		bind:clientHeight={sheetHeight}
	>
		<div class="sheet" class:dimmed>
			<img {src} alt={t('page.alt')} onload={(e) => findBands(e.currentTarget as HTMLImageElement)} />
			<div class="lamp" aria-hidden="true"></div>
			{#if scanning}
				<div class="glyphs" aria-hidden="true">
					{#each bands as [top, bottom], i (i)}
						<span
							style="top: {top * 100}%; height: {Math.max(
								0.8,
								(bottom - top) * 100,
							)}%; background-position: {(i * 37) % 91}px 0; animation-delay: -{(i * 0.37) % 2}s"
						></span>
					{/each}
				</div>
				<div class="sweep" aria-hidden="true"></div>
			{/if}
			{#if width && height}
				<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none" data-testid="boxes">
					{#each blocks as block, i (i)}
						{#if block.box}
							{@const [x1, y1, x2, y2] = boxToPixels(block.box, width, height)}
							<rect
								data-box={i}
								pathLength="1"
								class:newest={newest === i}
								class:hovered={hovered === i}
								x={x1}
								y={y1}
								width={Math.max(1, x2 - x1)}
								height={Math.max(1, y2 - y1)}
								style="--c: {colour(block.cls)}"
								role="button"
								tabindex="-1"
								aria-label="Block {i + 1}: {block.cls}"
								onclick={() => onselect(i)}
								onkeydown={(e) => e.key === 'Enter' && onselect(i)}
								onmouseenter={() => (hovered = i)}
								onmouseleave={() => (hovered = undefined)}
							/>
						{/if}
					{/each}
				</svg>
			{/if}
		</div>
		{#if loupe}
			<div
				class="loupe"
				aria-hidden="true"
				data-testid="loupe"
				style="width: {LENS}px; height: {LENS}px; transform: translate({loupe.left}px, {loupe.top}px); background-image: url({JSON.stringify(
					src,
				)}); background-size: {ZOOM * sheetWidth}px {ZOOM *
					sheetHeight}px; background-position: {loupe.bgX}px {loupe.bgY}px"
			></div>
		{/if}
	</div>
</div>

<style>
	.view {
		container-type: size;
		flex: 1;
		min-height: 0;
		display: flex;
		justify-content: center;
		align-items: flex-start;
	}
	.frame {
		position: relative;
		width: min(100cqw, 100cqh * var(--ar));
		aspect-ratio: var(--ar);
	}
	.sheet {
		position: absolute;
		inset: 0;
		border-radius: 2px;
		overflow: hidden;
		box-shadow:
			0 0 0 1px rgb(0 0 0 / 0.4),
			0 18px 50px rgb(0 0 0 / 0.65);
	}
	img,
	svg,
	.lamp,
	.sweep,
	.glyphs {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		display: block;
	}
	img {
		transition: filter 0.6s;
	}
	.dimmed img {
		filter: brightness(0.62) saturate(0.7);
	}
	/* The lamp: warm light on the top middle, the corners falling into shadow. */
	.lamp {
		pointer-events: none;
		background:
			radial-gradient(ellipse 80% 60% at 50% 25%, rgb(255 205 130 / 0.16), transparent 70%),
			radial-gradient(ellipse 110% 90% at 50% 45%, transparent 60%, rgb(20 10 0 / 0.35) 100%);
		mix-blend-mode: multiply;
	}
	.sweep {
		pointer-events: none;
		background: linear-gradient(
			180deg,
			transparent 0%,
			transparent 40%,
			rgb(255 214 150 / 0.4) 50%,
			transparent 60%,
			transparent 100%
		);
		background-size: 100% 260%;
		mix-blend-mode: screen;
		/* 105 steps in 3.5 s: 30 changes a second. */
		animation: sweep 3.5s steps(105) infinite;
	}
	.glyphs {
		pointer-events: none;
	}
	/* Glyph-like marks: slanted minims and loops in faint ink, drawn by gradients (no font needed). */
	.glyphs span {
		position: absolute;
		left: 9%;
		right: 9%;
		background:
			repeating-linear-gradient(
				104deg,
				transparent 0 5px,
				rgb(120 60 20 / 0.55) 5px 6.5px,
				transparent 6.5px 9px,
				rgb(120 60 20 / 0.4) 9px 10px,
				transparent 10px 17px,
				rgb(120 60 20 / 0.5) 17px 18.5px,
				transparent 18.5px 31px
			),
			linear-gradient(180deg, transparent 30%, rgb(255 214 150 / 0.35) 50%, transparent 70%);
		opacity: 0;
		animation: glimmer 2s steps(12) infinite;
	}
	rect {
		fill: transparent;
		stroke: var(--c);
		stroke-width: 2;
		stroke-linecap: round;
		vector-effect: non-scaling-stroke;
		stroke-dasharray: 1;
		stroke-dashoffset: 0;
		cursor: pointer;
		/* An ink stroke: drawn once, around the block, in 15 steps. */
		animation: ink 0.5s steps(15) both;
		transition: fill 0.15s;
	}
	rect.hovered {
		fill: color-mix(in srgb, var(--c) 14%, transparent);
		stroke-width: 2.8;
	}
	rect.newest {
		stroke-width: 2.8;
		animation:
			ink 0.5s steps(15) both,
			pulse 1.4s steps(28) 0.5s infinite;
	}
	.loupe {
		box-sizing: border-box;
		position: absolute;
		left: 0;
		top: 0;
		border-radius: 50%;
		border: 3px solid #3a2a1c;
		background-repeat: no-repeat;
		box-shadow:
			0 0 0 1px rgb(255 230 190 / 0.5),
			0 10px 28px rgb(0 0 0 / 0.55),
			inset 0 0 18px rgb(255 214 150 / 0.35);
		pointer-events: none;
		/* At most 30 changes a second: 21 steps over 0.7 s. */
		transition:
			transform 0.7s steps(21),
			background-position 0.7s steps(21);
	}
	@keyframes sweep {
		0% {
			background-position: 0 100%;
		}
		100% {
			background-position: 0 0%;
		}
	}
	@keyframes glimmer {
		0%,
		100% {
			opacity: 0;
		}
		50% {
			opacity: 0.28;
		}
	}
	@keyframes pulse {
		50% {
			stroke-opacity: 0.4;
		}
	}
	@keyframes ink {
		from {
			stroke-dashoffset: 1;
		}
	}
	@media (prefers-reduced-motion: reduce) {
		.sweep,
		.glyphs {
			display: none;
		}
		rect,
		rect.newest {
			animation: none;
		}
		.loupe {
			transition: none;
		}
	}
</style>
