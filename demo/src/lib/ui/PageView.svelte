<script lang="ts">
	/**
	 * The page, fit to its column, with one thin rectangle per finished block drawn over it as a stroke; the newest
	 * one pulses while reading goes on. While the vision encoder looks at the page a light band sweeps down it.
	 */
	import { boxToPixels, type Block } from '#lib/reader/answer.ts';

	let {
		src,
		width,
		height,
		blocks,
		scanning = false,
		newest,
		hovered = $bindable(),
		colour,
		onselect,
	}: {
		src: string;
		width: number;
		height: number;
		blocks: Block[];
		scanning?: boolean;
		newest?: number | undefined;
		hovered?: number | undefined;
		colour: (cls: string | null) => string;
		onselect: (index: number) => void;
	} = $props();
</script>

<div class="view">
	<div class="sheet" style="--ar: {width && height ? width / height : 0.7}">
		<img {src} alt="The page being read" />
		{#if scanning}<div class="sweep" aria-hidden="true"></div>{/if}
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
	.sheet {
		position: relative;
		width: min(100cqw, 100cqh * var(--ar));
		aspect-ratio: var(--ar);
		border-radius: var(--radius-sm);
		overflow: hidden;
		box-shadow: var(--shadow);
	}
	img,
	svg,
	.sweep {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		display: block;
	}
	.sweep {
		pointer-events: none;
		background: linear-gradient(
			180deg,
			transparent 0%,
			transparent 42%,
			color-mix(in srgb, var(--accent) 30%, transparent) 50%,
			transparent 58%,
			transparent 100%
		);
		background-size: 100% 260%;
		animation: sweep 3.5s ease-in-out infinite;
	}
	rect {
		fill: transparent;
		stroke: var(--c);
		stroke-width: 1.6;
		vector-effect: non-scaling-stroke;
		stroke-dasharray: 1;
		stroke-dashoffset: 0;
		cursor: pointer;
		animation: ink 0.45s ease-out both;
		transition: fill 0.15s;
	}
	rect.hovered {
		fill: color-mix(in srgb, var(--c) 14%, transparent);
		stroke-width: 2.4;
	}
	rect.newest {
		stroke-width: 2.4;
		animation:
			ink 0.45s ease-out both,
			pulse 1.4s ease-in-out 0.45s infinite;
	}
	@keyframes sweep {
		0% {
			background-position: 0 100%;
		}
		100% {
			background-position: 0 0%;
		}
	}
	@keyframes pulse {
		50% {
			stroke-opacity: 0.35;
		}
	}
	@keyframes ink {
		from {
			stroke-dashoffset: 1;
		}
	}
	@media (prefers-reduced-motion: reduce) {
		.sweep {
			display: none;
		}
	}
</style>
