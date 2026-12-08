<script lang="ts">
	/**
	 * The newest word, deciphered: it shows two near-letterforms for 50 ms each, then itself (150 ms at most; the
	 * real text is never delayed beyond that, and with reduced motion it shows at once).
	 */
	import { onMount } from 'svelte';

	let { word }: { word: string } = $props();

	const LOOKALIKES: Record<string, string> = {
		a: 'oaœ',
		e: 'ceo',
		i: 'lıj',
		l: 'ıft',
		n: 'uvm',
		m: 'nwrn',
		u: 'nvü',
		r: 'vſn',
		s: 'ſʃz',
		t: 'flk',
		h: 'bkl',
		o: 'aeö',
		d: 'clb',
		c: 'eo',
		f: 'ſt',
		g: 'qy',
		å: 'aä',
		ä: 'aå',
		ö: 'oø',
	};
	const blur = (text: string, round: number) =>
		[...text]
			.map((ch, i) => {
				const lower = ch.toLowerCase();
				const options = LOOKALIKES[lower];
				if (!options || (i + round) % 2) return ch;
				const swap = options[(i + round) % options.length]!;
				return ch === lower ? swap : swap.toUpperCase();
			})
			.join('');

	/** 0 and 1: near-letterforms; 2: the word itself. */
	let phase = $state(2);
	onMount(() => {
		if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
		phase = 0;
		const a = setTimeout(() => (phase = 1), 50);
		const b = setTimeout(() => (phase = 2), 110);
		return () => {
			clearTimeout(a);
			clearTimeout(b);
		};
	});
</script>

<span class:settling={phase < 2}>{phase < 2 ? blur(word, phase) : word}</span>

<style>
	.settling {
		opacity: 0.75;
	}
</style>
