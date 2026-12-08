<script lang="ts">
	/** The model's download and preparation, bottom right; a short "Ready" when it is done, then nothing. */
	import type { WorkerState } from '#lib/reader/types.ts';
	import Icon from './Icon.svelte';

	let { state: worker, now }: { state: WorkerState; now: number } = $props();

	let readyUntil = $state(0);
	let wasLoading = false;
	$effect(() => {
		const loading = worker.phase === 'loading';
		if (wasLoading && !loading && worker.phase !== 'error') readyUntil = Date.now() + 2500;
		wasLoading = loading;
	});

	const mb = (n: number) => Math.round(n / 1e6).toLocaleString('en');
	const text = $derived.by(() => {
		if (worker.phase !== 'loading') return 'Model ready';
		const b = worker.bytes;
		if (worker.step === 'download' && b && b.done < b.total)
			return b.fromDisk
				? `Loading the model from this browser · ${mb(b.done)} of ${mb(b.total)} MB`
				: `Downloading the model · ${mb(b.done)} of ${mb(b.total)} MB · ${(b.perSecond / 1e6).toFixed(0)} MB/s`;
		const t = worker.since ? Math.round((now - worker.since) / 1000) : 0;
		return `Preparing the model…${t >= 3 ? ` ${t} s` : ''}`;
	});
	const visible = $derived(worker.phase === 'loading' || now < readyUntil);
</script>

{#if visible}
	<div class="toast" role="status" data-testid="load-toast">
		{#if worker.phase === 'loading'}
			<span class="spinner" aria-hidden="true"></span>
		{:else}
			<span class="tick"><Icon name="check" size={16} /></span>
		{/if}
		<div class="body">
			<span>{text}</span>
			{#if worker.phase === 'loading'}
				<div class="bar" class:indeterminate={worker.step !== 'download' || worker.progress == null}>
					<i style="width: {worker.step === 'download' ? (worker.progress ?? 0) : 100}%"></i>
				</div>
			{/if}
		</div>
	</div>
{/if}

<style>
	.toast {
		position: fixed;
		right: var(--s5);
		bottom: var(--s5);
		z-index: 20;
		display: flex;
		align-items: center;
		gap: var(--s3);
		min-width: 340px;
		max-width: min(460px, calc(100vw - 2 * var(--s5)));
		padding: var(--s3) var(--s4);
		border: 1px solid var(--line);
		border-radius: var(--radius);
		background: var(--panel-2);
		box-shadow: var(--shadow);
		font-size: 14px;
		animation: rise 0.3s ease-out;
	}
	.body {
		display: flex;
		flex-direction: column;
		gap: var(--s2);
		flex: 1;
	}
	.bar {
		height: 4px;
		border-radius: 2px;
		background: var(--line);
		overflow: hidden;
	}
	.bar i {
		display: block;
		height: 100%;
		background: var(--accent);
		transition: width 0.2s;
	}
	.bar.indeterminate i {
		width: 35% !important;
		animation: slide 1.2s ease-in-out infinite;
	}
	.spinner {
		width: 16px;
		height: 16px;
		border: 2px solid var(--line);
		border-top-color: var(--accent);
		border-radius: 50%;
		animation: spin 0.8s linear infinite;
	}
	.tick {
		color: var(--ok);
		display: grid;
	}
	@keyframes spin {
		to {
			transform: rotate(360deg);
		}
	}
	@keyframes slide {
		from {
			transform: translateX(-100%);
		}
		to {
			transform: translateX(300%);
		}
	}
	@keyframes rise {
		from {
			opacity: 0;
			transform: translateY(8px);
		}
	}
</style>
