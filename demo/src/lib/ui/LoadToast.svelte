<script lang="ts">
	/** The model's download and preparation, bottom left; a short "Ready" when it is done, then nothing. */
	import { num, t } from '#lib/i18n.svelte.ts';
	import type { WorkerState } from '#lib/reader/types.ts';
	import Icon from './Icon.svelte';

	let {
		state: worker,
		now,
		lifted = false,
	}: {
		state: WorkerState;
		now: number;
		/** A bar runs along the bottom of the window: sit above it. */
		lifted?: boolean;
	} = $props();

	let readyUntil = $state(0);
	let wasLoading = false;
	$effect(() => {
		const loading = worker.phase === 'loading';
		if (wasLoading && !loading && worker.phase !== 'error') readyUntil = Date.now() + 2500;
		wasLoading = loading;
	});

	const mb = (n: number) => num(Math.round(n / 1e6));
	const text = $derived.by(() => {
		if (worker.phase !== 'loading') return t('toast.ready');
		const b = worker.bytes;
		if (worker.step === 'download' && b && b.done < b.total)
			return b.fromDisk
				? t('toast.disk', { done: mb(b.done), total: mb(b.total) })
				: t('toast.net', { done: mb(b.done), total: mb(b.total), speed: Math.round(b.perSecond / 1e6) });
		const s = worker.since ? Math.round((now - worker.since) / 1000) : 0;
		return `${t('toast.seat')}${s >= 3 ? ` ${s} s` : ''}`;
	});
	const visible = $derived(worker.phase === 'loading' || now < readyUntil);
</script>

{#if visible}
	<div class="toast" class:lifted role="status" data-testid="load-toast">
		{#if worker.phase === 'loading'}
			<span class="spinner" aria-hidden="true"></span>
		{:else}
			<span class="tick"><Icon name="check" size={16} /></span>
		{/if}
		<div class="body">
			<small class="label">{t('toast.slip')}</small>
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
		left: var(--s5);
		bottom: var(--s5);
		z-index: 20;
		display: flex;
		align-items: center;
		gap: var(--s3);
		width: min(340px, calc(100vw - 2 * var(--s5)));
		padding: var(--s3) var(--s4);
		border: 1px solid var(--line);
		border-radius: var(--radius-sm);
		background: var(--surface);
		color: var(--ink);
		box-shadow: var(--shadow);
		font: 13px/1.4 var(--font);
		animation: rise 0.25s ease-out;
		transition: bottom 0.2s;
	}
	.toast.lifted {
		bottom: 76px;
	}
	.body {
		display: flex;
		flex-direction: column;
		gap: 4px;
		flex: 1;
		min-width: 0;
	}
	.body > span {
		font-variant-numeric: tabular-nums;
	}
	.bar {
		height: 3px;
		margin-top: 2px;
		border-radius: 2px;
		background: var(--surface-2);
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
		flex: none;
		width: 14px;
		height: 14px;
		border: 1.5px solid var(--line);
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
