<script lang="ts">
	/** The model's download and preparation, bottom right; a short "Ready" when it is done, then nothing. */
	import { num, t } from '#lib/i18n.svelte.ts';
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
	<div class="toast" role="status" data-testid="load-toast">
		{#if worker.phase === 'loading'}
			<span class="spinner" aria-hidden="true"></span>
		{:else}
			<span class="tick"><Icon name="check" size={16} /></span>
		{/if}
		<div class="body">
			<small>{t('toast.slip')}</small>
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
		max-width: min(360px, calc(100vw - 2 * var(--s5)));
		padding: var(--s3) var(--s4);
		border-radius: 3px;
		border-left: 4px solid var(--accent);
		background: linear-gradient(180deg, var(--paper), var(--paper-2));
		color: var(--paper-ink);
		box-shadow: var(--shadow);
		font: 14px/1.4 var(--type);
		transform: rotate(-0.6deg);
		animation: rise 0.3s ease-out;
	}
	small {
		color: var(--accent);
		font-size: 11px;
		letter-spacing: 0.12em;
		text-transform: uppercase;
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
		background: #d8cbb2;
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
		border: 2px solid #d8cbb2;
		border-top-color: var(--accent);
		border-radius: 50%;
		animation: spin 0.8s linear infinite;
	}
	.tick {
		color: #3f7f5a;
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
			transform: rotate(-0.6deg) translateY(10px);
		}
	}
</style>
