<script lang="ts">
	import '../app.css';
	import type { LayoutProps } from './$types';

	let { children }: LayoutProps = $props();
</script>

<svelte:head>
	<title>Handwriting reader · ONNX on WebGPU</title>
</svelte:head>

{@render children()}
