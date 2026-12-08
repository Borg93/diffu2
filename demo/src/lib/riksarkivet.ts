// Adapted from AI-Riksarkivet/ra-atr (frontend/src/lib/riksarkivet.ts), Apache-2.0.
/**
 * Open a page straight from Riksarkivet: a reference code goes through OAI-PMH to its IIIF manifest; an image id
 * (`R0001203`, `R0001203_00012`), a bildvisning link or a IIIF link names the manifest directly. The manifest lists
 * the volume's pages; the chosen one is fetched at about 2048 px on its long side, the size this reader reads at,
 * instead of the full scan.
 *
 * Both hosts are fetched from the browser. lbiiif sends CORS headers (checked 8 Dec 2026). The OAI-PMH host is
 * asked only for reference codes, always directly: whether it answers depends on the person's network. For the
 * image server, if a direct fetch fails, `scripts/serve.mjs`'s `/ra-proxy/<host>/<path>` is tried once.
 */

export const OAI_HOST = 'oai-pmh.riksarkivet.se';
export const IIIF_HOST = 'lbiiif.riksarkivet.se';
export const RA_HOSTS = [OAI_HOST, IIIF_HOST] as const;

/** The long side to ask the image server for: the reader's own default. */
export const PAGE_SIDE = 2048;

export interface VolumePage {
	/** 1-based, as in the image id's `_00012`. */
	number: number;
	label: string;
	width: number;
	height: number;
	/** The IIIF image service, e.g. `https://lbiiif.riksarkivet.se/arkis!R0001203_00012`. */
	base: string;
}

export interface Volume {
	manifestId: string;
	title: string;
	pages: VolumePage[];
	/** The page the input named, if it named one. */
	page?: number | undefined;
}

export type Stage = 'resolving' | 'manifest';

/** A host the browser could not reach (network, DNS or CORS: the browser does not say which). */
export class UnreachableError extends Error {
	constructor(readonly host: string) {
		super(`${host} could not be reached from this browser`);
	}
}

/** A manifest id and maybe a page, read from whatever the person pasted; undefined for a reference code. */
export function parseInput(input: string): { manifestId: string; page?: number } | undefined {
	const text = decodeURIComponent(input.trim());
	// R0001203, R0001203_00012, …/bildvisning/R0001203_00012, …/arkis!R0001203_00012/full/…, …/arkis!R0001203/manifest
	const match = text.match(/(?:^|bildvisning\/|arkis!)([A-Z]\d{5,})(?:_(\d{1,5}))?/i);
	if (!match) return undefined;
	const manifestId = match[1]!.toUpperCase();
	return match[2] ? { manifestId, page: Number(match[2]) } : { manifestId };
}

/** The address to fetch, through the local proxy when `proxy` is set. */
function viaProxy(url: string, proxy: boolean): string {
	if (!proxy) return url;
	const u = new URL(url);
	return `/ra-proxy/${u.host}${u.pathname}${u.search}`;
}

/** Fetch directly; if the browser refuses (CORS) or cannot reach the host, try the local proxy once. */
async function get(url: string, signal?: AbortSignal): Promise<Response> {
	let direct: unknown;
	try {
		const response = await fetch(url, { signal: signal ?? null });
		if (response.ok) return response;
		direct = new Error(`${new URL(url).host} answered ${response.status}`);
	} catch (error) {
		if (signal?.aborted) throw error;
		direct = error;
	}
	try {
		const response = await fetch(viaProxy(url, true), { signal: signal ?? null });
		if (response.ok) return response;
	} catch {
		// Report the direct failure: it says more.
	}
	throw direct instanceof Error ? direct : new Error(String(direct));
}

/** A reference code (e.g. `SE/RA/756/756.1/O/I/O 8`) to its IIIF manifest id, via OAI-PMH's EAD record. */
export async function resolveReference(code: string, signal?: AbortSignal): Promise<string> {
	const url = `https://${OAI_HOST}/OAI?verb=GetRecord&identifier=${encodeURIComponent(code)}&metadataPrefix=oai_ape_ead`;
	// Straight from the browser, no proxy: the person's own network decides whether this host is reachable.
	let response: Response;
	// A host that is not routable from here may never answer: give up after 20 s.
	const limit = AbortSignal.timeout(20000);
	try {
		response = await fetch(url, { signal: signal ? AbortSignal.any([signal, limit]) : limit });
	} catch (error) {
		if (signal?.aborted) throw error;
		throw new UnreachableError(OAI_HOST);
	}
	if (!response.ok) throw new Error(`${OAI_HOST} answered ${response.status}`);
	const xml = await response.text();
	const doc = new DOMParser().parseFromString(xml, 'text/xml');
	const error = doc.querySelector('error');
	if (error)
		throw new Error(`Riksarkivet: ${error.textContent || error.getAttribute('code') || 'unknown error'}`);
	for (const dao of doc.querySelectorAll('dao')) {
		const href =
			dao.getAttribute('xlink:href') ?? dao.getAttributeNS('http://www.w3.org/1999/xlink', 'href') ?? '';
		const found = parseInput(href);
		if (found) return found.manifestId;
	}
	throw new Error('No digitised images were found for this reference code.');
}

interface Canvas {
	label?: Record<string, string[]>;
	width?: number;
	height?: number;
	items?: { items?: { body?: { id?: string } }[] }[];
}

/** The volume's pages, in order, from its IIIF Presentation 3 manifest. */
export async function loadManifest(manifestId: string, signal?: AbortSignal): Promise<Volume> {
	const manifest = (await (
		await get(`https://${IIIF_HOST}/arkis!${manifestId}/manifest`, signal)
	).json()) as {
		label?: Record<string, string[]>;
		items?: Canvas[];
	};
	const pages = (manifest.items ?? []).flatMap((canvas, i): VolumePage[] => {
		const image = canvas.items?.[0]?.items?.[0]?.body?.id ?? '';
		const base = image.replace(/\/full\/.*$/, '') || `https://${IIIF_HOST}/arkis!${manifestId}_${pad(i + 1)}`;
		const number = Number(base.match(/_(\d+)$/)?.[1] ?? i + 1);
		const label = canvas.label?.sv?.[0] ?? canvas.label?.en?.[0] ?? `${number}`;
		return [{ number, label, width: canvas.width ?? 0, height: canvas.height ?? 0, base }];
	});
	if (!pages.length) throw new Error('This volume has no pages.');
	const title = manifest.label?.sv?.[0] ?? manifest.label?.en?.[0] ?? manifestId;
	return { manifestId, title, pages };
}

/** Whatever was pasted, to a volume and maybe a page. */
export async function resolveVolume(
	input: string,
	onStage: (stage: Stage) => void,
	signal?: AbortSignal,
): Promise<Volume> {
	let parsed = parseInput(input);
	if (!parsed) {
		onStage('resolving');
		parsed = { manifestId: await resolveReference(input.trim(), signal) };
	}
	onStage('manifest');
	const volume = await loadManifest(parsed.manifestId, signal);
	return { ...volume, page: parsed.page };
}

const pad = (n: number) => String(n).padStart(5, '0');

/** A thumbnail of about `side` px on its long side. */
export const thumbnailUrl = (page: VolumePage, side = 240) =>
	`${page.base}/full/!${side},${side}/0/default.jpg`;

/** The page at about PAGE_SIDE on its long side (never larger than the scan). */
export function pageUrl(page: VolumePage, side = PAGE_SIDE): string {
	const long = Math.max(page.width, page.height);
	return long && long <= side
		? `${page.base}/full/max/0/default.jpg`
		: `${page.base}/full/!${side},${side}/0/default.jpg`;
}

/** The chosen page as a File, ready for the reader. */
export async function fetchPage(volume: Volume, page: VolumePage, signal?: AbortSignal): Promise<File> {
	const response = await get(pageUrl(page), signal);
	const type = response.headers.get('content-type') ?? 'image/jpeg';
	if (!type.startsWith('image/')) throw new Error(`Riksarkivet sent ${type}, not an image.`);
	return new File([await response.blob()], `${volume.manifestId}_${pad(page.number)}.jpg`, { type });
}
