/**
 * A static host may open the site as `/index.html` instead of `/` (a Hugging Face static Space does, inside its
 * frame). That is the same page, not an unknown route. This is SvelteKit's `reroute` hook.
 */
export const reroute = ({ url }: { url: URL }): string | undefined => {
	if (url.pathname.endsWith('/index.html')) return url.pathname.slice(0, -'index.html'.length);
	return undefined;
};
