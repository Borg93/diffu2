// Adapted from AI-Riksarkivet/ra-atr (frontend/src/lib/i18n.svelte.ts), Apache-2.0.
/**
 * Swedish and English for the interface: `t('key', { n: 3 })` looks a key up in the current language and fills
 * `{n}`-style holes. Swedish when the browser asks for it, English otherwise; a choice made with the switch is kept
 * in localStorage. Technical text (the Details drawer's numbers, the runtime log, error messages from the runtime)
 * stays as it comes.
 */

export type Locale = 'en' | 'sv';

const STORAGE_KEY = 'htr-locale';

const strings = {
	'app.title': { en: 'Handwriting reader', sv: 'Handskriftsläsaren' },
	'app.lead': {
		en: 'Reads a handwritten page in your browser, on your GPU. Nothing is uploaded.',
		sv: 'Läser en handskriven sida i din webbläsare, på ditt grafikkort. Inget laddas upp.',
	},
	'app.details': { en: 'Details', sv: 'Detaljer' },
	'app.language': { en: 'Svenska', sv: 'English' },
	'app.languageLabel': { en: 'Byt till svenska', sv: 'Switch to English' },

	'phase.waitingBytes': {
		en: 'Waiting for the model · {done} of {total} MB',
		sv: 'Väntar på modellen · {done} av {total} MB',
	},
	'phase.waitingSetup': {
		en: 'Waiting for the model · setting it up',
		sv: 'Väntar på modellen · den förbereds',
	},
	'phase.prepare': {
		en: 'The archivist lays the page under the lamp…',
		sv: 'Arkivarien lägger sidan under lampan…',
	},
	'phase.vision': { en: 'The archivist studies the page… {t} s', sv: 'Arkivarien studerar sidan… {t} s' },
	'phase.visionUsual': { en: ' · usually about {t} s here', sv: ' · brukar ta ungefär {t} s här' },
	'phase.decode': { en: 'Reading · {n} words · {t} s', sv: 'Läser · {n} ord · {t} s' },
	'phase.decodeOne': { en: 'Reading · 1 word · {t} s', sv: 'Läser · 1 ord · {t} s' },
	'phase.words': { en: ' · {n} words', sv: ' · {n} ord' },
	'phase.stalled': { en: '· no news for {t} s', sv: '· inget nytt på {t} s' },
	'phase.stalledLong': {
		en: ' (this step reports nothing until it ends)',
		sv: ' (det här steget hörs inte av förrän det är klart)',
	},
	'phase.stop': { en: 'Stop', sv: 'Stoppa' },
	'phase.done': { en: 'Done in {t} s', sv: 'Klar på {t} s' },
	'phase.doneLength': { en: ' (stopped at the length limit)', sv: ' (stannade vid längdgränsen)' },
	'phase.doneStopped': { en: ' (stopped)', sv: ' (stoppad)' },

	'banner.software': {
		en: 'Only a software GPU is available in this browser',
		sv: 'Bara ett mjukvaru-grafikkort finns i den här webbläsaren',
	},
	'banner.cpu': {
		en: 'No GPU acceleration available in this browser',
		sv: 'Ingen grafikkortsacceleration i den här webbläsaren',
	},
	'banner.minutes': { en: ' — reading will take minutes.', sv: ' — läsningen tar minuter.' },
	'banner.short': {
		en: 'Running on the CPU: reading takes minutes.',
		sv: 'Körs på processorn: läsningen tar minuter.',
	},
	'banner.shortSoftware': {
		en: 'Software GPU only: reading takes minutes.',
		sv: 'Bara mjukvaru-grafikkort: läsningen tar minuter.',
	},
	'banner.why': { en: 'Why?', sv: 'Varför?' },
	'banner.dismiss': { en: 'Dismiss', sv: 'Stäng' },

	'fail.load': { en: 'The model could not be loaded.', sv: 'Modellen kunde inte laddas.' },
	'fail.retry': { en: 'Retry', sv: 'Försök igen' },
	'fail.tooLarge': {
		en: 'This page is too large for this GPU.',
		sv: 'Sidan är för stor för det här grafikkortet.',
	},
	'fail.read': { en: 'Reading failed.', sv: 'Läsningen misslyckades.' },
	'fail.readAt': { en: 'Read it at {px} px', sv: 'Läs den i {px} px' },
	'fail.another': { en: 'Choose another page', sv: 'Välj en annan sida' },

	'wide.note': {
		en: 'This image is wider than tall; the model was trained on single pages.',
		sv: 'Bilden är bredare än hög; modellen tränades på enskilda sidor.',
	},
	'wide.left': { en: 'Read the left half', sv: 'Läs vänstra halvan' },
	'wide.right': { en: 'Read the right half', sv: 'Läs högra halvan' },

	legend: {
		en: 'The model marks one rectangle per block (its two corners and a class), not lines:',
		sv: 'Modellen markerar en rektangel per block (två hörn och en klass), inte rader:',
	},
	'page.alt': { en: 'The page being read', sv: 'Sidan som läses' },

	'done.copy': { en: 'Copy', sv: 'Kopiera' },
	'done.copied': { en: 'Copied', sv: 'Kopierad' },
	'done.json': { en: 'JSON with boxes', sv: 'JSON med rutor' },
	'done.another': { en: 'Read another page', sv: 'Läs en annan sida' },

	'drop.label': { en: 'Choose a page image', sv: 'Välj en sidbild' },
	'drop.title': {
		en: 'Drop a page image, or click to choose',
		sv: 'Släpp en sidbild här, eller klicka för att välja',
	},
	'drop.formats': {
		en: 'JPEG, PNG or WebP · one page at a time',
		sv: 'JPEG, PNG eller WebP · en sida i taget',
	},

	'examples.title': { en: 'Or take a page from the archive', sv: 'Eller ta en sida ur arkivet' },
	'examples.compact': { en: 'Examples', sv: 'Exempel' },

	'text.hint': {
		en: 'The transcription appears here as the page is read.',
		sv: 'Transkriptionen visas här medan sidan läses.',
	},
	'text.waiting': { en: 'Waiting for the text', sv: 'Väntar på texten' },
	'text.block': { en: 'Block {n}', sv: 'Block {n}' },
	'text.show': { en: 'Show block {n} on the page', sv: 'Visa block {n} på sidan' },
	'text.deciphering': { en: 'deciphering', sv: 'tydes' },

	'toast.slip': { en: 'Reading model', sv: 'Läsmodell' },
	'toast.ready': { en: 'The volume is on the desk', sv: 'Volymen ligger på bordet' },
	'toast.disk': {
		en: 'Fetching the volume from your shelf · {done} of {total} MB',
		sv: 'Hämtar volymen från din hylla · {done} av {total} MB',
	},
	'toast.net': {
		en: 'Requesting the volume from the stacks · {done} of {total} MB · {speed} MB/s',
		sv: 'Beställer volymen från magasinet · {done} av {total} MB · {speed} MB/s',
	},
	'toast.seat': { en: 'The archivist is taking a seat…', sv: 'Arkivarien sätter sig…' },

	'ra.title': { en: 'From Riksarkivet', sv: 'Från Riksarkivet' },
	'ra.placeholder': {
		en: 'Reference code, image id or bildvisning link',
		sv: 'Referenskod, bildid eller bildvisningslänk',
	},
	'ra.unreachable': {
		en: 'Could not reach {host} to look the reference code up. Paste a bildvisning link or an image id (such as R0001203) instead: those need only the image server.',
		sv: 'Kunde inte nå {host} för att slå upp referenskoden. Klistra in en bildvisningslänk eller ett bildid (till exempel R0001203) i stället: de behöver bara bildservern.',
	},
	'ra.open': { en: 'Open', sv: 'Öppna' },
	'ra.resolving': { en: 'Looking the reference code up…', sv: 'Slår upp referenskoden…' },
	'ra.manifest': { en: 'Fetching the list of pages…', sv: 'Hämtar sidlistan…' },
	'ra.fetching': { en: 'Fetching page {n}…', sv: 'Hämtar sida {n}…' },
	'ra.pages': { en: '{n} pages · choose one', sv: '{n} sidor · välj en' },
	'ra.more': { en: 'Show more', sv: 'Visa fler' },
	'ra.page': { en: 'Page {n}', sv: 'Sida {n}' },
	'ra.close': { en: 'Close the volume', sv: 'Stäng volymen' },

	'export.txt': { en: '.txt', sv: '.txt' },
	'export.alto': { en: 'ALTO XML', sv: 'ALTO XML' },
	'export.page': { en: 'PAGE XML', sv: 'PAGE XML' },
	'export.title': { en: 'Download as', sv: 'Ladda ner som' },
	'export.menu': { en: 'Export', sv: 'Exportera' },
	'export.txtNote': { en: 'plain text', sv: 'ren text' },
	'export.xmlNote': { en: 'layout and text', sv: 'layout och text' },

	'details.title': { en: 'Details', sv: 'Detaljer' },
	'details.close': { en: 'Close details', sv: 'Stäng detaljer' },
	'details.storage': { en: 'Storage', sv: 'Lagring' },
	'details.storageUse': { en: '{used} of {quota} used', sv: '{used} av {quota} används' },
	'details.persisted': {
		en: 'kept: the browser will not evict it',
		sv: 'beständig: webbläsaren rensar den inte',
	},
	'details.notPersisted': {
		en: 'not marked persistent: the browser may evict it when space runs low',
		sv: 'inte beständig: webbläsaren kan rensa den när utrymmet tar slut',
	},
	'd.model': { en: 'Model', sv: 'Modell' },
	'd.version': { en: 'Version', sv: 'Version' },
	'd.runsOn': { en: 'Runs on', sv: 'Körs på' },
	'd.partsCpu': { en: 'Parts on the CPU', sv: 'Delar på processorn' },
	'd.loadThis': { en: 'Load this version', sv: 'Ladda den här versionen' },
	'd.reload': { en: 'Reload the model', sv: 'Ladda om modellen' },
	'd.reading': { en: 'Reading', sv: 'Läsning' },
	'd.pageSize': { en: 'Page size', sv: 'Sidstorlek' },
	'd.maxTokens': { en: 'Most new tokens', sv: 'Högst antal nya token' },
	'd.browser': { en: 'This browser', sv: 'Den här webbläsaren' },
	'd.keep': { en: 'Keep the model in this browser', sv: 'Spara modellen i den här webbläsaren' },
	'd.clear': { en: 'Clear cached model', sv: 'Rensa sparad modell' },
	'd.timings': { en: 'Timings', sv: 'Tider' },
	'd.copy': { en: 'Copy', sv: 'Kopiera' },
	'd.log': { en: 'Runtime log ({n} lines)', sv: 'Körlogg ({n} rader)' },
} as const satisfies Record<string, Record<Locale, string>>;

export type Key = keyof typeof strings;

function initial(): Locale {
	try {
		const stored = localStorage.getItem(STORAGE_KEY);
		if (stored === 'sv' || stored === 'en') return stored;
	} catch {
		// No storage (private mode, tests): fall through to the browser's language.
	}
	return typeof navigator !== 'undefined' && navigator.language.toLowerCase().startsWith('sv') ? 'sv' : 'en';
}

const current = $state<{ locale: Locale }>({ locale: initial() });

export const locale = () => current.locale;

export function setLocale(next: Locale) {
	current.locale = next;
	document.documentElement.lang = next;
	try {
		localStorage.setItem(STORAGE_KEY, next);
	} catch {
		// Not kept; the choice still holds for this visit.
	}
}

/** The text for `key` in the current language, with `{name}` holes filled from `vars`. */
export function t(key: Key, vars: Record<string, string | number> = {}): string {
	const text: string = strings[key][current.locale];
	return text.replace(/\{(\w+)\}/g, (hole, name: string) => (name in vars ? String(vars[name]) : hole));
}

/** Numbers as the current language writes them (1 410 in Swedish, 1,410 in English). */
export const num = (n: number) => n.toLocaleString(current.locale === 'sv' ? 'sv-SE' : 'en');
