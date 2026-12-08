// Adapted from AI-Riksarkivet/ra-atr (frontend/src/lib/export.ts), Apache-2.0.
/**
 * The transcription in archival formats: ALTO XML 4.4 and PAGE XML 2019-07-15.
 *
 * One TextBlock (ALTO) / TextRegion (PAGE) per block the model wrote, with its rectangle in the image's pixels and
 * its class. The model gives one rectangle per block and no line or word positions, so the lines below carry no
 * coordinates: ALTO gets one TextLine per line of the block's text (split on the model's newlines, coordinates left
 * out, which ALTO 4.4 allows) with one String per word; PAGE, whose TextLine requires Coords, gets the block's text
 * as the region's own TextEquiv, lines kept as newlines, rather than invented line polygons.
 */
import { boxToPixels, type Block } from '#lib/reader/answer.ts';

export interface ExportPage {
	blocks: Block[];
	/** The image's own size: boxes are given in its pixels. */
	width: number;
	height: number;
	fileName: string;
}

const SOFTWARE = 'Handwriting reader (browser, onnxruntime-web)';

const escapeXml = (s: string) =>
	s
		.replaceAll('&', '&amp;')
		.replaceAll('<', '&lt;')
		.replaceAll('>', '&gt;')
		.replaceAll('"', '&quot;')
		.replaceAll("'", '&apos;');

/** Finished blocks only, with their rectangles in pixels (x, y, width, height), rounded. */
function finished(page: ExportPage) {
	return page.blocks.flatMap((block) => {
		if (!block.box) return [];
		const [x1, y1, x2, y2] = boxToPixels(block.box, page.width, page.height).map(Math.round) as [
			number,
			number,
			number,
			number,
		];
		const lines = block.text
			.split('\n')
			.map((l) => l.trim())
			.filter(Boolean);
		return [
			{ cls: block.cls ?? 'Text', x: x1, y: y1, w: Math.max(1, x2 - x1), h: Math.max(1, y2 - y1), lines },
		];
	});
}

/** An XML NCName from a class name, for ALTO tag ids. */
const tagId = (cls: string) => `class_${cls.replace(/[^A-Za-z0-9_.-]/g, '_')}`;

export function toAlto(page: ExportPage): string {
	const blocks = finished(page);
	const classes = [...new Set(blocks.map((b) => b.cls))];
	const tags = classes
		.map((cls) => `    <OtherTag ID="${tagId(cls)}" LABEL="${escapeXml(cls)}" TYPE="block class"/>`)
		.join('\n');
	const body = blocks
		.map((b, i) => {
			const lines = b.lines
				.map((line, l) => {
					const words = line
						.split(/\s+/)
						.filter(Boolean)
						.map((w, k) => `${k ? '<SP/>' : ''}<String CONTENT="${escapeXml(w)}"/>`)
						.join('');
					return `          <TextLine ID="block_${i}_line_${l}">${words}</TextLine>`;
				})
				.join('\n');
			return `        <TextBlock ID="block_${i}" TAGREFS="${tagId(b.cls)}" HPOS="${b.x}" VPOS="${b.y}" WIDTH="${b.w}" HEIGHT="${b.h}">
${lines}
        </TextBlock>`;
		})
		.join('\n');
	return `<?xml version="1.0" encoding="UTF-8"?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#"
      xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
      xsi:schemaLocation="http://www.loc.gov/standards/alto/ns-v4# http://www.loc.gov/standards/alto/v4/alto-4-4.xsd">
  <Description>
    <MeasurementUnit>pixel</MeasurementUnit>
    <sourceImageInformation>
      <fileName>${escapeXml(page.fileName)}</fileName>
    </sourceImageInformation>
    <Processing ID="processing_0">
      <processingDateTime>${new Date().toISOString()}</processingDateTime>
      <processingSoftware>
        <softwareName>${escapeXml(SOFTWARE)}</softwareName>
      </processingSoftware>
    </Processing>
  </Description>
${classes.length ? `  <Tags>\n${tags}\n  </Tags>\n` : ''}  <Layout>
    <Page ID="page_0" PHYSICAL_IMG_NR="1" WIDTH="${page.width}" HEIGHT="${page.height}">
      <PrintSpace HPOS="0" VPOS="0" WIDTH="${page.width}" HEIGHT="${page.height}">
${body}
      </PrintSpace>
    </Page>
  </Layout>
</alto>
`;
}

export function toPageXml(page: ExportPage): string {
	const blocks = finished(page);
	const now = new Date().toISOString();
	const points = (b: { x: number; y: number; w: number; h: number }) =>
		`${b.x},${b.y} ${b.x + b.w},${b.y} ${b.x + b.w},${b.y + b.h} ${b.x},${b.y + b.h}`;
	const order = blocks.length
		? `    <ReadingOrder>
      <OrderedGroup id="reading_order">
${blocks.map((_, i) => `        <RegionRefIndexed index="${i}" regionRef="region_${i}"/>`).join('\n')}
      </OrderedGroup>
    </ReadingOrder>
`
		: '';
	const regions = blocks
		.map(
			(
				b,
				i,
			) => `    <TextRegion id="region_${i}" custom="readingOrder {index:${i};} structure {type:${escapeXml(b.cls)};}">
      <Coords points="${points(b)}"/>
      <TextEquiv>
        <Unicode>${escapeXml(b.lines.join('\n'))}</Unicode>
      </TextEquiv>
    </TextRegion>`,
		)
		.join('\n');
	return `<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
       xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
       xsi:schemaLocation="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15 http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15/pagecontent.xsd">
  <Metadata>
    <Creator>${escapeXml(SOFTWARE)}</Creator>
    <Created>${now}</Created>
    <LastChange>${now}</LastChange>
  </Metadata>
  <Page imageFilename="${escapeXml(page.fileName)}" imageWidth="${page.width}" imageHeight="${page.height}">
${order}${regions}
  </Page>
</PcGts>
`;
}
