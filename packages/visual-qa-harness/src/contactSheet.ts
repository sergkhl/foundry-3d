import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { basename, dirname, extname, resolve } from 'node:path';
import sharp, { type OverlayOptions } from 'sharp';

export interface RgbaColor {
  r: number;
  g: number;
  b: number;
  alpha?: number;
}

export const MAX_HIGHLIGHT_STROKE_WIDTH = 2;
export const DEFAULT_HIGHLIGHT_STROKE_WIDTH = 1.5;
export const MIN_HIGHLIGHT_OPACITY = 0.45;
export const MAX_HIGHLIGHT_OPACITY = 0.65;
export const DEFAULT_HIGHLIGHT_OPACITY = 0.55;
export const MAX_HIGHLIGHT_FILL_OPACITY = 0.12;
export const DEFAULT_HIGHLIGHT_FILL_OPACITY = 0.06;

export const DEFAULT_HIGHLIGHT_COLORS = {
  before: '#e07a70',
  after: '#6bc49c',
  neutral: '#8ab4f8',
} as const;

export const DEFAULT_BLIND_SEED = 'foundry-3d-blind-v1';
export const DEFAULT_BLIND_PREFIX = 'Candidate';

export type SelectionHighlightShape = 'box' | 'circle';
export type SelectionHighlightRole = 'before' | 'after' | 'neutral';

export interface SelectionHighlight {
  /** Subtle callout geometry ('box' or 'circle'). Default: 'box'. */
  shape?: SelectionHighlightShape;
  /**
   * For 'box': top-left X coordinate.
   * For 'circle': center X coordinate.
   * Normalized to [0..1] of rendered tile width when `normalized !== false`, else pixels.
   */
  x: number;
  /**
   * For 'box': top-left Y coordinate.
   * For 'circle': center Y coordinate.
   * Normalized to [0..1] of rendered tile height when `normalized !== false`, else pixels.
   */
  y: number;
  /** Box width (or optional ellipse width for circle). */
  width?: number;
  /** Box height (or optional ellipse height for circle). */
  height?: number;
  /** Circle radius (fraction of min(tileW, tileH) when normalized, else pixels). */
  radius?: number;
  /** Treat coordinates as normalized [0..1] fractions of tile dimensions (default: true). */
  normalized?: boolean;
  /** Semantic role controlling default subtle tint ('before' coral, 'after' mint, 'neutral' sky). */
  role?: SelectionHighlightRole;
  /** Optional custom stroke/tint CSS hex color. */
  color?: string;
  /**
   * Thin callout stroke width in px. Must satisfy `0 < strokeWidth <= 2` (default: 1.5).
   * Rejects heavy thick borders by contract.
   */
  strokeWidth?: number;
  /**
   * Subtle semi-transparent stroke opacity. Must satisfy `0.45 <= opacity <= 0.65` (default: 0.55).
   */
  opacity?: number;
  /** Optional whisper-light translucent fill opacity in `[0, 0.12]` (default: 0.06). */
  fillOpacity?: number;
  /** Render the subtle stroke dashed (default: false). */
  dashed?: boolean;
  /** For 'box' highlights, draw fine corner brackets instead of a full rectangle. */
  cornersOnly?: boolean;
  /** Optional brief muted label placed beside the subtle selection highlight. */
  label?: string;
  /** Optional placement for the highlight label ('top' | 'bottom', default: 'top'). */
  labelPosition?: 'top' | 'bottom';
}

export interface ContactSheetTile {
  /** Path to image file (PNG, JPEG, WebP, SVG) or an encoded image Buffer. */
  src: string | Buffer;
  /** Visible caption printed beneath the tile (replaced in blind mode). */
  label?: string;
  /** Stable candidate identifier recorded in blind mapping JSON. */
  id?: string;
  /** Optional per-tile target width in px. */
  width?: number;
  /** Optional per-tile target height in px. */
  height?: number;
  /** Scale using nearest-neighbor sampling without smoothing (for pixel/game-size previews). */
  pixelated?: boolean;
  /** Subtle thin semi-transparent selection callouts drawn on this tile. */
  highlights?: readonly SelectionHighlight[];
  /** Optional comparison role ('before' | 'after' | 'neutral') used as default highlight role. */
  role?: SelectionHighlightRole;
  /** Optional background color drawn behind transparent images. */
  bg?: string;
}

export interface BlindLabelOptions {
  /** Enable blind labeling ("Candidate 1".."Candidate N") with deterministic order. */
  enabled: boolean;
  /** Deterministic shuffle seed (default: 'foundry-3d-blind-v1'). */
  seed?: string;
  /** Blind caption prefix (default: 'Candidate'). */
  prefix?: string;
  /** Optional file path to write the deterministic blind mapping JSON. */
  mappingOutputPath?: string;
}

export interface BlindLabelMappingEntry {
  blindLabel: string;
  candidateNumber: number;
  originalIndex: number;
  id: string;
  originalLabel: string;
  src: string;
}

export interface BlindLabelMapping {
  version: 1;
  seed: string;
  prefix: string;
  outputPath: string;
  entries: BlindLabelMappingEntry[];
}

export interface ContactSheetOptions {
  /** Sheet heading rendered at the top of the plate. */
  title?: string;
  /** Optional secondary line beneath the title. */
  subtitle?: string;
  /** Number of grid columns (default: min(tiles.length, 4)). */
  columns?: number;
  /** Target rendered width for each tile cell in px. */
  tileWidth?: number;
  /** Target rendered height for each tile cell in px. */
  tileHeight?: number;
  /** Resize fit strategy when both tileWidth and tileHeight are set (default: 'contain'). */
  fit?: 'contain' | 'cover' | 'inside';
  /** Sheet canvas background color (default: '#0d1015'). */
  bg?: string;
  /** Primary text color (default: '#c9d1dc'). */
  textColor?: string;
  /** Muted caption/subtitle text color (default: '#8b94a3'). */
  mutedTextColor?: string;
  /** Outer canvas padding in px (default: 20). */
  padding?: number;
  /** Spacing between grid tiles in px (default: 14). */
  gap?: number;
  /** Caption strip height beneath each tile in px (default: 24). */
  captionHeight?: number;
  /** Base directory used to resolve relative string `src` paths (default: process.cwd()). */
  baseDir?: string;
  /** Optional blind-label plate mode ("Candidate 1..N" + deterministic mapping JSON). */
  blind?: BlindLabelOptions;
}

export interface BeforeAfterPair {
  /** Optional row/subject label applied to both Before and After captions. */
  label?: string;
  before: ContactSheetTile;
  after: ContactSheetTile;
  /**
   * Shared changed-area selection highlights drawn automatically on BOTH panels:
   * muted coral/red on Before and soft emerald/mint on After.
   */
  highlights?: readonly SelectionHighlight[];
}

export interface ComparisonPlateOptions extends Omit<ContactSheetOptions, 'columns'> {
  /** Columns in the plate (default: 2 for side-by-side Before | After). */
  columns?: number;
}

export interface ContactSheetRow {
  label?: string;
  bg?: string;
  items: readonly ContactSheetTile[];
}

export interface ContactSheetLayoutFile {
  title?: string;
  bg?: string;
  rows: readonly ContactSheetRow[];
}

export interface RowContactSheetOptions {
  baseDir?: string;
  bg?: string;
  textColor?: string;
  mutedTextColor?: string;
  padding?: number;
  gap?: number;
  captionHeight?: number;
  blind?: BlindLabelOptions;
}

export interface ContactSheetResult {
  outputPath: string;
  width: number;
  height: number;
  tileCount: number;
  blindMapping?: BlindLabelMapping;
}

interface ValidatedHighlight {
  shape: SelectionHighlightShape;
  x: number;
  y: number;
  width?: number;
  height?: number;
  radius?: number;
  normalized: boolean;
  role: SelectionHighlightRole;
  color: string;
  strokeWidth: number;
  opacity: number;
  fillOpacity: number;
  dashed: boolean;
  cornersOnly: boolean;
  label?: string;
  labelPosition: 'top' | 'bottom';
}

interface PreparedTile {
  buffer: Buffer;
  width: number;
  height: number;
  caption: string;
  role?: SelectionHighlightRole;
}

function escapeXml(input: string): string {
  return input
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function truncateLabel(text: string, maxPixelWidth: number, approxCharPx: number = 6.5): string {
  if (!text) return '';
  const maxChars = Math.max(4, Math.floor(maxPixelWidth / approxCharPx));
  if (text.length <= maxChars) return text;
  return `${text.slice(0, Math.max(1, maxChars - 3))}...`;
}

/**
 * Parses #RGB, #RRGGBB, #RRGGBBAA, rgb(...), or rgba(...) into sharp RGBA.
 */
export function parseCssColor(color: string, fallback: RgbaColor = { r: 13, g: 16, b: 21, alpha: 1 }): RgbaColor {
  const trimmed = color.trim();
  if (trimmed === 'transparent') {
    return { r: 0, g: 0, b: 0, alpha: 0 };
  }

  const hex3 = /^#([0-9a-f]{3})$/i.exec(trimmed);
  if (hex3 && hex3[1]) {
    const h = hex3[1];
    return {
      r: parseInt(h[0]! + h[0]!, 16),
      g: parseInt(h[1]! + h[1]!, 16),
      b: parseInt(h[2]! + h[2]!, 16),
      alpha: 1,
    };
  }

  const hex6 = /^#([0-9a-f]{6})([0-9a-f]{2})?$/i.exec(trimmed);
  if (hex6 && hex6[1]) {
    const rgb = hex6[1];
    const alphaHex = hex6[2];
    return {
      r: parseInt(rgb.slice(0, 2), 16),
      g: parseInt(rgb.slice(2, 4), 16),
      b: parseInt(rgb.slice(4, 6), 16),
      alpha: alphaHex ? parseInt(alphaHex, 16) / 255 : 1,
    };
  }

  const rgbaMatch = /^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)$/i.exec(
    trimmed,
  );
  if (rgbaMatch) {
    return {
      r: clamp(Math.round(Number(rgbaMatch[1])), 0, 255),
      g: clamp(Math.round(Number(rgbaMatch[2])), 0, 255),
      b: clamp(Math.round(Number(rgbaMatch[3])), 0, 255),
      alpha: rgbaMatch[4] !== undefined ? clamp(Number(rgbaMatch[4]), 0, 1) : 1,
    };
  }

  return fallback;
}

/**
 * Validates and normalizes a selection highlight, enforcing the subtle visual QA
 * invariant: thin strokes (`0 < strokeWidth <= 2`) and semi-transparent opacity
 * (`0.45 <= opacity <= 0.65`), never heavy thick opaque borders.
 */
export function validateSelectionHighlight(
  highlight: SelectionHighlight,
  defaultRole?: SelectionHighlightRole,
): ValidatedHighlight {
  const shape: SelectionHighlightShape = highlight.shape ?? 'box';
  if (shape !== 'box' && shape !== 'circle') {
    throw new RangeError(`Unsupported selection highlight shape: "${String(shape)}".`);
  }

  const strokeWidth = highlight.strokeWidth ?? DEFAULT_HIGHLIGHT_STROKE_WIDTH;
  if (!Number.isFinite(strokeWidth) || strokeWidth <= 0 || strokeWidth > MAX_HIGHLIGHT_STROKE_WIDTH) {
    throw new RangeError(
      `Selection highlight strokeWidth must be within (0, ${MAX_HIGHLIGHT_STROKE_WIDTH}] px ` +
        `(subtle thin outlines only; received ${String(strokeWidth)}).`,
    );
  }

  const opacity = highlight.opacity ?? DEFAULT_HIGHLIGHT_OPACITY;
  if (!Number.isFinite(opacity) || opacity < MIN_HIGHLIGHT_OPACITY || opacity > MAX_HIGHLIGHT_OPACITY) {
    throw new RangeError(
      `Selection highlight opacity must be within [${MIN_HIGHLIGHT_OPACITY}, ${MAX_HIGHLIGHT_OPACITY}] ` +
        `(subtle semi-transparent callouts only; received ${String(opacity)}).`,
    );
  }

  const fillOpacity = highlight.fillOpacity ?? DEFAULT_HIGHLIGHT_FILL_OPACITY;
  if (!Number.isFinite(fillOpacity) || fillOpacity < 0 || fillOpacity > MAX_HIGHLIGHT_FILL_OPACITY) {
    throw new RangeError(
      `Selection highlight fillOpacity must be within [0, ${MAX_HIGHLIGHT_FILL_OPACITY}] ` +
        `(whisper-light tint only; received ${String(fillOpacity)}).`,
    );
  }

  if (!Number.isFinite(highlight.x) || !Number.isFinite(highlight.y)) {
    throw new RangeError('Selection highlight x and y must be finite numbers.');
  }

  if (shape === 'box') {
    if (
      highlight.width === undefined ||
      highlight.height === undefined ||
      !Number.isFinite(highlight.width) ||
      !Number.isFinite(highlight.height) ||
      highlight.width <= 0 ||
      highlight.height <= 0
    ) {
      throw new RangeError('Box selection highlight requires positive finite width and height.');
    }
  } else {
    const hasRadius = highlight.radius !== undefined && Number.isFinite(highlight.radius) && highlight.radius > 0;
    const hasBoxDims =
      highlight.width !== undefined &&
      highlight.height !== undefined &&
      Number.isFinite(highlight.width) &&
      Number.isFinite(highlight.height) &&
      highlight.width > 0 &&
      highlight.height > 0;
    if (!hasRadius && !hasBoxDims) {
      throw new RangeError(
        'Circle selection highlight requires a positive finite radius (or positive width and height).',
      );
    }
  }

  const role: SelectionHighlightRole = highlight.role ?? defaultRole ?? 'neutral';
  const color = highlight.color ?? DEFAULT_HIGHLIGHT_COLORS[role];

  return {
    shape,
    x: highlight.x,
    y: highlight.y,
    width: highlight.width,
    height: highlight.height,
    radius: highlight.radius,
    normalized: highlight.normalized ?? true,
    role,
    color,
    strokeWidth,
    opacity,
    fillOpacity,
    dashed: highlight.dashed ?? false,
    cornersOnly: highlight.cornersOnly ?? false,
    label: highlight.label,
    labelPosition: highlight.labelPosition ?? 'top',
  };
}

/**
 * Renders subtle thin semi-transparent selection boxes/circles as a tile-sized SVG overlay.
 */
export function buildSelectionHighlightsSvg(
  tileWidth: number,
  tileHeight: number,
  highlights: readonly SelectionHighlight[],
  defaultRole?: SelectionHighlightRole,
): string {
  const parts: string[] = [];

  for (const raw of highlights) {
    const h = validateSelectionHighlight(raw, defaultRole);
    const pad = Math.max(1, Math.ceil(h.strokeWidth / 2));
    const dashAttr = h.dashed ? ' stroke-dasharray="4 3"' : '';
    const fillAttr =
      h.fillOpacity > 0
        ? ` fill="${escapeXml(h.color)}" fill-opacity="${h.fillOpacity.toFixed(3)}"`
        : ' fill="none"';

    let labelX = 0;
    let labelY = 0;

    if (h.shape === 'box') {
      const px = h.normalized ? h.x * tileWidth : h.x;
      const py = h.normalized ? h.y * tileHeight : h.y;
      const pw = h.normalized ? h.width! * tileWidth : h.width!;
      const ph = h.normalized ? h.height! * tileHeight : h.height!;

      const x = clamp(px, pad, Math.max(pad, tileWidth - pad - 2));
      const y = clamp(py, pad, Math.max(pad, tileHeight - pad - 2));
      const w = clamp(pw, 2, Math.max(2, tileWidth - x - pad));
      const hh = clamp(ph, 2, Math.max(2, tileHeight - y - pad));

      if (h.cornersOnly) {
        if (h.fillOpacity > 0) {
          parts.push(
            `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${hh.toFixed(1)}" rx="2" ry="2"${fillAttr} stroke="none"/>`,
          );
        }
        const corner = Math.max(4, Math.min(14, w * 0.28, hh * 0.28));
        const x2 = x + w;
        const y2 = y + hh;
        const d = [
          `M ${(x + corner).toFixed(1)} ${y.toFixed(1)} L ${x.toFixed(1)} ${y.toFixed(1)} L ${x.toFixed(1)} ${(y + corner).toFixed(1)}`,
          `M ${(x2 - corner).toFixed(1)} ${y.toFixed(1)} L ${x2.toFixed(1)} ${y.toFixed(1)} L ${x2.toFixed(1)} ${(y + corner).toFixed(1)}`,
          `M ${x.toFixed(1)} ${(y2 - corner).toFixed(1)} L ${x.toFixed(1)} ${y2.toFixed(1)} L ${(x + corner).toFixed(1)} ${y2.toFixed(1)}`,
          `M ${(x2 - corner).toFixed(1)} ${y2.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)} L ${x2.toFixed(1)} ${(y2 - corner).toFixed(1)}`,
        ].join(' ');
        parts.push(
          `<path d="${d}" fill="none" stroke="${escapeXml(h.color)}" stroke-width="${h.strokeWidth.toFixed(2)}" stroke-opacity="${h.opacity.toFixed(3)}" stroke-linecap="round" stroke-linejoin="round"${dashAttr}/>`,
        );
      } else {
        parts.push(
          `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${hh.toFixed(1)}" rx="3" ry="3"${fillAttr} stroke="${escapeXml(h.color)}" stroke-width="${h.strokeWidth.toFixed(2)}" stroke-opacity="${h.opacity.toFixed(3)}"${dashAttr}/>`,
        );
      }
      labelX = x;
      labelY =
        h.labelPosition === 'bottom'
          ? (y + hh + 14 <= tileHeight ? y + hh + 12 : Math.max(12, y - 4))
          : (y > 16 ? y - 4 : y + hh + 12);
    } else {
      const cxRaw = h.normalized ? h.x * tileWidth : h.x;
      const cyRaw = h.normalized ? h.y * tileHeight : h.y;
      const minSide = Math.min(tileWidth, tileHeight);
      const rxRaw = h.radius !== undefined
        ? (h.normalized ? h.radius * minSide : h.radius)
        : (h.normalized ? (h.width! * tileWidth) / 2 : h.width! / 2);
      const ryRaw = h.radius !== undefined
        ? (h.normalized ? h.radius * minSide : h.radius)
        : (h.normalized ? (h.height! * tileHeight) / 2 : h.height! / 2);

      const cx = clamp(cxRaw, pad + 2, Math.max(pad + 2, tileWidth - pad - 2));
      const cy = clamp(cyRaw, pad + 2, Math.max(pad + 2, tileHeight - pad - 2));
      const maxRx = Math.max(2, Math.min(cx - pad, tileWidth - pad - cx));
      const maxRy = Math.max(2, Math.min(cy - pad, tileHeight - pad - cy));
      const rx = clamp(rxRaw, 2, maxRx);
      const ry = clamp(ryRaw, 2, maxRy);

      parts.push(
        `<ellipse cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" rx="${rx.toFixed(1)}" ry="${ry.toFixed(1)}"${fillAttr} stroke="${escapeXml(h.color)}" stroke-width="${h.strokeWidth.toFixed(2)}" stroke-opacity="${h.opacity.toFixed(3)}"${dashAttr}/>`,
      );
      labelX = Math.max(pad, cx - rx);
      labelY =
        h.labelPosition === 'bottom'
          ? (cy + ry + 14 <= tileHeight ? cy + ry + 12 : Math.max(12, cy - ry - 4))
          : (cy - ry > 16 ? cy - ry - 4 : Math.min(tileHeight - 4, cy + ry + 12));
    }

    if (h.label) {
      const truncated = truncateLabel(h.label, Math.max(40, tileWidth - labelX - 6), 5.8);
      const safeLabel = escapeXml(truncated);
      const textWidth = Math.min(tileWidth - 8, Math.ceil(truncated.length * 5.6) + 10);
      const pillX = clamp(labelX, 2, Math.max(2, tileWidth - textWidth - 2));
      const pillY = clamp(labelY - 10, 2, Math.max(2, tileHeight - 14));
      parts.push(
        `<rect x="${pillX.toFixed(1)}" y="${pillY.toFixed(1)}" width="${textWidth.toFixed(1)}" height="13" rx="2.5" fill="#0d1015" fill-opacity="0.42"/>`,
      );
      parts.push(
        `<text x="${(pillX + textWidth / 2).toFixed(1)}" y="${(pillY + 9.5).toFixed(1)}" text-anchor="middle" font-family="Helvetica Neue, Helvetica, Arial, DejaVu Sans, sans-serif" font-size="9.5" fill="${escapeXml(h.color)}" fill-opacity="${Math.min(0.85, h.opacity + 0.2).toFixed(2)}">${safeLabel}</text>`,
      );
    }
  }

  return (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${tileWidth}" height="${tileHeight}" viewBox="0 0 ${tileWidth} ${tileHeight}">` +
    parts.join('') +
    '</svg>'
  );
}

/**
 * Deterministically shuffles indices `0..count-1` via SHA-256 keyed Fisher-Yates.
 */
export function deterministicBlindPermutation(count: number, seed: string): number[] {
  const indices = Array.from({ length: count }, (_, idx) => idx);
  for (let i = count - 1; i > 0; i--) {
    const digest = createHash('sha256').update(`${seed}:${i}`).digest();
    const randUint32 = digest.readUInt32BE(0);
    const j = randUint32 % (i + 1);
    const tmp = indices[i]!;
    indices[i] = indices[j]!;
    indices[j] = tmp;
  }
  return indices;
}

function buildBlindLabelPlan(
  tiles: readonly ContactSheetTile[],
  blind: BlindLabelOptions,
  outputPath: string,
): { orderedTiles: ContactSheetTile[]; mapping: BlindLabelMapping } {
  const seed = blind.seed ?? DEFAULT_BLIND_SEED;
  const prefix = blind.prefix ?? DEFAULT_BLIND_PREFIX;
  const permutation = deterministicBlindPermutation(tiles.length, seed);

  const orderedTiles: ContactSheetTile[] = [];
  const entries: BlindLabelMappingEntry[] = [];

  for (let pos = 0; pos < permutation.length; pos++) {
    const originalIndex = permutation[pos]!;
    const tile = tiles[originalIndex]!;
    const candidateNumber = pos + 1;
    const blindLabel = `${prefix} ${candidateNumber}`;
    const srcLabel = typeof tile.src === 'string' ? tile.src : `<buffer:${originalIndex}>`;
    const originalLabel = tile.label ?? (typeof tile.src === 'string' ? basename(tile.src) : `tile-${originalIndex + 1}`);
    const id = tile.id ?? originalLabel;

    orderedTiles.push({
      ...tile,
      label: blindLabel,
    });

    entries.push({
      blindLabel,
      candidateNumber,
      originalIndex,
      id,
      originalLabel,
      src: srcLabel,
    });
  }

  return {
    orderedTiles,
    mapping: {
      version: 1,
      seed,
      prefix,
      outputPath: resolve(outputPath),
      entries,
    },
  };
}

function looksLikeSvg(src: string | Buffer, bytes: Buffer): boolean {
  if (typeof src === 'string' && extname(src).toLowerCase() === '.svg') return true;
  const head = bytes.subarray(0, 256).toString('utf8').trimStart();
  return head.startsWith('<svg') || (head.startsWith('<?xml') && head.includes('<svg'));
}

async function prepareTile(
  tile: ContactSheetTile,
  opts: {
    targetWidth?: number;
    targetHeight?: number;
    fit?: 'contain' | 'cover' | 'inside';
    defaultBg?: string;
    baseDir: string;
  },
): Promise<PreparedTile> {
  const rawBytes = typeof tile.src === 'string'
    ? await readFile(resolve(opts.baseDir, tile.src))
    : tile.src;

  const isSvg = looksLikeSvg(tile.src, rawBytes);
  const desiredWidth = tile.width ?? opts.targetWidth;
  const desiredHeight = tile.height ?? opts.targetHeight;

  let sharpInput = isSvg ? sharp(rawBytes, { density: 144 }) : sharp(rawBytes);
  const meta = await sharpInput.metadata();
  const srcWidth = meta.width ?? 1;
  const srcHeight = meta.height ?? 1;

  if (isSvg && (desiredWidth || desiredHeight)) {
    const scaleX = desiredWidth ? desiredWidth / srcWidth : 1;
    const scaleY = desiredHeight ? desiredHeight / srcHeight : 1;
    const scale = Math.max(scaleX, scaleY, 1);
    const density = clamp(Math.round(72 * scale * 2), 72, 600);
    sharpInput = sharp(rawBytes, { density });
  }

  const kernel = tile.pixelated ? sharp.kernel.nearest : sharp.kernel.lanczos3;
  const tileBgColor = tile.bg ?? opts.defaultBg;
  const background = tileBgColor ? parseCssColor(tileBgColor) : { r: 0, g: 0, b: 0, alpha: 0 };

  let pipeline = sharpInput.ensureAlpha();
  if (desiredWidth || desiredHeight) {
    const fitMode = desiredWidth && desiredHeight ? (opts.fit ?? 'contain') : 'inside';
    pipeline = pipeline.resize({
      width: desiredWidth ? Math.max(1, Math.round(desiredWidth)) : undefined,
      height: desiredHeight ? Math.max(1, Math.round(desiredHeight)) : undefined,
      fit: fitMode,
      kernel,
      background,
      withoutEnlargement: false,
    });
  }

  let { data, info } = await pipeline.png().toBuffer({ resolveWithObject: true });

  if (tile.bg) {
    const flattened = await sharp({
      create: {
        width: info.width,
        height: info.height,
        channels: 4,
        background: parseCssColor(tile.bg),
      },
    })
      .composite([{ input: data, left: 0, top: 0 }])
      .png()
      .toBuffer({ resolveWithObject: true });
    data = flattened.data;
    info = flattened.info;
  }

  if (tile.highlights && tile.highlights.length > 0) {
    const svg = buildSelectionHighlightsSvg(info.width, info.height, tile.highlights, tile.role);
    const highlighted = await sharp(data)
      .composite([{ input: Buffer.from(svg, 'utf8'), left: 0, top: 0 }])
      .png()
      .toBuffer({ resolveWithObject: true });
    data = highlighted.data;
    info = highlighted.info;
  }

  return {
    buffer: data,
    width: info.width,
    height: info.height,
    caption: tile.label ?? '',
    role: tile.role,
  };
}

/**
 * Composes a clean labeled PNG contact sheet grid from a list of tiles using sharp.
 * Supports subtle thin semi-transparent selection boxes/circles and optional
 * deterministic blind labeling (`Candidate 1..N` + mapping JSON).
 */
export async function composeContactSheet(
  tiles: readonly ContactSheetTile[],
  outputPath: string,
  options?: ContactSheetOptions,
): Promise<ContactSheetResult> {
  if (tiles.length === 0) {
    throw new Error('composeContactSheet requires at least one tile.');
  }

  const resolvedOutput = resolve(outputPath);
  const baseDir = options?.baseDir ?? process.cwd();
  const bg = options?.bg ?? '#0d1015';
  const textColor = options?.textColor ?? '#c9d1dc';
  const mutedTextColor = options?.mutedTextColor ?? '#8b94a3';
  const padding = Math.max(0, Math.round(options?.padding ?? 20));
  const gap = Math.max(0, Math.round(options?.gap ?? 14));
  const captionHeight = Math.max(0, Math.round(options?.captionHeight ?? 24));

  let activeTiles: readonly ContactSheetTile[] = tiles;
  let blindMapping: BlindLabelMapping | undefined;

  if (options?.blind?.enabled) {
    const plan = buildBlindLabelPlan(tiles, options.blind, resolvedOutput);
    activeTiles = plan.orderedTiles;
    blindMapping = plan.mapping;
  }

  const columns = Math.max(
    1,
    Math.min(activeTiles.length, Math.round(options?.columns ?? Math.min(activeTiles.length, 4))),
  );
  const rowCount = Math.ceil(activeTiles.length / columns);

  const prepared = await Promise.all(
    activeTiles.map((tile) =>
      prepareTile(tile, {
        targetWidth: options?.tileWidth,
        targetHeight: options?.tileHeight,
        fit: options?.fit ?? 'contain',
        defaultBg: tile.bg ?? (options?.tileWidth && options?.tileHeight ? bg : undefined),
        baseDir,
      }),
    ),
  );

  const cellWidth = options?.tileWidth
    ? Math.max(1, Math.round(options.tileWidth))
    : Math.max(...prepared.map((item) => item.width));
  const cellHeight = options?.tileHeight
    ? Math.max(1, Math.round(options.tileHeight))
    : Math.max(...prepared.map((item) => item.height));

  const hasTitle = Boolean(options?.title);
  const hasSubtitle = Boolean(options?.subtitle);
  const headerHeight = hasTitle ? (hasSubtitle ? 48 : 30) : hasSubtitle ? 24 : 0;

  const canvasWidth = Math.max(
    1,
    padding * 2 + columns * cellWidth + Math.max(0, columns - 1) * gap,
  );
  const canvasHeight = Math.max(
    1,
    padding * 2 +
      headerHeight +
      rowCount * (cellHeight + captionHeight) +
      Math.max(0, rowCount - 1) * gap,
  );

  const composites: OverlayOptions[] = [];
  const textElements: string[] = [];

  if (hasTitle && options?.title) {
    const safeTitle = escapeXml(truncateLabel(options.title, canvasWidth - padding * 2, 9));
    textElements.push(
      `<text x="${padding}" y="${padding + 17}" font-family="Helvetica Neue, Helvetica, Arial, DejaVu Sans, sans-serif" font-size="16" font-weight="600" fill="${escapeXml(textColor)}">${safeTitle}</text>`,
    );
  }
  if (hasSubtitle && options?.subtitle) {
    const subY = hasTitle ? padding + 36 : padding + 14;
    const safeSub = escapeXml(truncateLabel(options.subtitle, canvasWidth - padding * 2, 6.8));
    textElements.push(
      `<text x="${padding}" y="${subY}" font-family="Helvetica Neue, Helvetica, Arial, DejaVu Sans, sans-serif" font-size="11.5" fill="${escapeXml(mutedTextColor)}">${safeSub}</text>`,
    );
  }

  for (let idx = 0; idx < prepared.length; idx++) {
    const item = prepared[idx]!;
    const col = idx % columns;
    const row = Math.floor(idx / columns);

    const cellLeft = padding + col * (cellWidth + gap);
    const cellTop = padding + headerHeight + row * (cellHeight + captionHeight + gap);

    const imgLeft = cellLeft + Math.floor((cellWidth - item.width) / 2);
    const imgTop = cellTop + Math.floor((cellHeight - item.height) / 2);

    composites.push({
      input: item.buffer,
      left: imgLeft,
      top: imgTop,
    });

    if (captionHeight > 0 && item.caption) {
      const safeCaption = escapeXml(truncateLabel(item.caption, cellWidth - 6, 6.5));
      const captionX = cellLeft + Math.round(cellWidth / 2);
      const captionY = cellTop + cellHeight + Math.min(captionHeight - 5, 16);
      textElements.push(
        `<text x="${captionX}" y="${captionY}" text-anchor="middle" font-family="Helvetica Neue, Helvetica, Arial, DejaVu Sans, sans-serif" font-size="11.5" fill="${escapeXml(mutedTextColor)}">${safeCaption}</text>`,
      );
    }
  }

  if (textElements.length > 0) {
    const overlaySvg =
      `<svg xmlns="http://www.w3.org/2000/svg" width="${canvasWidth}" height="${canvasHeight}" viewBox="0 0 ${canvasWidth} ${canvasHeight}">` +
      textElements.join('') +
      '</svg>';
    composites.push({
      input: Buffer.from(overlaySvg, 'utf8'),
      left: 0,
      top: 0,
    });
  }

  await mkdir(dirname(resolvedOutput), { recursive: true });
  await sharp({
    create: {
      width: canvasWidth,
      height: canvasHeight,
      channels: 4,
      background: parseCssColor(bg),
    },
  })
    .composite(composites)
    .png()
    .toFile(resolvedOutput);

  if (blindMapping && options?.blind?.mappingOutputPath) {
    const resolvedMappingPath = resolve(options.blind.mappingOutputPath);
    await mkdir(dirname(resolvedMappingPath), { recursive: true });
    await writeFile(resolvedMappingPath, `${JSON.stringify(blindMapping, null, 2)}\n`, 'utf8');
  }

  return {
    outputPath: resolvedOutput,
    width: canvasWidth,
    height: canvasHeight,
    tileCount: prepared.length,
    blindMapping,
  };
}

/**
 * Composes a side-by-side Before / After comparison plate, automatically tinting
 * shared pair highlights in muted coral/red on Before and soft emerald/mint on After.
 */
export async function composeComparisonPlate(
  pairs: readonly BeforeAfterPair[],
  outputPath: string,
  options?: ComparisonPlateOptions,
): Promise<ContactSheetResult> {
  if (pairs.length === 0) {
    throw new Error('composeComparisonPlate requires at least one before/after pair.');
  }

  const tiles: ContactSheetTile[] = [];
  for (const pair of pairs) {
    const sharedBefore = (pair.highlights ?? []).map((h) => ({ ...h, role: h.role ?? 'before' as const }));
    const sharedAfter = (pair.highlights ?? []).map((h) => ({ ...h, role: h.role ?? 'after' as const }));

    const beforeHighlights = [...sharedBefore, ...(pair.before.highlights ?? [])];
    const afterHighlights = [...sharedAfter, ...(pair.after.highlights ?? [])];

    const beforeLabel = pair.before.label ?? (pair.label ? `Before - ${pair.label}` : 'Before');
    const afterLabel = pair.after.label ?? (pair.label ? `After - ${pair.label}` : 'After');

    tiles.push({
      ...pair.before,
      label: beforeLabel,
      role: pair.before.role ?? 'before',
      highlights: beforeHighlights.length > 0 ? beforeHighlights : undefined,
    });
    tiles.push({
      ...pair.after,
      label: afterLabel,
      role: pair.after.role ?? 'after',
      highlights: afterHighlights.length > 0 ? afterHighlights : undefined,
    });
  }

  return composeContactSheet(tiles, outputPath, {
    ...options,
    columns: options?.columns ?? 2,
  });
}

/**
 * Sharp-based row contact-sheet composer.
 * Renders labeled horizontal rows with per-row optional panel background (`row.bg`),
 * per-item height/width scaling, `pixelated: true` nearest-neighbor upscaling,
 * SVG/PNG/JPEG/WebP inputs, subtle selection highlights, and optional blind mode.
 */
export async function composeRowContactSheet(
  layout: ContactSheetLayoutFile,
  outputPath: string,
  options?: RowContactSheetOptions,
): Promise<ContactSheetResult> {
  if (!layout.rows || layout.rows.length === 0) {
    throw new Error('composeRowContactSheet requires at least one row.');
  }

  const resolvedOutput = resolve(outputPath);
  const baseDir = options?.baseDir ?? process.cwd();
  const bg = options?.bg ?? layout.bg ?? '#0d1015';
  const textColor = options?.textColor ?? '#c9d1dc';
  const mutedTextColor = options?.mutedTextColor ?? '#8b94a3';
  const padding = Math.max(0, Math.round(options?.padding ?? 20));
  const gap = Math.max(0, Math.round(options?.gap ?? 14));
  const captionHeight = Math.max(0, Math.round(options?.captionHeight ?? 20));

  const flatTiles: ContactSheetTile[] = [];
  for (const row of layout.rows) {
    for (const item of row.items) {
      flatTiles.push(item);
    }
  }
  if (flatTiles.length === 0) {
    throw new Error('composeRowContactSheet requires at least one item across rows.');
  }

  let blindMapping: BlindLabelMapping | undefined;
  let blindCaptionByFlatIndex: string[] | undefined;

  if (options?.blind?.enabled) {
    const plan = buildBlindLabelPlan(flatTiles, options.blind, resolvedOutput);
    blindMapping = plan.mapping;
    blindCaptionByFlatIndex = new Array<string>(flatTiles.length);
    for (const entry of plan.mapping.entries) {
      blindCaptionByFlatIndex[entry.originalIndex] = entry.blindLabel;
    }
  }

  interface PreparedRow {
    label: string;
    bg?: string;
    items: PreparedTile[];
    maxItemHeight: number;
    contentWidth: number;
    panelPadX: number;
    panelPadY: number;
  }

  const preparedRows: PreparedRow[] = [];
  let flatIdx = 0;

  for (const row of layout.rows) {
    const rowItems: PreparedTile[] = [];
    for (const item of row.items) {
      const tileForPrep: ContactSheetTile = blindCaptionByFlatIndex
        ? { ...item, label: blindCaptionByFlatIndex[flatIdx] }
        : item;
      flatIdx++;
      rowItems.push(await prepareTile(tileForPrep, { baseDir }));
    }

    const panelPadX = row.bg ? 10 : 0;
    const panelPadY = row.bg ? 8 : 0;
    const maxItemHeight = rowItems.length > 0 ? Math.max(...rowItems.map((it) => it.height)) : 0;
    const contentWidth =
      rowItems.reduce((acc, it) => acc + it.width, 0) +
      Math.max(0, rowItems.length - 1) * gap;

    preparedRows.push({
      label: row.label ?? '',
      bg: row.bg,
      items: rowItems,
      maxItemHeight,
      contentWidth,
      panelPadX,
      panelPadY,
    });
  }

  const hasTitle = Boolean(layout.title);
  const titleHeight = hasTitle ? 32 : 0;
  const rowLabelHeight = 20;
  const rowSpacing = 14;

  const titleMinWidth = layout.title ? Math.ceil(layout.title.length * 9.5) : 0;
  const maxRowWidth = Math.max(
    titleMinWidth,
    ...preparedRows.map((row) =>
      Math.max(row.contentWidth + row.panelPadX * 2, row.label.length * 7),
    ),
  );

  const canvasWidth = Math.max(1, padding * 2 + maxRowWidth);

  let cursorY = padding + titleHeight;
  const composites: OverlayOptions[] = [];
  const bgShapes: string[] = [];
  const textElements: string[] = [];

  if (hasTitle && layout.title) {
    textElements.push(
      `<text x="${padding}" y="${padding + 18}" font-family="Helvetica Neue, Helvetica, Arial, DejaVu Sans, sans-serif" font-size="16" font-weight="600" fill="${escapeXml(textColor)}">${escapeXml(layout.title)}</text>`,
    );
  }

  for (let r = 0; r < preparedRows.length; r++) {
    const row = preparedRows[r]!;
    if (row.label) {
      textElements.push(
        `<text x="${padding}" y="${cursorY + 13}" font-family="Helvetica Neue, Helvetica, Arial, DejaVu Sans, sans-serif" font-size="12" font-weight="500" fill="${escapeXml('#9aa3b2')}">${escapeXml(row.label)}</text>`,
      );
      cursorY += rowLabelHeight;
    }

    const rowBoxHeight = row.panelPadY * 2 + row.maxItemHeight + captionHeight;
    const rowBoxWidth = Math.max(1, row.contentWidth + row.panelPadX * 2);

    if (row.bg) {
      bgShapes.push(
        `<rect x="${padding}" y="${cursorY}" width="${rowBoxWidth}" height="${rowBoxHeight}" rx="3" fill="${escapeXml(row.bg)}"/>`,
      );
    }

    let cursorX = padding + row.panelPadX;
    for (const item of row.items) {
      // Bottom-align items along the row baseline.
      const imgTop = cursorY + row.panelPadY + (row.maxItemHeight - item.height);
      composites.push({
        input: item.buffer,
        left: cursorX,
        top: imgTop,
      });

      if (captionHeight > 0 && item.caption) {
        const capX = cursorX + Math.round(item.width / 2);
        const capY = cursorY + row.panelPadY + row.maxItemHeight + Math.min(captionHeight - 4, 14);
        const safeCaption = escapeXml(truncateLabel(item.caption, Math.max(item.width + 12, 48), 6));
        textElements.push(
          `<text x="${capX}" y="${capY}" text-anchor="middle" font-family="Helvetica Neue, Helvetica, Arial, DejaVu Sans, sans-serif" font-size="11" fill="${escapeXml(mutedTextColor)}">${safeCaption}</text>`,
        );
      }

      cursorX += item.width + gap;
    }

    cursorY += rowBoxHeight + (r < preparedRows.length - 1 ? rowSpacing : 0);
  }

  const canvasHeight = Math.max(1, cursorY + padding);
  const allLayers: OverlayOptions[] = [];

  if (bgShapes.length > 0) {
    const bgSvg =
      `<svg xmlns="http://www.w3.org/2000/svg" width="${canvasWidth}" height="${canvasHeight}" viewBox="0 0 ${canvasWidth} ${canvasHeight}">` +
      bgShapes.join('') +
      '</svg>';
    allLayers.push({ input: Buffer.from(bgSvg, 'utf8'), left: 0, top: 0 });
  }

  allLayers.push(...composites);

  if (textElements.length > 0) {
    const fgSvg =
      `<svg xmlns="http://www.w3.org/2000/svg" width="${canvasWidth}" height="${canvasHeight}" viewBox="0 0 ${canvasWidth} ${canvasHeight}">` +
      textElements.join('') +
      '</svg>';
    allLayers.push({ input: Buffer.from(fgSvg, 'utf8'), left: 0, top: 0 });
  }

  await mkdir(dirname(resolvedOutput), { recursive: true });
  await sharp({
    create: {
      width: canvasWidth,
      height: canvasHeight,
      channels: 4,
      background: parseCssColor(bg),
    },
  })
    .composite(allLayers)
    .png()
    .toFile(resolvedOutput);

  if (blindMapping && options?.blind?.mappingOutputPath) {
    const resolvedMappingPath = resolve(options.blind.mappingOutputPath);
    await mkdir(dirname(resolvedMappingPath), { recursive: true });
    await writeFile(resolvedMappingPath, `${JSON.stringify(blindMapping, null, 2)}\n`, 'utf8');
  }

  return {
    outputPath: resolvedOutput,
    width: canvasWidth,
    height: canvasHeight,
    tileCount: flatTiles.length,
    blindMapping,
  };
}
