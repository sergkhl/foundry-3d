export interface RgbaColor {
    r: number;
    g: number;
    b: number;
    alpha?: number;
}
export declare const MAX_HIGHLIGHT_STROKE_WIDTH = 2;
export declare const DEFAULT_HIGHLIGHT_STROKE_WIDTH = 1.5;
export declare const MIN_HIGHLIGHT_OPACITY = 0.45;
export declare const MAX_HIGHLIGHT_OPACITY = 0.65;
export declare const DEFAULT_HIGHLIGHT_OPACITY = 0.55;
export declare const MAX_HIGHLIGHT_FILL_OPACITY = 0.12;
export declare const DEFAULT_HIGHLIGHT_FILL_OPACITY = 0.06;
export declare const DEFAULT_HIGHLIGHT_COLORS: {
    readonly before: '#e07a70';
    readonly after: '#6bc49c';
    readonly neutral: '#8ab4f8';
};
export declare const DEFAULT_BLIND_SEED = "foundry-3d-blind-v1";
export declare const DEFAULT_BLIND_PREFIX = "Candidate";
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
/**
 * Parses #RGB, #RRGGBB, #RRGGBBAA, rgb(...), or rgba(...) into sharp RGBA.
 */
export declare function parseCssColor(color: string, fallback?: RgbaColor): RgbaColor;
/**
 * Validates and normalizes a selection highlight, enforcing the subtle visual QA
 * invariant: thin strokes (`0 < strokeWidth <= 2`) and semi-transparent opacity
 * (`0.45 <= opacity <= 0.65`), never heavy thick opaque borders.
 */
export declare function validateSelectionHighlight(highlight: SelectionHighlight, defaultRole?: SelectionHighlightRole): ValidatedHighlight;
/**
 * Renders subtle thin semi-transparent selection boxes/circles as a tile-sized SVG overlay.
 */
export declare function buildSelectionHighlightsSvg(tileWidth: number, tileHeight: number, highlights: readonly SelectionHighlight[], defaultRole?: SelectionHighlightRole): string;
/**
 * Deterministically shuffles indices `0..count-1` via SHA-256 keyed Fisher-Yates.
 */
export declare function deterministicBlindPermutation(count: number, seed: string): number[];
/**
 * Composes a clean labeled PNG contact sheet grid from a list of tiles using sharp.
 * Supports subtle thin semi-transparent selection boxes/circles and optional
 * deterministic blind labeling (`Candidate 1..N` + mapping JSON).
 */
export declare function composeContactSheet(tiles: readonly ContactSheetTile[], outputPath: string, options?: ContactSheetOptions): Promise<ContactSheetResult>;
/**
 * Composes a side-by-side Before / After comparison plate, automatically tinting
 * shared pair highlights in muted coral/red on Before and soft emerald/mint on After.
 */
export declare function composeComparisonPlate(pairs: readonly BeforeAfterPair[], outputPath: string, options?: ComparisonPlateOptions): Promise<ContactSheetResult>;
/**
 * Sharp-based row contact-sheet composer.
 * Renders labeled horizontal rows with per-row optional panel background (`row.bg`),
 * per-item height/width scaling, `pixelated: true` nearest-neighbor upscaling,
 * SVG/PNG/JPEG/WebP inputs, subtle selection highlights, and optional blind mode.
 */
export declare function composeRowContactSheet(layout: ContactSheetLayoutFile, outputPath: string, options?: RowContactSheetOptions): Promise<ContactSheetResult>;
export {};
