import { clamp01 } from './arkitNames.js';
export function smooth(u) {
    const t = clamp01(u);
    return t * t * (3 - 2 * t);
}
export function lerp(a, b, t) {
    return a + (b - a) * t;
}
export function bounded(v, limit = 1) {
    return Number.isFinite(v) ? Math.max(-limit, Math.min(limit, v)) : 0;
}
// Harmonic mean of the neighboring secants. Extrema and missing
// neighbors have zero tangent, so no spline can overshoot a sample.
function tangent(a, b) {
    return a * b > 0 ? (2 * a * b) / (a + b) : 0;
}
export function monotoneCubic(prev, a, b, next, t) {
    const d = b - a;
    return a + d * smooth(t) + t * (1 - t) * ((1 - t) * tangent(a - prev, d) - t * tangent(d, next - b));
}
