"""Rasterise seam lines, bonded ceramic panels and woven insignia in pattern space.

The four dyes are independent data, including alpha. Never resize a mask
as a premultiplied RGBA image. Albedo is a neutral reflectance reference.
"""

from __future__ import annotations

import numpy as np
from avatar_rig_kit import _tooling as tools
from avatar_rig_kit.cage_baker import encode_linear_uastc_tint_mask
from patterns import GUTTER, layout
from PIL import Image, ImageDraw, ImageFilter

# R G B A, neutral albedo, occlusion, roughness, metallic, relief
FINISHES = {
    "canvas": (255, 0, 0, 0, 203, 250, 195, 0, 111),
    "shadow": (255, 0, 0, 0, 93, 166, 195, 0, 76),
    "seam": (255, 0, 0, 0, 64, 120, 189, 0, 57),
    "rib": (255, 0, 0, 0, 147, 227, 193, 0, 127),
    "leather": (0, 255, 0, 0, 189, 240, 153, 2, 125),
    "lining": (0, 255, 0, 0, 173, 221, 199, 0, 105),
    "fleece": (72, 183, 0, 0, 161, 208, 215, 0, 101),
    "thread": (216, 0, 0, 39, 228, 240, 170, 0, 139),
    "gold": (0, 0, 255, 0, 234, 248, 97, 184, 153),
    "ceramic": (0, 255, 0, 0, 240, 254, 93, 7, 147),
    "steel": (0, 0, 0, 255, 180, 222, 104, 174, 116),
    "stud": (0, 0, 0, 255, 222, 246, 85, 162, 164),
    "inset": (0, 0, 0, 255, 86, 124, 146, 166, 77),
    "sole": (255, 0, 0, 0, 56, 186, 224, 0, 67),
    "satin": (0, 255, 0, 0, 234, 253, 99, 9, 154),
}


class Chart:
    """Paint on a normalized chart with line widths in desktop texels."""

    def __init__(self, item, name, shape):
        x0, y0, x1, y1 = shape
        self.item, self.name = item, name
        self.w, self.h = x1 - x0, y1 - y0
        self.x0, self.y0 = GUTTER, 0 if name == "cloth" else GUTTER
        self.sx, self.sy = self.w - 2 * self.x0, self.h - 2 * self.y0
        self.img = Image.new("L", (2 * self.w, 2 * self.h))
        self.draw = ImageDraw.Draw(self.img)

    @staticmethod
    def ink(code):
        return list(FINISHES).index(code)

    def coord(self, x, y):
        return (round((self.x0 + self.sx * x) * 2), round((self.y0 + self.sy * y) * 2))

    def fill(self, code):
        self.draw.rectangle((0, 0, 2 * self.w, 2 * self.h), fill=self.ink(code))

    def line(self, points, code, width=1.6):
        self.draw.line(
            [self.coord(*p) for p in points], fill=self.ink(code), width=round(width * 2), joint="curve"
        )

    def poly(self, points, code):
        self.draw.polygon([self.coord(*p) for p in points], fill=self.ink(code))

    def circle(self, x, y, r, code, border=None, width=1):
        box = [self.coord(x - r, y - r), self.coord(x + r, y + r)]
        self.draw.ellipse(
            box, self.ink(code), None if border is None else self.ink(border), width=round(width * 2)
        )

    def plate(self, points, code="ceramic", rim=5):
        self.line([*points, points[0]], "seam", rim)
        self.poly(points, code)

    def screw(self, x, y, r=0.008):
        self.circle(x, y, r, "stud", "inset")
        self.line([(x - r * 0.4, y + r * 0.4), (x + r * 0.4, y - r * 0.4)], "seam", 1)

    def bar(self, v, code, width=1.5):
        self.line([(-0.1, v), (1.1, v)], code, width)

    def crest(self, cx, cy, r, flip=False):
        """Eight-point compass, broken horizon and double-ring patch."""
        sy = -1 if flip else 1

        def local(x, y):
            return cx + r * x, cy + sy * r * y

        ground = "lining" if self.item == "survey-cloak" else "shadow"
        self.circle(cx, cy, r, ground, "gold", max(1.5, r * self.sx * 0.043))
        self.circle(cx, cy, r * 0.875, ground, "steel", max(1, r * self.sx * 0.023))
        for phi in np.arange(0, 2 * np.pi, np.pi / 4):
            dx, dy = np.sin(phi), np.cos(phi)
            self.line([local(dx * d, dy * d) for d in (0.69, 0.84)], "gold", max(1, r * self.sx * 0.025))
        self.poly(
            [
                local(*p)
                for p in [
                    (0, -0.78),
                    (0.14, -0.16),
                    (0.65, 0),
                    (0.14, 0.14),
                    (0, 0.7),
                    (-0.14, 0.14),
                    (-0.65, 0),
                    (-0.14, -0.16),
                ]
            ],
            "gold",
        )
        self.poly([local(*p) for p in [(-0.15, -0.16), (0, -0.78), (0, -0.13), (-0.65, 0)]], "steel")
        self.circle(cx, cy, r * 0.155, "gold", ground, max(1, r * self.sx * 0.035))

    def finish(self):
        """Bleed the chart, then derive normal relief from the painted construction."""
        codes = np.asarray(self.img)
        xi = np.clip(np.arange(self.w * 2), 2 * self.x0, 2 * (self.w - self.x0) - 1)
        yi = np.clip(np.arange(self.h * 2), 2 * self.y0, 2 * (self.h - self.y0) - 1)
        codes = codes[yi[:, None], xi]
        pixels = np.array(list(FINISHES.values()), np.float32)[codes]
        pixels = pixels.reshape(self.h, 2, self.w, 2, 9).mean((1, 3))
        dye = pixels[:, :, :4]
        height = pixels[:, :, 8]
        grey = pixels[:, :, 4]
        orm = pixels[:, :, 5:8]
        # Subtle directional yarn, leather tooth and machined ribs. Leave
        # white reflectance untouched, including the edges of plates.
        y, x = np.indices(grey.shape)
        fibre = (orm[:, :, 1] > 165) & (dye[:, :, 0] > 128)
        weave = np.cos((x + y) * 1.85) + 0.58 * np.sin((x - 2 * y) * 2.4)
        if self.item == "tech-jacket":
            weave *= 1.94
            orm[:, :, 1] = np.where(fibre, 206 + 2.2 * weave, orm[:, :, 1])
        if self.item == "ceramic-suit" and self.name in ("cuff", "sleeve", "body", "leg", "seat", "boot"):
            weave += 7 * np.sin((y + 0.004 * x) * 1.27)
        if self.name == "cuff" and self.item == "tshirt":
            weave = 6 * np.sin(x * 2.4)
        # Soft radial tension from the underarm and rolled, diagonal
        # compression along the tuck. These folds do not cross the seams.
        u = (x - self.x0) / self.sx
        v = (y - self.y0) / self.sy
        if self.name == "body" and self.item == "tshirt":
            d = u - 0.5
            tension = np.exp(-19 * d * d) * np.exp(-8 * (v - 0.52) ** 2)
            pleats = np.sin(79 * d + 5 * np.sin(8 * v + 2 * d)) + 0.5 * np.sin(121 * d - 7 * v)
            tuck = v + 0.7 * d - 0.22 * np.cos(6.5 * d) + 0.05 * np.sin(20 * d + 3 * v)
            folds = 46 * np.sin(35 * tuck) * np.exp(-18 * (v - 0.87) ** 2 - 18 * d * d)
            height += (folds * 1.25 + tension * pleats * 29) * fibre
            grey += (folds * 0.49 + tension * pleats * 9) * fibre
        if self.item == "tech-jacket" and self.name in ("body", "sleeve"):
            if self.name == "body":
                stress = v - 0.35 * np.sin(13 * u)
                ridge = np.sin(53 * stress) * np.exp(-28 * (v - 0.78) ** 2)
            else:
                stress = v + 0.063 * np.sin(u * 7.8) + 0.008 * np.sin(22 * u + 3 * v)
                ridge = np.sin(112 * stress) * np.exp(-95 * (v - 0.534) ** 2)
            height += 22 * ridge * fibre
            grey += 8 * ridge * fibre
        if self.item == "survey-cloak":
            # A staggered twill. Keep both thread directions wider than a
            # texel so that the normal survives the half-size mobile atlas.
            warp = np.sin(1.41 * x + 0.42 * np.sin(1.05 * y))
            weft = np.cos(1.29 * y + 0.32 * np.sin(1.14 * x))
            twill = 0.5 + 0.5 * np.cos(0.83 * x - 0.62 * y)
            yarn = warp * twill + weft * (1 - twill)
            tooth = np.sin(0.186 * x + 0.42 * y) * np.cos(0.32 * x - 0.15 * y)
            weave = 5.9 * yarn + 2.2 * tooth
            orm[:, :, 1] = np.where(fibre, 217 + 9 * yarn + 6 * tooth, orm[:, :, 1])
            if self.name == "cloth":
                from cloak import TRAIN_U

                # Long flutes, narrower ripples where the cloth gathers
                # under the arms, a softer turn at the lower binding.
                # Space the ridges by gore, independent of UV resolution.
                u = np.interp(u, TRAIN_U, np.linspace(0, 1, len(TRAIN_U)))
                sweep = u + 0.012 * np.cos(4 * v - 9 * u) + 0.004 * np.sin(9 * v + 15 * u)
                phase = 45.5 * sweep + 1.5 * np.sin(10 * u)
                trough = np.maximum(0, -np.cos(phase + 0.16 * np.sin(7 * v))) ** 3
                wave = np.cos(phase) + 0.41 * np.sin(1.93 * phase + 0.48)
                flutes = 53 * wave - 19 * trough + 10 * np.sin(123 * sweep + 2 * np.cos(13 * u))
                height += flutes * fibre * (1 - 0.68 * v**8)
                # Low, broad self-shadows in the valleys, kept clear of
                # the stitched binding and the sewn shoulder edge.
                fall = (1 - v**3) * np.minimum(1, 36 * np.minimum(u, 1 - u)).clip(0, 1)
                tuck = u + 0.008 * np.cos(4.5 * v - 15.0 * u) - 0.017 * (1 - v) ** 2
                flute = np.maximum(0, -np.cos(76 * tuck + 1.2 * np.cos(16 * u))) ** 9
                stress = (0.68 + 0.32 * np.sin(4 * v + 10 * u)) * fall
                deep = (trough * 0.99 + 0.69 * stress * flute).clip(0, 1)
                height -= (56 * deep + 18 * flute) * fall * fibre
                grey += (wave * 21 - 102 * deep * (0.52 + 0.48 * fall) - 23 * stress - 19 * v**5) * fibre
                orm[:, :, 0] -= 59 * deep * fibre
            if self.name == "mantle":
                # Bias gathers fan out from the collar towards the arm
                # opening. Ease out the relief before crossing the piping.
                bias = v - 0.047 * np.sin(5.6 * u - v) - 0.18 * u
                stress = np.exp(-12 * (u - 0.62) ** 2 - 21 * (v - 0.78) ** 2)
                tucks = np.cos(53 * bias) + 0.58 * np.cos(95 * bias + 1.21)
                tucks -= np.maximum(0, -np.cos(52 * bias + 0.92)) ** 5
                back = np.cos(34 * u + 4 * v + 0.67 * np.sin(10 * u)) * np.exp(-44 * (v - 0.17) ** 2)
                height += (53 * stress * tucks + 39 * back) * fibre
                valley = np.maximum(0, -back) ** 2
                valley += np.maximum(0, -tucks) * stress * 0.28
                grey += (23 * stress * tucks + 13 * back - 73 * valley) * fibre
                orm[:, :, 0] -= 29 * valley * fibre
            if self.name == "lapel":
                # A fine folded edge and top-stitch. Measure across
                # the turn so the thread stays level on the bias.
                depth = 160 * (1 - v)
                crest = np.exp(-(((depth - 2.5) / 2.4) ** 2))
                seam = np.exp(-(((depth - 7.0) / 1.55) ** 2))
                height += (48 * crest - 55 * seam) * fibre
                grey += (8 * crest - 46 * seam) * fibre
                orm[:, :, 0] -= 31 * seam * fibre
            if self.name == "facing":
                fold = np.exp(-(((v - 0.163) / 0.036) ** 2))
                turn = np.exp(-(((v - 0.062) / 0.078) ** 2))
                height += (27 * turn - 26 * fold) * fibre
                grey += (5 * turn - 18 * fold) * fibre
            if self.name == "hood":
                # Pull several diagonal creases out from the centre seam.
                ridge = v + 0.16 * np.cos(17 * u + 0.91 * v) - 0.04 * np.sin(32 * u - 4 * v)
                fall = np.exp(-44 * (u - 0.5) ** 2 - 6 * (v - 0.72) ** 2)
                crease = np.sin(19 * ridge) + 0.54 * np.sin(31 * ridge + 0.87)
                height += 44 * fall * crease * fibre
                roll = np.exp(-(((v - 0.447 - 0.033 * np.sin(15 * u)) / 0.062) ** 2))
                fold = np.exp(-(((v - 0.715 - 0.028 * np.cos(24 * u)) / 0.062) ** 2))
                valley = (roll * 0.73 + fold * 0.88 + 0.71 * fall * np.maximum(-crease, 0)).clip(0, 1)
                height -= 28 * valley * fibre
                grey += (30 * fall * crease - 115 * valley) * fibre
                grey[fibre] = np.maximum(grey[fibre], 63)
                orm[:, :, 0] -= 55 * valley * fibre
        if self.item == "field-pants" and self.name == "leg":
            press = np.sin(107 * v + 7 * np.sin(9 * u) + 3 * np.cos(22 * u)) * np.exp(-45 * (v - 0.4) ** 2)
            height += press * 29 * fibre
            grey += press * 16 * fibre
        if self.item == "ceramic-suit":
            brushed = (dye[:, :, 2] > 210) | (dye[:, :, 3] > 218)
            tooth = np.sin(1.7 * y + 0.2 * np.cos(0.38 * x)) + 0.48 * np.sin(2.24 * y)
            orm[:, :, 1] += brushed * (tooth * 6)
            grey += tooth * brushed * 3
        grey += weave * fibre
        smoothed = np.asarray(
            Image.fromarray(height.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.15)),
            float,
        )
        dy, dx = np.gradient(smoothed + weave * fibre * 0.84)
        n = tools.unit(np.stack((-dx, dy, np.full_like(dx, 34)), axis=-1))
        return (
            np.concatenate([dye, grey[:, :, None], orm, 127.5 + 127.5 * n], axis=-1)
            .clip(0, 255)
            .round()
            .astype(np.uint8)
        )


def chest(c):
    # This chart belongs to the underlayer. Leave the throat, sternum
    # channel and the space between the spinal scales dark at grazing angles.
    for s in (-1, 1):

        def seam(points, code, width=2, s=s):
            c.line([(0.5 + s * u, v) for u, v in points], code, width)

        def plate(points, code, s=s):
            c.plate([(0.5 + s * u, v) for u, v in points], code, 3)

        # Reinforced webbing turns over the shoulder and into a recess
        # under the blade. The hard buckle covers the forward end.
        plate(
            [
                (0.108, 0.025),
                (0.136, 0.006),
                (0.305, 0.006),
                (0.348, 0.014),
                (0.398, 0.098),
                (0.367, 0.168),
                (0.313, 0.115),
                (0.293, 0.074),
                (0.179, 0.074),
                (0.161, 0.141),
                (0.111, 0.124),
            ],
            "shadow",
        )
        seam([(0.128, 0.038), (0.145, 0.013), (0.296, 0.013), (0.344, 0.021), (0.384, 0.097)], "steel", 3.1)
        seam([(0.188, 0.062), (0.232, 0.066), (0.284, 0.066), (0.304, 0.079), (0.32, 0.103)], "steel", 2)
        plate(
            [
                (0.133, 0.077),
                (0.13, 0.038),
                (0.146, 0.02),
                (0.295, 0.02),
                (0.337, 0.029),
                (0.376, 0.092),
                (0.36, 0.117),
                (0.325, 0.074),
                (0.313, 0.053),
                (0.176, 0.054),
                (0.153, 0.088),
            ],
            "satin",
        )
        for x in (0.186, 0.305):
            seam([(x - 0.004, 0.015), (x + 0.004, 0.064)], "seam", 5.4)
            seam([(x - 0.004, 0.018), (x + 0.004, 0.061)], "steel", 2.9)
        seam([(0.262, 0.047), (0.223, 0.047), (0.214, 0.04)], "gold", 2.4)
        seam([(0.376, 0.03), (0.406, 0.079), (0.448, 0.094), (0.5, 0.094)], "seam", 6)
        seam([(0.376, 0.028), (0.406, 0.077), (0.448, 0.092), (0.5, 0.092)], "steel", 2)
        # Small intercostal scales protect the exposed side seams.
        for row in range(4):
            v = 0.334 + row * 0.124
            w = 0.175 - row * 0.003
            plate(
                [(0.126, v + 0.036), (w, v), (0.198, v + 0.044), (0.184, v + 0.1), (0.131, v + 0.12)], "inset"
            )
            seam([(0.136, v + 0.045), (w, v + 0.01), (0.19, v + 0.045)], "steel", 1.8)
            plate([(0.38, v + 0.047), (0.318, v), (0.3, v + 0.066), (0.367, v + 0.123)], "steel")
            seam([(0.328, v + 0.029), (0.366, v + 0.066)], "inset", 2.4)
        for x in (0.207, 0.272):
            seam([(x, 0.321), (x + 0.022, 0.434), (x - 0.008, 0.74), (x, 0.862)], "seam", 5)
        seam([(0.468, 0.081), (0.469, 0.428), (0.475, 0.843)], "steel", 3)
        seam([(0.044, 0.166), (0.007, 0.245), (0.004, 0.547)], "seam", 8)
        for v in (0.395, 0.531, 0.66, 0.776):
            seam([(0.228, v), (0.256, v + 0.041)], "steel", 2)
    c.bar(0.877, "seam", 9)
    c.bar(0.985, "gold", 2)
    for x in np.arange(0.06, 0.99, 0.125):
        c.plate([(x - 0.019, 0.9), (x + 0.019, 0.9), (x + 0.014, 0.979), (x - 0.014, 0.979)], "steel", 2)
    c.plate(
        [(0.448, 0.885), (0.552, 0.885), (0.561, 0.953), (0.529, 0.993), (0.471, 0.993), (0.439, 0.953)],
        "ceramic",
    )
    c.plate([(0.466, 0.907), (0.534, 0.907), (0.529, 0.968), (0.471, 0.968)], "steel", 3)
    c.line([(0.482, 0.915), (0.5, 0.952), (0.518, 0.915)], "gold", 3)


def engineering(c):
    """Glazed surfaces share a neutral base with separate engraved inlays."""
    c.fill("ceramic")
    if c.name == "greave":
        for s in (-1, 1):

            def side(path, s=s):
                return [(0.5 + s * x, y) for x, y in path]

            rail = side([(0.411, 0.026), (0.284, 0.229), (0.221, 0.706), (0.27, 0.818), (0.474, 0.918)])
            c.line(rail, "inset", 3.4)
            c.line(
                side([(0.404, 0.026), (0.273, 0.222), (0.213, 0.708), (0.263, 0.822), (0.466, 0.918)]),
                "steel",
                1.7,
            )
            c.line(side([(0.16, 0.032), (0.078, 0.139), (0.041, 0.527)]), "steel", 1.75)
            c.line(side([(0.001, 0.886), (0.151, 0.818), (0.169, 0.782)]), "inset", 5.6)
            c.line(side([(0.001, 0.885), (0.15, 0.817)]), "gold", 2.6)
            c.poly(
                side([(0.393, 0.757), (0.302, 0.694), (0.388, 0.352), (0.5, 0.206), (0.5, 0.682)]), "inset"
            )
            for k in range(3):
                c.line(side([(0.383, 0.705 - k * 0.044), (0.456, 0.67 - k * 0.041)]), "steel", 3)
            for pt in side([(0.391, 0.854), (0.298, 0.143)]):
                c.screw(*pt, 0.013)
    elif c.name in ("claw", "spine"):
        if c.name == "claw":
            c.line([(0.085, 0.216), (0.381, 0.318), (0.617, 0.318), (0.923, 0.216)], "inset", 4.1)
            c.line([(0.407, 0.321), (0.596, 0.321)], "gold", 2.6)
            c.line([(0.081, 0.75), (0.379, 0.89), (0.634, 0.89), (0.932, 0.75)], "steel", 2.2)
            for u in (0.115, 0.885):
                c.screw(u, 0.537, 0.018)
        else:
            c.line([(0.055, 0.739), (0.367, 0.858), (0.645, 0.858), (0.949, 0.739)], "inset", 2.65)
            c.line([(0.382, 0.858), (0.618, 0.858)], "steel", 1.65)
            for u in (0.097, 0.903):
                c.screw(u, 0.192, 0.019)
    elif c.name == "pelvis":
        c.line([(0.062, 0.095), (0.786, 0.124), (0.91, 0.333), (0.964, 0.478)], "steel", 2.1)
        c.line([(0.255, 0.767), (0.535, 0.685), (0.889, 0.678)], "inset", 3.8)
        c.line([(0.327, 0.756), (0.536, 0.699), (0.861, 0.694)], "gold", 1.9)
        for u in (0.148, 0.86):
            c.screw(u, 0.288, 0.014)
    elif c.name == "thigh":
        c.line([(0.083, 0.03), (0.249, 0.274), (0.216, 0.724), (0.073, 0.892)], "inset", 4)
        c.line([(0.305, 0.059), (0.407, 0.145), (0.741, 0.145), (0.94, 0.093)], "steel", 2.6)
        c.line([(0.294, 0.755), (0.421, 0.841), (0.752, 0.841), (0.969, 0.72)], "inset", 3.4)
        c.line([(0.298, 0.782), (0.424, 0.86), (0.751, 0.86), (0.943, 0.749)], "gold", 2.2)
        for u in (0.164, 0.887):
            c.screw(u, 0.47, 0.018)
        c.line([(0.576, 0.089), (0.742, 0.089)], "gold", 3)
    elif c.name in ("truss", "shield"):
        c.line([(0.061, 0.134), (0.222, 0.068), (0.789, 0.068), (0.944, 0.134)], "steel", 2.8)
        for s in (-1, 1):

            def point(x, y, s=s):
                return (0.5 + s * x, y)

            if c.name == "shield":
                c.line([point(0.339, 0.174), point(0.237, 0.337), point(0.188, 0.876)], "inset", 3.2)
                c.line([point(0.327, 0.166), point(0.219, 0.32), point(0.178, 0.864)], "steel", 1.35)
                c.poly([point(0.39, 0.599), point(0.245, 0.875), point(0.448, 0.759)], "steel")
            else:
                c.line([point(0.327, 0.225), point(0.412, 0.355), point(0.46, 0.69)], "steel", 2.1)
            c.screw(*point(0.364, 0.218), 0.015)
        c.line([(0.085, 0.773), (0.335, 0.903), (0.665, 0.903), (0.915, 0.773)], "inset", 3.4)
        c.line([(0.218, 0.859), (0.335, 0.908), (0.665, 0.908), (0.782, 0.859)], "gold", 4.1)


def arms(c):
    c.plate([(0.268, 0.012), (0.732, 0.012), (0.739, 0.068), (0.655, 0.086), (0.345, 0.086), (0.261, 0.068)])
    c.line([(0.287, 0.052), (0.385, 0.076), (0.615, 0.076), (0.713, 0.052)], "inset", 2.2)
    # Dark receiver under the overlapping shoulder cap.
    c.plate(
        [
            (0.202, 0.14),
            (0.29, 0.102),
            (0.71, 0.102),
            (0.798, 0.14),
            (0.764, 0.213),
            (0.631, 0.242),
            (0.5, 0.246),
            (0.369, 0.242),
            (0.236, 0.213),
        ],
        "shadow",
        3,
    )
    c.line([(0.22, 0.192), (0.34, 0.226), (0.5, 0.235), (0.66, 0.226), (0.78, 0.192)], "steel", 3.7)
    # Leave a dark joint around the separate bicep guard.
    c.plate(
        [
            (0.281, 0.266),
            (0.50, 0.293),
            (0.719, 0.266),
            (0.688, 0.334),
            (0.647, 0.382),
            (0.353, 0.382),
            (0.312, 0.334),
        ],
        "shadow",
        3,
    )
    c.line([(0.31, 0.36), (0.369, 0.391), (0.631, 0.391), (0.69, 0.36)], "inset", 3.5)
    c.plate(
        [
            (0.18, 0.65),
            (0.34, 0.581),
            (0.67, 0.581),
            (0.89, 0.659),
            (0.785, 0.872),
            (0.69, 0.92),
            (0.32, 0.92),
            (0.23, 0.852),
        ]
    )
    c.plate(
        [(0.365, 0.632), (0.445, 0.601), (0.592, 0.601), (0.659, 0.652), (0.598, 0.854), (0.405, 0.854)],
        "ceramic",
        3,
    )
    c.line([(0.421, 0.836), (0.566, 0.836), (0.612, 0.806)], "gold", 3)
    for x in (0.35, 0.65):
        c.screw(x, 0.69)
    c.bar(0.929, "inset", 5)
    c.bar(0.941, "gold", 3)
    c.bar(0.964, "steel", 5)


def legs(c):
    if c.item == "ceramic-suit":
        # Front centre of the saddle chart is u=17/28. Split the
        # patella from the thigh so a flexing knee keeps its dark inset.
        c.plate(
            [
                (0.312, 0.17),
                (0.468, 0.212),
                (0.602, 0.252),
                (0.762, 0.267),
                (0.817, 0.307),
                (0.783, 0.53),
                (0.632, 0.624),
                (0.510, 0.594),
                (0.387, 0.532),
                (0.282, 0.414),
            ]
        )
        c.plate(
            [(0.338, 0.207), (0.468, 0.246), (0.487, 0.407), (0.435, 0.521), (0.326, 0.428)], "ceramic", 4
        )
        c.line([(0.488, 0.26), (0.586, 0.289), (0.747, 0.303), (0.792, 0.327)], "steel", 2.4)
        c.line([(0.511, 0.578), (0.632, 0.608), (0.770, 0.526)], "gold", 3)
        c.plate([(0.146, 0.284), (0.226, 0.225), (0.263, 0.39), (0.203, 0.53), (0.147, 0.474)], "steel", 3)
        c.plate(
            [
                (0.413, 0.717),
                (0.509, 0.669),
                (0.697, 0.669),
                (0.801, 0.724),
                (0.779, 0.848),
                (0.712, 0.892),
                (0.602, 0.928),
                (0.473, 0.875),
            ]
        )
        c.line([(0.437, 0.742), (0.595, 0.773), (0.769, 0.746)], "inset", 3.4)
        c.line([(0.496, 0.857), (0.605, 0.902), (0.709, 0.874)], "gold", 2.3)
        for x, y in ((0.354, 0.245), (0.752, 0.33), (0.613, 0.557), (0.462, 0.79), (0.744, 0.789)):
            c.screw(x, y, 0.009)
    else:
        # Double welt, lateral pocket flap, turned inseam and knee pleats.
        for x in (0.106, 0.412, 0.44):
            c.line([(x, 0.0), (x + 0.02, 0.16), (x - 0.01, 0.54), (x + 0.022, 1)], "shadow", 3)
            c.line([(x + 0.007, 0), (x + 0.027, 0.16), (x, 0.54), (x + 0.029, 1)], "thread", 1)
        c.plate([(0.383, 0.135), (0.65, 0.18), (0.656, 0.333), (0.597, 0.367), (0.419, 0.335)], "canvas", 4)
        c.plate([(0.381, 0.127), (0.671, 0.167), (0.643, 0.222), (0.484, 0.22), (0.39, 0.189)], "rib", 3)
        c.screw(0.548, 0.197, 0.011)
        for i in range(3):
            y = 0.377 + i * 0.042
            c.line([(0.509, y), (0.689, y + 0.024), (0.789, y + 0.025), (0.916, y + 0.014)], "shadow", 3)
            c.line(
                [(0.51, y + 0.007), (0.704, y + 0.032), (0.783, y + 0.032), (0.91, y + 0.022)], "thread", 1.5
            )
        c.line([(0.453, 0.073), (0.494, 0.084)], "gold", 3)


def boot(c):
    guard = "ceramic" if c.item == "ceramic-suit" else "leather"
    c.poly([(-0.1, -0.1), (1.1, -0.1), (1.1, 0.151), (-0.1, 0.151)], "sole")
    for x in np.arange(0.014, 1, 0.043):
        c.line([(x, -0.04), (x + 0.019, 0.077)], "seam", 4)
    c.bar(0.114, "inset", 4)
    c.bar(0.144, "steel", 2)
    c.plate(
        [(0.24, 0.16), (0.76, 0.16), (0.704, 0.261), (0.552, 0.326), (0.448, 0.326), (0.296, 0.261)], guard
    )
    c.line([(0.311, 0.25), (0.446, 0.307), (0.55, 0.307), (0.69, 0.25)], "thread", 1.6)
    for s in (-1, 1):
        c.line([(0.5 + 0.2 * s, 0.261), (0.5 + 0.131 * s, 0.394), (0.5 + 0.19 * s, 0.56)], "steel", 3)
        for i in range(4):
            y = 0.357 + i * 0.038
            c.screw(0.5 + 0.11 * s, y, 0.012)
            c.line([(0.5 + 0.105 * s, y), (0.5 - 0.102 * s, y + 0.031)], "thread", 3)
    c.plate(
        [
            (0.229, 0.663),
            (0.327, 0.591),
            (0.673, 0.591),
            (0.771, 0.663),
            (0.707, 0.89),
            (0.5, 0.946),
            (0.293, 0.89),
        ],
        guard,
    )
    c.line(
        [(0.305, 0.659), (0.498, 0.701), (0.695, 0.659)], "gold" if c.item == "ceramic-suit" else "shadow", 2
    )
    c.bar(0.929, "seam", 3)
    if c.item == "ceramic-suit":
        # Recesses for the two quarters. These outlines remain visible
        # when the mobile last carries the side guards in its own atlas.
        for side in (-1, 1):

            def sole(points, side=side):
                return [(u if side > 0 else 1 - u, v) for u, v in points]

            c.plate(
                sole(
                    [
                        (0.02, 0.16),
                        (0.286, 0.16),
                        (0.272, 0.291),
                        (0.287, 0.385),
                        (0.25, 0.462),
                        (0.17, 0.484),
                        (0.049, 0.323),
                    ]
                ),
                "ceramic",
                3.6,
            )
            c.line(sole([(0.05, 0.285), (0.128, 0.335), (0.255, 0.316)]), "steel", 2.6)
            c.line(sole([(0.093, 0.291), (0.144, 0.323), (0.227, 0.308)]), "gold", 1.7)
            c.screw(*sole([(0.177, 0.39)])[0], 0.019)
            c.plate(
                sole(
                    [
                        (0.072, 0.692),
                        (0.131, 0.654),
                        (0.186, 0.736),
                        (0.161, 0.89),
                        (0.093, 0.921),
                        (0.05, 0.845),
                    ]
                ),
                "ceramic",
                3,
            )
            c.line(sole([(0.119, 0.704), (0.147, 0.781), (0.114, 0.894)]), "inset", 2.4)


def jacket(c):
    if c.name == "zip":
        c.fill("canvas")
        for u in (0.095, 0.905):
            c.line([(u, 0), (u, 1)], "shadow", 9)
            for v in np.arange(0, 1, 0.013):
                c.line([(u, v), (u, v + 0.006)], "thread", 3.5)
        c.line([(0.5, 0), (0.5, 1)], "seam", 123)
        for v in np.arange(0, 1, 0.009):
            for a, b, dv in ((0.379, 0.519, 0), (0.621, 0.495, 0.0045)):
                c.line([(a, v + dv), (b, v + dv + 0.001)], "steel", 2.8)
                c.line([(a, v + dv), (b, v + dv + 0.001)], "stud", 0.9)
    elif c.name == "body":
        for s in (-1, 1):

            def pts(steps, s=s):
                return [(0.5 + x * s, y) for x, y in steps]

            from jacket import BACK, FRONT

            c.plate(pts(FRONT), "satin", 4)
            c.plate(pts(BACK), "satin", 4)
            c.line(pts([(0.095, 0.28), (0.131, 0.482), (0.107, 0.795), (0.135, 0.94)]), "seam", 5)
            c.line(pts([(0.10, 0.279), (0.137, 0.48), (0.113, 0.795), (0.141, 0.95)]), "thread", 2)
            c.plate(
                pts([(0.042, 0.34), (0.101, 0.316), (0.124, 0.481), (0.105, 0.512), (0.05, 0.522)]), "rib", 3
            )
            c.line(pts([(0.043, 0.389), (0.11, 0.365)]), "leather", 5)
            c.line(pts([(0.1, 0.659), (0.034, 0.834)]), "seam", 8)
            c.line(pts([(0.1, 0.659), (0.034, 0.834)]), "steel", 3)
            c.line(pts([(0.102, 0.659), (0.11, 0.716)]), "gold", 4)
            c.line(pts([(0.375, 0.26), (0.409, 0.44), (0.387, 0.91)]), "seam", 4)
        c.bar(0.929, "shadow", 6)
        c.bar(0.939, "satin", 4)
        c.bar(0.95, "seam", 3)
        for x in np.arange(0, 1, 0.009):
            c.line([(x, 0.983), (x + 0.005, 0.983)], "thread", 1.4)
        c.crest(0.579, 0.433, 0.019)
    else:
        c.plate(
            [(0.267, 0), (0.733, 0), (0.818, 0.148), (0.657, 0.232), (0.343, 0.232), (0.182, 0.148)],
            "satin",
        )
        c.line([(0.21, 0.182), (0.36, 0.246), (0.64, 0.246), (0.79, 0.182)], "gold", 2.5)
        c.plate([(0.355, 0.289), (0.64, 0.289), (0.636, 0.405), (0.554, 0.439), (0.355, 0.425)], "rib", 4)
        c.line([(0.361, 0.318), (0.641, 0.318)], "steel", 3)
        c.plate(
            [(0.257, 0.63), (0.452, 0.659), (0.567, 0.626), (0.66, 0.682), (0.612, 0.831), (0.316, 0.831)],
            "rib",
        )
        for v in (0.839, 0.873, 0.93):
            c.bar(v, "leather", 6)
        c.bar(0.947, "gold", 2.5)


def facing(c):
    """Turn the lapel in millimetres, keeping its stitched edge below the knee."""
    from cloak import TOGGLES

    def oval(x, y, rx, ry, code):
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        c.poly(np.c_[x + rx * np.cos(a), y + ry * np.sin(a)], code)

    # The top four buttons stand proud. Use flush snaps on the part of
    # the placket that folds over the raised knee to avoid snagging it.
    c.bar(0.012, "lining", 2.1)
    c.bar(0.028, "thread", 1)
    c.bar(0.144, "rib", 1.2)
    for u in np.arange(0, 1, 0.016):
        c.line([(u, 0.129), (u + 0.008, 0.129)], "thread", 1.2)
    for i, (u, v) in enumerate(TOGGLES):
        size = 1.0 if i < 6 else 0.8
        c.line([(u, 0.021), (u, v)], "lining", 2.7)
        c.line([(u, 0.025), (u, v)], "thread", 1.1)
        for radius, code in ((10, "lining"), (8, "steel"), (6, "inset"), (4, "gold"), (2, "steel")):
            oval(u, v, size * radius / 840, size * radius / 190, code)
            if i < 4:
                break


def cloak_hem(c):
    """Fine edge binding, paired stitch lines and recessed metal snaps."""
    from cloak import TRAIN_U

    phi = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    for s in (1, -1):
        origin = 0 if s == 1 else 1

        def offset(mm, v, direction=s, start=origin):
            return start + direction * TRAIN_U[1] * mm / (134 + 37 * v)

        for distance, cloth, width in ((2.3, "lining", 1.9), (5.4, "thread", 1.1), (27, "rib", 1.1)):
            c.line([(offset(distance, 0), 0), (offset(distance, 1), 1)], cloth, width)
        for y in np.arange(0.025, 1, 0.016):
            x = offset(24.5, y)
            c.line([(x, y), (x, y + 0.008)], "thread", 1.1)
        for y in (0.93, 0.73, 0.53, 0.33, 0.13):
            c.line([(offset(4, y), y), (offset(14.8, y), y)], "lining", 4.3)
            for radius, code in (
                (9, "lining"),
                (7.7, "steel"),
                (5.5, "inset"),
                (3.8, "gold"),
                (1.8, "steel"),
            ):
                c.poly(np.c_[offset(14.8 + radius * np.cos(phi), y), y + radius / 477 * np.sin(phi)], code)
    c.bar(0.004, "lining", 3.5)
    c.bar(0.011, "thread", 1.5)
    c.bar(0.019, "rib", 1.1)


def fabric(c):
    if c.name == "body" and c.item == "tshirt":
        for s in (-1, 1):
            x = 0.5 + 0.243 * s
            c.line([(x, 0.329), (x + s * 0.006, 0.943)], "shadow", 2)
            c.line([(x + 0.004, 0.332), (x + s * 0.006 + 0.004, 0.943)], "thread", 1)
            c.line([(0.5 + s * 0.15, 0.05), (0.5 + s * 0.089, 0.07), (0.5 + s * 0.056, 0.087)], "rib", 2)
    elif c.name == "facing":
        facing(c)
    elif c.name == "lapel":
        c.bar(0.995, "rib", 1.9)
        c.bar(0.98, "thread", 1.4)
        for u in np.arange(0.005, 1, 0.016):
            c.line([(u, 0.951), (u + 0.008, 0.951)], "rib", 1.1)
    elif c.name == "cloth":
        cloak_hem(c)
    elif c.name == "hood":
        c.line([(0.5, 0), (0.499, 0.52), (0.5, 1)], "rib", 3)
        c.line([(0.505, 0), (0.504, 0.52), (0.505, 1)], "thread", 1.5)
        c.bar(0.023, "lining", 4)
        c.bar(0.174, "rib", 3)
        c.bar(0.937, "thread", 1.7)
        c.bar(0.045, "thread", 1.5)
    elif c.name == "sleeve":
        if c.item == "tshirt":
            for v in (0.392, 0.405):
                c.bar(v, "rib", 1.5)
        for x in (0.021, 0.979):
            c.line([(x, 0), (x, 1)], "rib", 3)
    elif c.name == "seat" or c.item == "field-pants":
        for x in (0.25, 0.5, 0.75):
            c.line([(x, 0.0), (x, 1)], "shadow", 4)
        c.line([(0.501, 0.345), (0.533, 0.414), (0.528, 0.769), (0.502, 0.843)], "rib", 3)


def piping(c):
    """Curved braid sewn around the shoulder in the same local chart as the patch."""
    t = np.linspace(0, 2 * np.pi, 320, endpoint=False)
    # A high arched shoulder seam turns under the compass and runs
    # around the back of the sleeve. The full loop is in a single island.
    y = -14 - 96 * np.cos(t) - 7 * np.cos(2 * t)
    x = 49 + 124 * np.sin(t) + 6 * np.cos(t) + 3 * np.cos(2 * t)
    path = np.column_stack([x + 160, y + 190]) / 376
    tangent = np.roll(path, -1, axis=0) - np.roll(path, 1, axis=0)
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    half = 2.4 / 376 * normal / np.linalg.norm(normal, axis=1, keepdims=True)
    a, b = path + half, path - half
    c.poly(np.r_[a, a[:1], b[:1], b[::-1]], "lining")


def cloak_crest(c):
    """A 95 mm double-ring compass, embroidered directly on the deltoid."""
    u, v = 160 / 376, 190 / 376
    r = 47.5 / 376
    c.circle(u, v, r * 1.09, "rib", "thread", 1.25)
    c.crest(u, v, r, flip=False)
    c.draw.ellipse(
        [c.coord(u - r * 0.872, v - r * 0.872), c.coord(u + r * 0.872, v + r * 0.872)],
        outline=c.ink("gold"),
        width=2,
    )


def paint(item, name, shape):
    c = Chart(item, name, shape)
    armour = item == "ceramic-suit"
    c.fill("rib" if armour else "canvas")
    if name == "body" and armour:
        chest(c)
    elif name == "sleeve" and armour:
        arms(c)
    elif armour and name in ("greave", "claw", "spine", "pelvis", "thigh", "truss", "shield"):
        engineering(c)
    elif armour and name == "seat":
        for sign in (-1, 1):
            x = 0.5 + sign * 0.15
            c.line(
                [(x, 0.056), (x + sign * 0.036, 0.42), (x + sign * 0.044, 0.828), (x + sign * 0.021, 1)],
                "inset",
                6,
            )
            c.line(
                [(x + sign * 0.01, 0.056), (x + sign * 0.044, 0.42), (x + sign * 0.052, 0.828)], "steel", 2.4
            )
            c.plate(
                [
                    (x + sign * 0.062, 0.378),
                    (x + sign * 0.106, 0.337),
                    (x + sign * 0.14, 0.584),
                    (x + sign * 0.148, 0.96),
                    (x + sign * 0.086, 0.852),
                ],
                "steel",
                4,
            )
            c.line([(0.5, 0.91), (0.5 + sign * 0.072, 0.55), (0.5 + sign * 0.075, 0.074)], "seam", 4.6)
            c.line(
                [(0.5 + sign * 0.455, 0.034), (0.5 + sign * 0.441, 0.65), (0.5 + sign * 0.345, 0.95)],
                "inset",
                4.5,
            )
    elif name == "throat":
        c.fill("rib")
        c.bar(0.82, "seam", 4)
        c.bar(0.045, "steel", 4)
        for s in (-1, 1):
            c.line([(0.5 + s * 0.05, 0.97), (0.5 + s * 0.102, 0.12)], "inset", 10)
            c.line([(0.5 + s * 0.05, 0.97), (0.5 + s * 0.102, 0.12)], "steel", 4)
            c.circle(0.5 + s * 0.10, 0.115, 0.016, "gold")
    elif name == "edge" and armour:
        c.fill("seam")
    elif name == "gorget" and armour:
        # Each cheek guard has its own leading latch, swept parting
        # line, inset brass strip and paired nape fasteners.
        c.fill("ceramic")
        c.line([(0.235, -0.02), (0.272, 0.182), (0.303, 0.782), (0.354, 1.02)], "inset", 2.8)
        c.line([(0.243, -0.02), (0.28, 0.177), (0.311, 0.772), (0.362, 1.02)], "steel", 1.5)
        c.line([(0.024, 0.168), (0.084, 0.095), (0.227, 0.095)], "steel", 2.5)
        c.line([(0.069, 0.88), (0.13, 0.929), (0.267, 0.916)], "inset", 2.6)
        c.line([(0.088, 0.881), (0.182, 0.881)], "gold", 3.1)
        c.line([(0.317, 0.143), (0.623, 0.174), (0.758, 0.292), (1.02, 0.292)], "inset", 4.3)
        c.line([(0.337, 0.177), (0.621, 0.202), (0.751, 0.321), (0.981, 0.321)], "gold", 2.9)
        c.line([(0.731, 0.151), (0.828, 0.151), (0.858, 0.08), (1.01, 0.08)], "steel", 2.3)
        c.line([(0.855, 0.402), (0.855, 0.817), (0.807, 0.964)], "steel", 2.6)
        for u, v in ((0.07, 0.27), (0.232, 0.749), (0.786, 0.481), (0.926, 0.765)):
            c.screw(u, v, 0.014)
    elif name == "band" and armour:
        c.fill("inset")
    elif name == "welt" and armour:
        c.fill("ceramic")
        c.line([(0.64, 0.411), (0.882, 0.306)], "inset", 7)
        c.line([(0.655, 0.421), (0.881, 0.329)], "gold", 3.5)
        c.line([(0.1, 0.912), (0.59, 0.912), (0.893, 0.78)], "steel", 1.75)
        for pt in [(0.895, 0.685), (0.176, 0.086)]:
            c.screw(*pt, 0.015)
    elif name == "cuff" and armour:
        c.fill("ceramic")
        c.line([(0.144, 0.827), (0.473, 0.898), (0.533, 0.898), (0.868, 0.821)], "inset", 4.7)
        c.line([(0.184, 0.836), (0.473, 0.898), (0.533, 0.898), (0.832, 0.831)], "gold", 4.7)
        c.line([(0.152, 0.762), (0.512, 0.824), (0.871, 0.752)], "steel", 2.2)
        for u in (0.146, 0.854):
            c.screw(u, 0.16, 0.018)
    elif name == "leg":
        legs(c)
    elif name == "boot" or (item == "boots" and name == "sleeve"):
        boot(c)
    elif name in ("body", "sleeve", "zip") and item == "tech-jacket":
        jacket(c)
    elif item == "tech-jacket" and name in ("edge", "band", "cuff"):
        c.fill({"edge": "shadow", "band": "canvas", "cuff": "rib"}[name])
        if name == "band":
            c.bar(0.19, "satin", 6)
            c.bar(0.28, "gold", 1.5)
            for x in np.arange(0.0, 1, 0.014):
                c.line([(x, 0.89), (x + 0.007, 0.89)], "thread", 1.8)
    elif name in ("welt", "cuff", "band", "edge"):
        knit = item == "tshirt"
        if armour:
            c.fill("rib" if name == "cuff" else "shadow")
            c.bar(0.07, "gold", 3)
            c.bar(0.91, "steel", 5)
            if name == "cuff":
                for x in (0.424, 0.576):
                    c.line([(x, 0.03), (x, 0.95)], "gold", 3)
        else:
            c.fill("lining" if knit or item == "survey-cloak" else "leather")
            for v in (0.08, 0.92):
                c.bar(v, "shadow", 2.5)
                for x in np.arange(0.0, 1, 0.024):
                    c.line([(x, v), (x + 0.012, v)], "steel" if knit else "thread", 1.6)
    elif name == "pouch":
        c.fill("leather")
        for v in (0.09, 0.91):
            c.bar(v, "shadow", 2.5)
        c.line([(0.05, 0.1), (0.05, 0.9), (0.95, 0.9), (0.95, 0.1)], "thread", 2)
        c.screw(0.5, 0.66, 0.051)
    elif name in ("badge", "shoulder") and item == "survey-cloak":
        piping(c)
        if name == "badge":
            cloak_crest(c)
    elif name == "badge":
        c.fill("lining" if item == "survey-cloak" else "shadow")
        c.crest(0.5, 0.5, 0.487, flip=True)
    elif name == "clasp" and item == "survey-cloak":
        c.fill("inset")
        c.circle(0.5, 0.5, 0.476, "steel", "stud", 5)
        c.circle(0.5, 0.5, 0.337, "inset", "gold", 4)
        c.circle(0.5, 0.5, 0.188, "stud", "steel", 3)
        c.line([(0.43, 0.46), (0.56, 0.54)], "inset", 6)
    elif name == "clasp":
        c.fill("steel")
        c.plate([(0.12, 0.16), (0.88, 0.16), (0.88, 0.84), (0.12, 0.84)], "inset", 6)
        c.plate([(0.21, 0.26), (0.79, 0.26), (0.79, 0.74), (0.21, 0.74)], "stud", 3)
        c.line([(0.31, 0.5), (0.68, 0.5)], "gold", 5)
    elif name == "lining" and item == "survey-cloak":
        c.fill("canvas")
    elif name in ("metal", "gold", "plate", "lining", "sole"):
        c.fill({"metal": "steel", "plate": "ceramic"}.get(name, name))
    else:
        fabric(c)
    return c.finish()


def resize(arr, size):
    return np.stack(
        [
            np.asarray(Image.fromarray(x).resize((size, size), Image.Resampling.BOX))
            for x in arr.transpose(2, 0, 1)
        ],
        axis=-1,
    )


def ceramic_blocks(green):
    """Keep every UASTC block touching the G interior achromatic."""
    h, w = green.shape
    pure = (green >= 224).reshape(h // 4, 4, w // 4, 4).any((1, 3))
    return np.repeat(np.repeat(pure, 4, 0), 4, 1)


def map_set(work, item, *, desktop_only=False):
    blank = np.zeros((1024, 1024, 11), dtype=np.uint8)
    for name, (x, y, x1, y1) in layout(item).items():
        blank[y:y1, x:x1] = paint(item, name, (x, y, x1, y1))
    for tier in ("desktop",) if desktop_only else ("desktop", "mobile"):
        array = blank if tier == "desktop" else resize(blank, 512)
        folder = work / "maps" / item / tier
        folder.mkdir(exist_ok=True, parents=True)
        dye = array[:, :, :4]
        maps = {
            "albedo": np.repeat(array[:, :, 4:5], 3, axis=2),
            "orm": array[:, :, 5:8],
            "nrm": array[:, :, 8:],
        }
        if item == "ceramic-suit":
            maps["albedo"][ceramic_blocks(dye[:, :, 1])] = 240
        encode_linear_uastc_tint_mask(dye, folder / "tint.ktx2")
        Image.fromarray(dye).save(folder / "tint.png")
        for name, rgb in maps.items():
            color = name == "albedo"
            png, out = folder / (name + ".png"), folder / (name + ".ktx2")
            Image.fromarray(rgb).save(png)
            tools.run_toktx(
                out,
                png,
                oetf="srgb" if color else "linear",
                primaries="bt709" if color else "none",
                extra_args=("--2d",),
            )
            tools.ktx_validate(out)
