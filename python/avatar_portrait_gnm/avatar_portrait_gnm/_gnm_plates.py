"""Local Cycles portrait previews and source-bound diagnostic plates."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from avatar_rig_kit._face3d import ARKIT_NAMES as CHANNELS
from avatar_rig_kit._portrait import (
    OrthographicCamera,
    anchors,
    blender_coords,
    mix,
    normals,
    require,
    rgb8,
    silhouette_mask,
    smooth,
    srgb_to_linear,
    transported_normals,
    unit,
)

from avatar_portrait_gnm._gnm_export import embedded_strands, studio_hints, texture_for, unpacked_parts
from avatar_portrait_gnm._gnm_eyes import IRIS_UV_CENTER, IRIS_UV_RADIUS
from avatar_portrait_gnm._gnm_fit import fit_errors, outlines
from avatar_portrait_gnm._gnm_hair import SCALP_MATERIAL
from avatar_portrait_gnm._gnm_io import (
    DECODED,
    EYE_ANCHOR,
    PACKED,
    QA_PLATES,
    WORK,
    Frame,
    Head,
    cache,
    cameras,
    crops,
    dump,
    record,
    sha,
    turntable,
)
from avatar_portrait_gnm.portrait_face import (
    CONJUNCTIVA_COLOR,
    CONJUNCTIVA_ROUGHNESS,
    CREPE_NORMAL_SCALE,
    CREPE_ROUGHNESS,
    FIBER_ROUGHNESS,
    FIBER_SRGB,
    deform,
    feature_loops,
    gaze_rotation,
    oral_material,
)
from avatar_portrait_gnm.portrait_skin import runtime_uv


def cycles(width, height, samples):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.device = "CPU"
    scene.cycles.seed = 403
    scene.cycles.max_bounces = 2
    scene.cycles.transparent_max_bounces = 16
    scene.view_settings.view_transform = "Standard"
    scene.render.dither_intensity = 0
    bpy.ops.object.camera_add(location=(0, 0, 3))
    camera = bpy.context.object
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2
    return scene, camera


def render_file(scene, name):
    import bpy

    scene.render.filepath = str(WORK / (name + ".png"))
    bpy.ops.render.render(write_still=True)


def font(size, bold=False):
    from PIL import ImageFont

    mac = "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf"
    if Path(mac).is_file():
        return ImageFont.truetype(mac, size)
    return ImageFont.load_default(size=size)


PAPER = "#f3eee5"
INK = "#172129"
TEAL = "#096c67"


def label(draw, x, y, string, size, color=INK, bold=False):
    draw.text((x, y), string, font=font(size, bold), fill=color)


def plate_frame(w, height, section, title, note):
    from PIL import Image, ImageDraw

    sheet = Image.new("RGB", (w, height), PAPER)
    draw = ImageDraw.Draw(sheet)
    draw.rectangle((32, 30, 45, 46), fill=TEAL)
    label(draw, 57, 28, "FOUNDRY 3D   /   REALISTIC FEMALE   /   V1", 18, TEAL, True)
    draw.text((w - 32, 28), section, font=font(18, True), fill=TEAL, anchor="ra")
    label(draw, 30, 63, title, 46, INK, True)
    label(draw, 32, 124, note, 20, INK)
    return sheet, draw


def save_plate(sheet, name):
    """Write and replace the PNG within its own privacy boundary."""
    path = QA_PLATES[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", delete=False) as handle:
        temp = Path(handle.name)
    try:
        sheet.save(temp, format="PNG")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def orthographic_profile(markers, observations, frame):
    """Constrain the camera to anatomical right profile in the frontal bind frame.

    One orthographic similarity fit estimates only translation, roll and
    isotropic scale. Reuse exactly the same GLR observations and visibility
    as the orthographic pair, so a change in selection cannot improve the result.
    """

    def side(points):
        local = frame.local(points)
        return (local[:, 2] - 1j * local[:, 1]) * 1000

    x = side(markers)
    y = observations[:, 0].astype(float) + 1j * observations[:, 1].astype(float)
    centered = x - x.mean()
    a = np.vdot(centered, y - y.mean()) / np.vdot(centered, centered)
    b = y.mean() - a * x.mean()

    class RightProfile:
        R = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])

        def camera(self, points):
            return np.column_stack((self.project(points), np.ones(len(points))))

        def project(self, points):
            pixels_ = a * side(points) + b
            return np.column_stack((pixels_.real, pixels_.imag))

        def ppm(self, points):
            return abs(a)

    info = {
        "yawDegrees": 90.0,
        "rollDegrees": float(np.rad2deg(np.angle(a))),
        "pixelsPerMm": float(abs(a)),
        "translationPixels": [float(b.real), float(b.imag)],
        "method": "Orthographic right profile with least-squares scale, roll and translation. "
        "Same right-view observations as the orthographic pair. Independent similarity fit.",
    }
    return RightProfile(), info


def likeness():
    """Check against the actual reduced mesh, using all preselected correspondences."""
    import trimesh
    from PIL import Image, ImageDraw

    h = Head()
    glr, fitted, cam, images = cache("glr"), cache("neutral"), cameras(), crops()
    skin = unpacked_parts()[0]
    mesh = trimesh.Trimesh(skin.xyz, skin.faces, process=False)
    ids = glr["ids"]
    markers = fitted["xyz"][ids].copy()
    mask = h.g["skin"][ids] & (fitted["masks"] | fitted["free_masks"]).any(0)
    markers[mask], dist, _ = trimesh.proximity.closest_point(mesh, markers[mask])
    stats = fit_errors(h, skin.xyz, cam, glr, fitted["masks"], images, skin.faces, markers)
    stats["landmarkSurfaceErrorP95Mm"] = float(np.percentile(dist * 1000, 95))
    selected = fitted["masks"][1]
    ortho, params = orthographic_profile(markers[selected], glr["points"][1, selected], Frame())
    fixed = fit_errors(h, skin.xyz, [cam[0], ortho], glr, fitted["masks"], images, skin.faces, markers)
    stats["fixedRightProfile"] = {**params, **fixed["right"]}
    original = fitted["free_masks"]
    stats["originalCorrespondences"] = fit_errors(
        h, skin.xyz, cam, glr, original, images, skin.faces, markers
    )
    stats["selection"] = {
        name: {
            "shared": int((a & b).sum()),
            "onlyAtFittedYaw": int((a & ~b).sum()),
            "onlyAtOrthographicYaw": int((b & ~a).sum()),
        }
        for name, a, b in zip(("front", "right"), original, fitted["masks"], strict=True)
    }
    stats["glbSha256"] = sha(PACKED)
    sheet, draw = plate_frame(
        1616,
        1440,
        "01   /   LOCAL ONLY",
        "Two-view identity fit",
        "Visible GLR landmarks and exposed facial silhouette on the reduced neutral mesh. "
        "Distances use fitted GNM scale.",
    )
    for i, (photo, c, name) in enumerate(zip(images, cam, ("front", "right"), strict=True)):
        left = 32 + 784 * i
        im = Image.fromarray(photo).convert("RGBA")
        overlay = Image.new("RGBA", im.size)
        g = ImageDraw.Draw(overlay)
        sel = fitted["masks"][i]
        target, actual = glr["points"][i, sel], c.project(markers[sel])
        for axis, source, gt in outlines(c, skin.xyz, skin.faces, i, silhouette_mask(photo)):
            measured = c.project(source)
            for chunk in np.split(
                np.arange(len(gt)), np.flatnonzero(np.linalg.norm(np.diff(gt, axis=0), axis=1) > 15) + 1
            ):
                for line, color in ((gt[chunk], (255, 190, 87, 218)), (measured[chunk], (51, 238, 220, 226))):
                    if len(line) >= 2:
                        g.line(list(map(tuple, line)), fill=color, width=2)
        for (x, y), (a, b) in zip(target, actual, strict=True):
            g.line((x, y, a, b), fill=(16, 33, 39, 172), width=1)
            g.ellipse((x - 2, y - 2, x + 2, y + 2), outline=(255, 189, 69, 235), width=1)
            g.ellipse((a - 1, b - 1, a + 1, b + 1), fill=(48, 239, 222, 242))
        sheet.paste(Image.alpha_composite(im, overlay).convert("RGB"), (left, 172))
        m = stats[name]
        label(
            draw,
            left,
            1212,
            ("Front" if not i else "Right") + f"   /   {m['yawDegrees']:.1f} deg orthographic",
            25,
            INK,
            True,
        )
        label(
            draw,
            left,
            1250,
            f"{m['landmarks']} landmarks   {m['landmarkRmsMm']:.3f} mm RMS"
            f"      {m['silhouetteSamples']} contour samples   {m['silhouetteRmsMm']:.3f} mm RMS",
            19,
        )
        draw.line((left, 1288, left + 767, 1288), fill="#c1bbae", width=1)
    label(draw, 32, 1313, f"Combined RMS   {stats['rmsMm']:.3f} mm", 28, TEAL, True)
    for x, color, text in ((807, "#dd8f21", "Reference"), (1034, "#079989", "Projected surface")):
        draw.ellipse((x, 1320, x + 14, 1334), fill=color)
        label(draw, x + 24, 1314, text, 20)
    label(draw, 1350, 1314, "Target below 1.5 mm", 20)
    control = stats["originalCorrespondences"]["right"]
    label(
        draw,
        32,
        1374,
        f"90-degree control with all {control['landmarks']} original side points, including occluded ones"
        f"   /   {control['landmarkRmsMm']:.3f} mm landmark RMS   /   {control['rmsMm']:.3f} mm with contour",
        19,
    )
    save_plate(sheet, "qa_likeness_overlay.png")
    # Different builds can share the same GLR observations but have
    # different fitted sockets and lips. Bind just the selected, unreduced
    # marker locations to this local report. The audit still reads the
    # original observations and finds the closest points on the GLB itself.
    selected = fitted["masks"]
    stats["landmarkBinding"] = {
        "glrSha256": sha(WORK / "glr.npz"),
        "neutralSha256": sha(WORK / "neutral.npz"),
        "observationIndices": [np.flatnonzero(row).tolist() for row in selected],
        "neutralGnmMeters": fitted["xyz"][ids[selected.any(0)]].tolist(),
    }
    dump(WORK / "likeness.json", stats)
    for name in ("front", "right"):
        for k in ("landmarkRmsMm", "silhouetteRmsMm", "rmsMm"):
            if stats[name][k] >= 1.5:
                raise ValueError(f"Likeness check failed for {name} {k}")
    print({key: value for key, value in stats.items() if key != "landmarkBinding"})


SPEECH_CLOSEUP = {
    "jawOpen": 0.48,
    "mouthUpperUpLeft": 0.23,
    "mouthUpperUpRight": 0.25,
    "mouthLowerDownLeft": 0.29,
    "mouthLowerDownRight": 0.31,
    "tongueOut": 0.16,
}

EXPRESSIONS = {
    "Neutral": {},
    "Smile": {
        "mouthSmileLeft": 0.68,
        "mouthSmileRight": 0.69,
        "cheekSquintLeft": 0.18,
        "cheekSquintRight": 0.18,
        "jawOpen": 0.18,
        "mouthUpperUpLeft": 0.16,
        "mouthUpperUpRight": 0.16,
    },
    "Blink": {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
    "Jaw open": {"jawOpen": 1.0},
    "Pucker": {"mouthPucker": 1.0},
    "Brow up": {"browInnerUp": 0.86, "browOuterUpLeft": 0.82, "browOuterUpRight": 0.82},
    "Brows down": {"browDownLeft": 0.86, "browDownRight": 0.86},
    "Mouth close": {"mouthClose": 1.0},
}


def _speech_pose(**weights):
    """Specify paired actions once. Every output key is an actual GLB channel."""
    pose = {}
    for key, value in weights.items():
        for channel in (key,) if key in CHANNELS else (key + "Left", key + "Right"):
            require(channel in CHANNELS and 0 <= value <= 1, f"Invalid speech control {channel}")
            pose[channel] = value
    return pose


# Diagnostic held poses in the reference plate's reading order. The runtime
# blends phonemes over time, whereas these isolate one articulation per frame.
VISEMES = {
    "AA": _speech_pose(jawOpen=0.415, mouthUpperUp=0.285, mouthLowerDown=0.15, mouthSmile=0.06),
    "IY": _speech_pose(mouthSmile=0.56, mouthUpperUp=0.25, mouthLowerDown=0.535),
    "UW": _speech_pose(
        jawOpen=0.08, mouthClose=0.08, mouthPucker=0.92, mouthFunnel=0.35, mouthRollUpper=0.12
    ),
    "EH": _speech_pose(jawOpen=0.214, mouthStretch=0.13, mouthUpperUp=0.23, mouthLowerDown=0.14),
    "OW": _speech_pose(
        jawOpen=0.27,
        mouthClose=0.185,
        mouthPucker=0.28,
        mouthFunnel=0.74,
        mouthRollUpper=0.05,
        mouthUpperUp=0.06,
    ),
    "PBM": _speech_pose(mouthClose=1.0, mouthPress=0.32),
    "FV": _speech_pose(jawOpen=0.032, mouthRollLower=1.0, mouthUpperUp=0.21),
    "SZ": _speech_pose(mouthStretch=0.16, mouthUpperUp=0.28, mouthLowerDown=0.40),
    "TH": _speech_pose(tongueOut=1.0, mouthUpperUp=0.12),
}


def crease_weights(expression, side):
    """Resolve the four wrinkle channels for one anatomical side."""

    def weight(name):
        return expression.get(name + side, 0.0)

    smile, cheek = weight("mouthSmile"), weight("cheekSquint")
    return (
        max(smile, cheek, weight("noseSneer")),
        weight("browDown"),
        max(expression.get("browInnerUp", 0.0), weight("browOuterUp")),
        max(cheek, weight("eyeSquint"), 0.5 * smile),
    )


def portrait_material(key, directory, *, upper=False):
    import bpy

    material = bpy.data.materials.new(key)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    connect = tree.links.new
    add = tree.nodes.new
    out = add("ShaderNodeOutputMaterial")
    shader = add("ShaderNodeBsdfPrincipled")
    shader.inputs["Roughness"].default_value = 0.52
    connect(shader.outputs[0], out.inputs["Surface"])

    def texture(filename, data=False):
        node = add("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(directory / (filename + ".png")), check_existing=True)
        if data:
            node.image.colorspace_settings.name = "Non-Color"
            node.image.alpha_mode = "CHANNEL_PACKED"
        return node

    def math_node(op, *sockets):
        node = add("ShaderNodeMath")
        node.operation = op
        for i, socket in enumerate(sockets):
            if isinstance(socket, (int, float)):
                node.inputs[i].default_value = socket
            else:
                connect(socket, node.inputs[i])
        return node.outputs[0]

    def normal_map(filename, strength, detail=None, weight=None):
        tex = texture(filename, True)
        normal = add("ShaderNodeNormalMap")
        normal.inputs["Strength"].default_value = strength
        # glTF's +V points down. Blender uses V up.
        invert = add("ShaderNodeSeparateColor")
        compose = add("ShaderNodeCombineColor")
        flip = add("ShaderNodeMath")
        flip.operation = "SUBTRACT"
        flip.inputs[0].default_value = 1
        connect(tex.outputs[0], invert.inputs[0])
        connect(invert.outputs[1], flip.inputs[1])
        for axis, base in enumerate((invert.outputs[0], flip.outputs[0])):
            if detail is not None:
                delta = math_node("SUBTRACT", detail.outputs[axis], 0.5)
                base = math_node(
                    "MULTIPLY_ADD", delta, weight if not axis else math_node("MULTIPLY", weight, -1), base
                )
            connect(base, compose.inputs[axis])
        connect(invert.outputs[2], compose.inputs[2])
        connect(compose.outputs[0], normal.inputs["Color"])
        connect(normal.outputs[0], shader.inputs["Normal"])
        connect(normal.outputs[0], shader.inputs["Coat Normal"])
        return normal.outputs[0]

    filename = texture_for(key)
    if filename:
        tex = texture(filename)
        connect(tex.outputs[0], shader.inputs["Base Color"])
    if key == "Skin":
        orm = texture("skin_orm_sss", True)
        channels = add("ShaderNodeSeparateColor")
        connect(orm.outputs[0], channels.inputs[0])
        # Read both embedded data textures. The pore tile repeats over
        # the UV chart, while the expression masks occupy the entire chart.
        pores = texture("skin_micro_pores", True)
        tile = add("ShaderNodeVectorMath")
        tile.operation = "SCALE"
        tile.inputs["Scale"].default_value = 18
        connect(add("ShaderNodeTexCoord").outputs["UV"], tile.inputs[0])
        connect(tile.outputs[0], pores.inputs[0])
        pore = add("ShaderNodeSeparateColor")
        connect(pores.outputs[0], pore.inputs[0])
        zone = add("ShaderNodeMapRange")
        zone.inputs["From Min"].default_value = 0.30
        zone.inputs["From Max"].default_value = 0.48
        zone.inputs["To Max"].default_value = 0.45
        connect(channels.outputs[1], zone.inputs[0])
        amount = zone.outputs[0]
        n = normal_map("skin_normal", 0.73, pore, amount)
        wrinkle = texture("skin_wrinkles", True)
        # Cycles differentiates the height sampler at subpixel offsets.
        # Cubic reconstruction keeps those slopes continuous across the
        # 128 px texels, especially at the three short lateral eye folds.
        wrinkle.interpolation = "Cubic"
        masks = add("ShaderNodeSeparateColor")
        connect(wrinkle.outputs[0], masks.inputs[0])
        # Blend across the sagittal strip used by wrinkle_normal_roughness.
        # A one-sided squint must leave the other eye at rest.
        uv = add("ShaderNodeSeparateXYZ")
        connect(add("ShaderNodeTexCoord").outputs["UV"], uv.inputs[0])
        left = add("ShaderNodeMapRange")
        left.interpolation_type = "SMOOTHSTEP"
        left.inputs["From Min"].default_value = 0.47
        left.inputs["From Max"].default_value = 0.53
        connect(uv.outputs["X"], left.inputs[0])
        crease = 0.0
        for i, channel in enumerate((*masks.outputs, wrinkle.outputs["Alpha"])):
            drivers = []
            for side in ("Right", "Left"):
                driver = add("ShaderNodeValue")
                driver.name = f"Crease{i}{side}"
                driver.outputs[0].default_value = 0
                drivers.append(driver.outputs[0])
            delta = math_node("SUBTRACT", drivers[1], drivers[0])
            drive = math_node("MULTIPLY_ADD", delta, left.outputs[0], drivers[0])
            crease = math_node("MULTIPLY_ADD", channel, drive, crease)
        bridge = add("ShaderNodeBump")
        bridge.invert = True
        bridge.inputs["Strength"].default_value = 0.56
        bridge.inputs["Distance"].default_value = 0.0017
        connect(crease, bridge.inputs["Height"])
        connect(n, bridge.inputs["Normal"])
        connect(bridge.outputs[0], shader.inputs["Normal"])
        rough = math_node("MULTIPLY_ADD", crease, 0.09, channels.outputs[1])
        variance = math_node("MULTIPLY", amount, 0.1)
        connect(
            math_node("MULTIPLY_ADD", pores.outputs["Alpha"], variance, rough), shader.inputs["Roughness"]
        )
        shader.inputs["IOR"].default_value = 1.39
        shader.inputs["Specular IOR Level"].default_value = 0.35
        # The skin has an open UV boundary at the wet margin. Diffusion
        # remains continuous there, where volumetric random walks can exit
        # through the separate mucosal surface and brighten a single face.
        shader.subsurface_method = "BURLEY"
        shader.inputs["Subsurface Radius"].default_value = (1.0, 0.47, 0.31)
        shader.inputs["Subsurface Scale"].default_value = 0.0011
        sss = add("ShaderNodeMath")
        sss.operation = "MULTIPLY"
        sss.inputs[1].default_value = 0.45
        connect(channels.outputs[2], sss.inputs[0])
        connect(sss.outputs[0], shader.inputs["Subsurface Weight"])
        # Match the second wet lobe of RealisticSkinMaterial. Oil on an
        # eyelid or the T-zone stays below the hydrated vermilion range.
        oil = add("ShaderNodeMapRange")
        oil.inputs["From Min"].default_value = 0.65
        oil.inputs["From Max"].default_value = 0.93
        oil.inputs["To Min"].default_value = 0.025
        oil.inputs["To Max"].default_value = 0.47
        connect(orm.outputs["Alpha"], oil.inputs[0])
        connect(oil.outputs[0], shader.inputs["Coat Weight"])
        gloss = add("ShaderNodeMath")
        gloss.operation = "MULTIPLY_ADD"
        gloss.inputs[1].default_value = -0.13
        gloss.inputs[2].default_value = 0.29
        connect(oil.outputs[0], gloss.inputs[0])
        connect(gloss.outputs[0], shader.inputs["Coat Roughness"])
        ao = add("ShaderNodeMixRGB")
        ao.blend_type = "MULTIPLY"
        ao.inputs[0].default_value = 0.75
        connect(tex.outputs[0], ao.inputs[1])
        cavity = math_node("MULTIPLY_ADD", math_node("SUBTRACT", pore.outputs[2], 1), amount, 1)
        # Occlusion is strongest in the crease floor and zero in neutral.
        floor = math_node("POWER", math_node("MINIMUM", 1.0, crease), 1.6)
        cavity = math_node("MULTIPLY", cavity, math_node("MULTIPLY_ADD", floor, -0.16, 1.0))
        connect(math_node("MULTIPLY", channels.outputs[0], cavity), ao.inputs[2])
        connect(ao.outputs[0], shader.inputs["Base Color"])
        # The ray depth drives a warm transmission lobe only in thin tissue.
        # It receives light from the opposite hemisphere, preserving shadow
        # from the locks behind the helix and from the sides of the nose.
        transmission = add("ShaderNodeBsdfTranslucent")
        tint = add("ShaderNodeVectorMath")
        tint.operation = "SCALE"
        tint.inputs[0].default_value = (0.76, 0.123, 0.037)
        depth = math_node("POWER", channels.outputs[2], 2.4)
        free = math_node("POWER", channels.outputs[0], 3.0)
        connect(math_node("MULTIPLY", depth, free), tint.inputs["Scale"])
        connect(tint.outputs[0], transmission.inputs["Color"])
        combine = add("ShaderNodeAddShader")
        connect(shader.outputs[0], combine.inputs[0])
        connect(transmission.outputs[0], combine.inputs[1])
        connect(combine.outputs[0], out.inputs["Surface"])
    elif key.startswith("Eye_Interior") or key == "Eye_Conjunctiva":
        # Share one continuous penumbra between the curved globe and
        # the recessed socket. Both are illuminated through the same
        # opening, even where the two surfaces sit at different depths.
        def attribute(field, vector=False):
            node = add("ShaderNodeAttribute")
            node.attribute_name = field
            if not vector:
                return node.outputs["Fac"]
            split = add("ShaderNodeSeparateXYZ")
            connect(node.outputs["Vector"], split.inputs[0])
            return split.outputs

        def smooth_range(value, low, high, start, end, label):
            ramp = add("ShaderNodeMapRange")
            ramp.label = label
            ramp.interpolation_type = "SMOOTHSTEP"
            ramp.inputs["From Min"].default_value = low
            ramp.inputs["From Max"].default_value = high
            ramp.inputs["To Min"].default_value = start
            ramp.inputs["To Max"].default_value = end
            connect(value, ramp.inputs["Value"])
            return ramp.outputs[0]

        interior = key.startswith("Eye_Interior")
        u, v, w = attribute("OrbitalPosition", True)
        a, b, c = attribute("LidCurve", True)
        x, y = math_node("DIVIDE", u, w), math_node("DIVIDE", v, w)
        lid = math_node("MULTIPLY_ADD", x, math_node("MULTIPLY_ADD", x, c, b), a)
        depth = math_node("SUBTRACT", lid, y)
        shade = smooth_range(depth, -0.5, 4.9, 0.48, 1.0, "Orbital lid shadow")
        light = smooth_range(math_node("ABSOLUTE", x), 5.0, 15.0, 2.14, 1.27, "Soft canthus falloff")
        tint = add("ShaderNodeVectorMath")
        tint.operation = "SCALE"
        if interior:
            connect(tex.outputs["Color"], tint.inputs[0])
        else:
            tint.inputs[0].default_value = CONJUNCTIVA_COLOR[:3]
        connect(shade, tint.inputs["Scale"])
        # Approximate scleral multiple scattering with a warm diffuse
        # wrap. Replace the corresponding fraction of direct diffuse
        # light so an occluded rear lining cannot cut a black stripe.
        weight = attribute("ScleralDiffusion")
        diffuse = add("ShaderNodeVectorMath")
        diffuse.operation = "SCALE"
        connect(tint.outputs[0], diffuse.inputs[0])
        connect(math_node("SUBTRACT", 1.0, weight), diffuse.inputs["Scale"])
        connect(diffuse.outputs[0], shader.inputs["Base Color"])
        fill = add("ShaderNodeVectorMath")
        fill.operation = "MULTIPLY"
        connect(tint.outputs[0], fill.inputs[0])
        fill.inputs[1].default_value = (1.30, 1.0, 0.765)
        connect(fill.outputs[0], shader.inputs["Emission Color"])
        connect(math_node("MULTIPLY", weight, light), shader.inputs["Emission Strength"])
        shader.inputs["Roughness"].default_value = 0.35 if interior else CONJUNCTIVA_ROUGHNESS
        shader.inputs["Specular IOR Level"].default_value = 0.05 if interior else 0.065
    elif key == "Eye_Caruncle":
        shader.inputs["Base Color"].default_value = (0.455, 0.247, 0.232, 1)
        shader.inputs["Roughness"].default_value = 0.22
        shader.inputs["Coat Weight"].default_value = 0.22
    elif key.startswith("Eye_Cornea") or key == "Eye_TearLine":
        tear = key == "Eye_TearLine"
        # The real-time cornea is an independent transparent specular
        # surface. Use a Fresnel-weighted glossy lobe for offline diagnostics.
        spec = add("ShaderNodeBsdfAnisotropic")
        spec.inputs["Roughness"].default_value = 0.090 if tear else 0.018
        fresnel = add("ShaderNodeFresnel")
        fresnel.inputs["IOR"].default_value = 1.336 if tear else 1.376
        transparent = add("ShaderNodeBsdfTransparent")
        transparent.inputs[0].default_value = (1.0, 0.975, 0.962, 1.0) if tear else (1.0, 1.0, 1.0, 1.0)
        blend = add("ShaderNodeMixShader")
        reflectance = fresnel.outputs[0]
        if not tear:
            # The rear of this transparent surface is not a second
            # air-to-water interface. Soften tangent reflections where
            # the corneal film continues over the sclera.
            face = add("ShaderNodeNewGeometry")
            front = math_node("SUBTRACT", 1.0, face.outputs["Backfacing"])
            reflectance = math_node("MULTIPLY", math_node("MINIMUM", reflectance, 0.045), front)
        connect(reflectance, blend.inputs[0])
        connect(transparent.outputs[0], blend.inputs[1])
        connect(spec.outputs[0], blend.inputs[2])
        connect(blend.outputs[0], out.inputs["Surface"])
    elif key.startswith(("Eyelash", "Eyebrow", "Hair")):
        factor = tex.outputs["Alpha"]
        if key.startswith("Hair"):
            # Blender's UV tangent runs across the strips. Rotate it down
            # the guide, including the local deviation in the flow map.
            tangent = add("ShaderNodeTangent")
            tangent.direction_type = "UV_MAP"
            connect(tangent.outputs[0], shader.inputs["Tangent"])
            flow = texture("hair_blonde_flow", True)
            slope = add("ShaderNodeSeparateColor")
            connect(flow.outputs[0], slope.inputs[0])
            angle = add("ShaderNodeMath")
            angle.operation = "MULTIPLY_ADD"
            angle.inputs[1].default_value = 1 / np.pi
            angle.inputs[2].default_value = 0.25 - 0.5 / np.pi
            connect(slope.outputs[0], angle.inputs[0])
            connect(angle.outputs[0], shader.inputs["Anisotropic Rotation"])
            depth = texture("hair_blonde_depth", True)
            relief = add("ShaderNodeSeparateColor")
            connect(depth.outputs[0], relief.inputs[0])
            shade = add("ShaderNodeMixRGB")
            shade.blend_type = "MULTIPLY"
            shade.inputs[0].default_value = 0.42
            connect(tex.outputs[0], shade.inputs[1])
            # Evaluate the relief channel as a shallow bump so the studio
            # lights pick out individual fibers within each larger card.
            connect(relief.outputs[1], shade.inputs[2])
            connect(shade.outputs[0], shader.inputs["Base Color"])
            bump = add("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0.32
            bump.inputs["Distance"].default_value = 0.00042
            connect(relief.outputs[0], bump.inputs["Height"])
            connect(bump.outputs[0], shader.inputs["Normal"])
            rough = add("ShaderNodeMath")
            rough.operation = "MULTIPLY_ADD"
            rough.inputs[1].default_value = 0.07
            rough.inputs[2].default_value = 0.305
            connect(relief.outputs[2], rough.inputs[0])
            connect(rough.outputs[0], shader.inputs["Roughness"])
            shader.inputs["Anisotropic"].default_value = 0.75
            shader.inputs["Specular IOR Level"].default_value = 0.30
            shader.inputs["Sheen Weight"].default_value = 0.07
            shader.inputs["Sheen Tint"].default_value = (0.87, 0.65, 0.37, 1)
            if key == SCALP_MATERIAL:
                col = add("ShaderNodeVertexColor")
                col.layer_name = "Color"
                product = add("ShaderNodeMath")
                product.operation = "MULTIPLY"
                connect(factor, product.inputs[0])
                connect(col.outputs["Alpha"], product.inputs[1])
                factor = product.outputs[0]
        else:
            shader.inputs["Roughness"].default_value = FIBER_ROUGHNESS[key]
            if key.startswith("Eyelash"):
                shader.inputs["Specular IOR Level"].default_value = 0.12
        connect(factor, shader.inputs["Alpha"])
    elif key.startswith("Oral"):
        # Match the two arch factors in the GLB and the narrow specular
        # coat of the portrait binder, including the moist dorsal surface.
        oral = oral_material(key, upper=upper)
        tongue = key == "Oral_Tongue"
        shade = add("ShaderNodeVectorMath")
        shade.operation = "SCALE"
        shade.inputs["Scale"].default_value = oral.brightness
        connect(tex.outputs[0], shade.inputs[0])
        connect(shade.outputs[0], shader.inputs["Base Color"])
        shader.inputs["Roughness"].default_value = 0.26 if tongue else 0.16
        shader.inputs["Specular IOR Level"].default_value = oral.cycles_specular
        shader.inputs["Coat Weight"].default_value = 0.36 if tongue else 0.24
        shader.inputs["Coat Roughness"].default_value = 0.115 if tongue else 0.14
        if tongue:
            bump = add("ShaderNodeBump")
            bump.inputs["Distance"].default_value = 0.0008
            bump.inputs["Strength"].default_value = 0.35
            connect(tex.outputs[0], bump.inputs["Height"])
            connect(bump.outputs[0], shader.inputs["Normal"])
            connect(bump.outputs[0], shader.inputs["Coat Normal"])
    elif key.startswith("Studio"):
        normal_map("studio_crepe_normal", CREPE_NORMAL_SCALE)
        shader.inputs["Roughness"].default_value = CREPE_ROUGHNESS
        shader.inputs["Sheen Weight"].default_value = 0.105
    return material


def preview_objects(scene, parts, directory):
    import bpy

    objects, materials = [], {}
    for part in parts:
        mesh = bpy.data.meshes.new(part.name)
        mesh.from_pydata(blender_coords(part.xyz).tolist(), [], part.faces.tolist())
        mesh.update()
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
        coords = runtime_uv(part) if directory == WORK else part.uv
        uv = coords[part.faces].reshape(-1, 2).astype(np.float32)
        uv[:, 1] = 1 - uv[:, 1]
        mesh.uv_layers.new().data.foreach_set("uv", uv.ravel())
        if part.name.startswith(("Eye_Interior_", "Eye_Conjunctiva")):
            mesh.attributes.new("ScleralDiffusion", "FLOAT", "POINT")
            for field in ("OrbitalPosition", "LidCurve"):
                mesh.attributes.new(field, "FLOAT_VECTOR", "POINT")
        if part.color is not None:
            color = mesh.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
            color.data.foreach_set("color", part.color.astype(np.float32).ravel())
        normals_ = part.normal if part.proxy is None else unit(mix(part.normal, part.proxy, 0.76))
        mesh.normals_split_custom_set_from_vertices(blender_coords(normals_).tolist())
        upper = part.name == "Teeth_Gums_Upper"
        slot = (part.material, upper)
        if slot not in materials:
            materials[slot] = portrait_material(part.material, directory, upper=upper)
        obj = bpy.data.objects.new(part.name, mesh)
        mesh.materials.append(materials[slot])
        scene.collection.objects.link(obj)
        if part.material.startswith("Hair"):
            # Use the same shadow-casting card tiers as the runtime.
            obj.visible_shadow = part.material in studio_hints()["hair"]["shadowCasters"]
        if part.name.startswith(("Eye_Cornea", "Eye_TearLine", "Eye_Conjunctiva")):
            obj.visible_shadow = False
        objects.append(obj)
    return objects


def lights(scene, *, reference=False):
    import bpy
    from mathutils import Vector

    # Reuse the original neutral camera calibration for the reference
    # pair alone. Nothing in the studio rig enters the landmark fit.
    scene.cycles.max_bounces = 4 if reference else 5
    scene.cycles.diffuse_bounces = 1 if reference else 2
    settings = scene.view_settings
    settings.view_transform = "Standard" if reference else "AgX"
    settings.look = "None" if reference else "AgX - Medium High Contrast"
    settings.exposure = -2.26 if reference else -2.12
    settings.use_white_balance = not reference
    if not reference:
        settings.white_balance_temperature = 5200
    world = bpy.data.worlds.new("Reference" if reference else "Espresso studio")
    world.use_nodes = True
    scene.world = world
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0.78, 0.84, 0.93, 1.0) if reference else (0.90, 0.79, 0.69, 1.0)
    bg.inputs["Strength"].default_value = 0.32 if reference else 0.39
    calibration = (
        ("Key", (0.44, 0.49, 0.70), 22.5, 0.42, (1.0, 0.94, 0.89)),
        ("Fill", (-0.45, 0.24, 0.46), 7.4, 0.52, (0.86, 0.91, 1.0)),
        ("Hair rim", (-0.27, 0.49, -0.43), 17.5, 0.34, (1.0, 0.91, 0.78)),
        ("Ear rim", (0.57, 0.14, -0.32), 8.0, 0.25, (1.0, 0.83, 0.67)),
        ("Eye glint", (0.084, 0.161, 0.59), 5.2, 0.133, (1.0, 1.0, 1.0)),
        ("Softbox", (-0.116, 0.105, 0.76), 3.15, 0.179, (1.0, 0.965, 0.92)),
    )
    editorial = (
        ("Key", (0.51, 0.53, 0.70), 26.5, 0.55, 4100),
        ("Fill", (-0.42, 0.18, 0.50), 9.6, 0.68, 4900),
        ("Hair rim", (-0.30, 0.48, -0.44), 20.5, 0.36, 3100),
        ("Ear rim", (0.56, 0.13, -0.28), 8.8, 0.28, 3250),
        ("Eye glint", (0.31, 0.35, 1.06), 9.0, 0.138, 5150),
        ("Softbox", (-0.19, 0.12, 0.81), 3.65, 0.26, 4650),
    )
    for name, offset, energy, diameter, tint in calibration if reference else editorial:
        obj = scene.objects.get(name)
        if obj is None:
            data = bpy.data.lights.new(name, "AREA")
            obj = bpy.data.objects.new(name, data)
            scene.collection.objects.link(obj)
        data = obj.data
        data.shape = "DISK"
        if name == "Softbox":
            data.shape = "RECTANGLE"
            data.size_y = 0.123
        data.energy, data.size = energy, diameter
        data.use_temperature = not reference
        data.color = tint if reference else (1.0, 1.0, 1.0)
        if not reference:
            data.temperature = tint
        obj.visible_glossy = reference or name not in ("Fill", "Softbox")
        obj.location = blender_coords(np.asarray(offset) + [0.0, 0.29, 0.06])
        obj.rotation_euler = Vector(blender_coords(-np.asarray(offset))).to_track_quat("-Z", "Y").to_euler()


def pose_camera(camera, cam):
    from mathutils import Matrix

    axes = blender_coords(cam.R * np.array([1, -1, -1])[:, None])
    camera.matrix_world = Matrix(axes.T).to_4x4()
    camera.location = blender_coords(cam.origin)
    camera.data.type = "PERSP"
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.sensor_width = 36.0
    camera.data.lens = 36.0 * cam.K[0, 0] / 768.0
    if isinstance(cam, OrthographicCamera):
        camera.data.type = "ORTHO"
        camera.data.ortho_scale = 768.0 / cam.K[0, 0]
    # Horizontal sensor fit scales vertical image coordinates by the
    # inverse pixel aspect ratio. Preserve independent fitted fx and fy.
    render = camera.users_scene[0].render
    render.pixel_aspect_x = max(1.0, cam.K[1, 1] / cam.K[0, 0])
    render.pixel_aspect_y = max(1.0, cam.K[0, 0] / cam.K[1, 1])
    camera.data.shift_x = 0.5 - cam.K[0, 2] / 768.0
    camera.data.shift_y = (cam.K[1, 2] - 512.0) / 768.0 * cam.K[0, 0] / cam.K[1, 1]


class _Preview(list):
    """The same Head triangle frames drive both the preview and GPU fibers."""

    def __init__(self, scene, parts, directory):
        import bpy
        from avatar_rig_kit.hair_card_gen.curves_groom import EncodedStrands, new_hair_curves

        super().__init__(preview_objects(scene, parts, directory))
        if directory == DECODED:
            self.encoded = embedded_strands(PACKED)
        else:
            data = cache("micro_strands")
            self.encoded = EncodedStrands(data["attachments"].tobytes(), data["points"].tobytes())
        self.frame = Frame()
        self.camera = scene.camera
        head = next(p for p in parts if p.name == "Head")
        self.bind = normals(head.xyz, head.faces)
        h = Head()
        lid = feature_loops(h)[0][0]
        self.lids = anchors(head, np.stack((lid, h.mirror[lid])))
        fibers = self.encoded.decode(self.frame.world(head.xyz))
        self.kinds = np.array([s.kind for s in fibers])
        self.groups = []
        scene.render.hair_type = "STRIP"
        for i, (color, roughness) in enumerate(
            (
                (FIBER_SRGB["Eyelash_Upper"], FIBER_ROUGHNESS["Eyelash_Upper"]),
                (FIBER_SRGB["Eyelash_Lower"], FIBER_ROUGHNESS["Eyelash_Lower"]),
                (FIBER_SRGB["Eyebrow"], FIBER_ROUGHNESS["Eyebrow"]),
                ([188, 148, 102], 0.4),
                ([215, 183, 136], 0.4),
            )
        ):
            name = ("Upper lashes", "Lower lashes", "Brow", "Hairline", "Flyaways")[i]
            rows = [s for s in fibers if s.kind == i]
            points = self.coords([s.points for s in rows])
            obj = new_hair_curves(scene, points, [s.radii for s in rows], name=name)
            mat = bpy.data.materials.new(name)
            mat.use_nodes = True
            shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            shader.inputs["Base Color"].default_value = (*srgb_to_linear(np.array(color)), 1)
            shader.inputs["Roughness"].default_value = roughness
            shader.inputs["Specular IOR Level"].default_value = 0.16 if i < 3 else 0.35
            obj.data.materials.append(mat)
            self.groups.append(obj)

    def coords(self, points):
        return blender_coords(self.frame.original(np.asarray(points) - EYE_ANCHOR)).astype(np.float32)

    def pose(self, xyz):
        strands = self.encoded.decode(self.frame.world(xyz))
        coords = self.coords([s.points for s in strands])
        for i, obj in enumerate(self.groups):
            obj.data.points.foreach_set("position", coords[self.kinds == i].ravel())
            obj.data.update_tag()


def studio(width, samples, parts, directory=WORK, *, reference=False):
    scene, camera = cycles(width, width * 4 // 3, samples)
    scene.cycles.use_denoising = True
    scene.cycles.glossy_bounces = 2
    scene.cycles.transparent_max_bounces = 32
    lights(scene, reference=reference)
    return scene, camera, _Preview(scene, parts, directory)


def _orbital_fields(camera, centers, lids, points, sides):
    """Project through the posed aperture onto each eye's tangent plane.

    Carry homogeneous coordinates through rasterization so the same ray
    sees the same soft shadow on either side of the sclera/lining join.
    """
    axes = np.asarray(camera.rotation_euler.to_matrix()) * [1, 1, -1]

    def view(p):
        return (blender_coords(p) - np.asarray(camera.location)) @ axes

    origin = view(centers)
    position = np.empty_like(points)
    curve = np.empty_like(points)
    for side in range(2):

        def project(q, center=origin[side]):
            p = view(q)
            w = p[:, 2:] / center[2] if camera.data.type == "PERSP" else np.ones_like(p[:, 2:])
            return np.hstack(((p[:, :2] - w * center[:2]) * 1000, w))

        mask = sides == side
        position[mask] = project(points[mask])
        u, v, w = project(lids[side]).T
        x, y = u / w, v / w
        curve[mask] = np.linalg.lstsq(np.c_[np.ones(len(x)), x, x * x], y, rcond=None)[0]
    return position, curve


def shape_frame(parts, objects, expression):
    # Transport the artist normals through the change in local surface
    # orientation. The runtime also updates the Head shading frame per pose.
    joints = cache("neutral")["joints"]
    frame = objects.frame
    head = next(p for p in parts if p.name == "Head")
    skin = deform(head, expression)
    lids = skin[objects.lids]
    for p, obj in zip(parts, objects, strict=True):
        if p.morph is None and not p.name.startswith(("Eye_Cornea_", "Eye_Interior_")):
            continue
        xyz = skin if p is head else deform(p, expression)
        posed = None
        if p.name == "Head":
            objects.pose(xyz)
            nodes = obj.data.materials[0].node_tree.nodes
            for side in ("Left", "Right"):
                for i, weight in enumerate(crease_weights(expression, side)):
                    nodes[f"Crease{i}{side}"].outputs[0].default_value = float(weight)
            current = normals(xyz, p.faces)
            posed = transported_normals(objects.bind, current, p.normal)
        elif p.name.startswith(("Eye_Cornea_", "Eye_Interior_")):
            i = int(p.name.endswith("_R"))
            r = gaze_rotation(frame.rotation, i, expression)
            xyz = (xyz - joints[2 + i]) @ r.T + joints[2 + i]
            posed = p.normal @ r.T
        elif p.name == "Tongue":
            posed = normals(xyz, p.faces)
        if p.name.startswith(("Eye_Interior_", "Eye_Conjunctiva")):
            sides = (frame.local(xyz)[:, 0] < 0).astype(int)
            position, lid = _orbital_fields(objects.camera, joints[2:], lids, xyz, sides)
            if p.name.startswith("Eye_Interior_"):
                r = np.linalg.norm(p.uv - IRIS_UV_CENTER, axis=1) / IRIS_UV_RADIUS
                tissue = smooth(0.985, 1.20, r)
            else:
                tissue = np.ones(len(xyz))
            attrs = obj.data.attributes
            attrs["ScleralDiffusion"].data.foreach_set("value", tissue.astype(np.float32))
            attrs["OrbitalPosition"].data.foreach_set("vector", position.astype(np.float32).ravel())
            attrs["LidCurve"].data.foreach_set("vector", lid.astype(np.float32).ravel())
        # Blender encodes split normals relative to the current face fan.
        # Install the posed vertices first so a previous jaw or lid pose
        # cannot rotate this frame's normals a second time.
        obj.data.vertices.foreach_set("co", blender_coords(xyz).astype(np.float32).ravel())
        obj.data.update()
        if posed is not None:
            obj.data.normals_split_custom_set_from_vertices(blender_coords(posed).tolist())


def _lighting_record(scene):
    """Read the active settings back from Cycles, including the reference reset."""
    view = scene.view_settings
    return {
        "viewTransform": view.view_transform,
        "look": view.look,
        "exposure": round(view.exposure, 3),
        "whiteBalanceK": round(view.white_balance_temperature) if view.use_white_balance else None,
        "areaLightsK": {
            obj.name: round(obj.data.temperature)
            for obj in scene.objects
            if obj.type == "LIGHT" and obj.data.use_temperature
        },
        "diffuseBounces": scene.cycles.diffuse_bounces,
    }


def render_stamp(name, frames, *, calibration=None):
    import bpy

    dump(
        WORK / (name + ".json"),
        {
            "glbSha256": sha(PACKED),
            "renderer": "Blender " + bpy.app.version_string + " / Cycles CPU",
            "threads": 4,
            "studio": _lighting_record(bpy.context.scene),
            "calibration": calibration,
            "frames": {key: sha(WORK / (key + ".png")) for key in frames},
        },
    )


def portraits():
    parts = unpacked_parts()
    scene, camera, objects = studio(768, 40, parts, DECODED, reference=True)
    calibration = _lighting_record(scene)
    frames = []
    views = (
        (cameras()[0], {}),
        (cameras()[1], {}),
        (turntable(0, 0.287, (0.0, -0.037, -0.052)), {}),
        (
            turntable(-36, 0.348, (0.0, -0.077, -0.067), 1.0),
            {
                "mouthSmileLeft": 0.19,
                "mouthSmileRight": 0.22,
                "cheekSquintRight": 0.07,
                "cheekSquintLeft": 0.07,
                "eyeLookOutLeft": 0.48,
                "eyeLookInRight": 0.49,
            },
        ),
        (
            turntable(37, 0.304, (0.0, -0.045, -0.047), 3.0),
            {**EXPRESSIONS["Smile"], "eyeLookInLeft": 0.29, "eyeLookOutRight": 0.29},
        ),
        (turntable(-9, 0.173, (0.0, -0.037, -0.015)), SPEECH_CLOSEUP),
        (turntable(-82, 0.422, (0.0, -0.110, -0.073)), {}),
        (turntable(82, 0.422, (0.0, -0.110, -0.073)), {}),
        (turntable(175, 0.438, (0.0, -0.110, -0.074), 3.0), {}),
        (turntable(-6, 0.455, (0.0, -0.114, -0.056)), {}),
    )
    for i, (cam, expression) in enumerate(views):
        if i == 2:
            lights(scene)
        pose_camera(camera, cam)
        shape_frame(parts, objects, expression)
        frames.append("portrait" + str(i))
        render_file(scene, frames[-1])
    render_stamp("portraits", frames, calibration=calibration)


def expressions():
    parts = unpacked_parts()
    scene, camera, objects = studio(576, 32, parts, DECODED)
    head = next(obj.data for p, obj in zip(parts, objects, strict=True) if p.name == "Head")

    def head_normals():
        data = np.empty(3 * len(head.corner_normals), dtype=np.float32)
        head.corner_normals.foreach_get("vector", data)
        return data

    # Leave the jaw travel, nose and both sides of the brow visible.
    pose_camera(camera, turntable(0, 0.194, (0, -0.035, -0.015)))
    frames = []
    for i, expression in enumerate(EXPRESSIONS.values()):
        shape_frame(parts, objects, expression)
        # Repeating a pose must leave exactly the same shading frame as
        # transitioning from the last expression, even after a wide vowel.
        first = head_normals()
        shape_frame(parts, objects, expression)
        require(np.array_equal(first, head_normals()), "History-dependent studio normals in pose " + str(i))
        frames.append("hero" + str(i))
        render_file(scene, frames[-1])
    scene.render.resolution_x = 312
    scene.render.resolution_y = 416
    scene.cycles.samples = 14
    for i, name in enumerate(CHANNELS):
        shape_frame(parts, objects, {name: 1.0})
        frames.append("channel" + str(i))
        render_file(scene, frames[-1])
    render_stamp("expressions", frames)


def visemes():
    parts = unpacked_parts()
    scene, camera, objects = studio(1152, 32, parts, DECODED)
    scene.render.resolution_y = 1152
    pose_camera(camera, turntable(0, 0.200, (0, -0.036, 0)))
    frames = []
    for key, weights in VISEMES.items():
        shape_frame(parts, objects, weights)
        frames.append("viseme_" + key)
        render_file(scene, frames[-1])
    render_stamp("visemes", frames)


def checked_render(batch, expected):
    metadata = record(batch)
    require(metadata["glbSha256"] == sha(PACKED), "Stale " + batch + " renders")
    require(len(metadata["frames"]) == expected, "Incomplete " + batch + " sequence")
    for name, value in metadata["frames"].items():
        require(sha(WORK / (name + ".png")) == value, "Frame changed after render: " + name)
    return metadata


def still(name, bg=None):
    from PIL import Image

    with Image.open(WORK / (name + ".png")) as src:
        img = src.convert("RGBA")
    if bg is None:
        # A diffuse pool of light on the charcoal-espresso cyclorama.
        x, y = np.meshgrid(np.linspace(-1, 1, img.width), np.linspace(-1, 1, img.height))
        falloff = np.exp(-1.15 * ((x + 0.12) ** 2 + (y + 0.27) ** 2))
        backdrop = Image.fromarray(rgb8(np.array([42, 35, 34]) + [56, 46, 37] * falloff[..., None]))
    else:
        backdrop = Image.new("RGB", img.size, bg)
    backdrop.paste(img, (0, 0), img.getchannel("A"))
    return backdrop


def portrait_sheet():
    from PIL import Image

    checked_render("portraits", 10)
    front, side = crops()
    yaw = record("likeness")["right"]["yawDegrees"]
    w, h, gap = 672, 896, 16
    width = 64 + 4 * w + 3 * gap
    sheet, draw = plate_frame(
        width,
        3203,
        "02   /   LOCAL ONLY",
        "Studio portrait   /   Identity and silhouette",
        f"Orthographic camera match at 0 and {yaw:.1f} degrees. "
        "Both sides and the full back show how the waves fall over the shoulders.",
    )
    refs = [front, side]
    greys = [tuple(np.median(im[:48, :48].reshape(-1, 3), axis=0).astype(int).tolist()) for im in refs]
    row = [
        Image.fromarray(front),
        still("portrait0", greys[0]),
        Image.fromarray(side),
        still("portrait1", greys[1]),
    ]
    row.extend(still(f"portrait{i}") for i in range(2, 10))
    labels = (
        "Front reference",
        "Front render",
        "Right reference",
        "Right render",
        "Front   /   Part and hairline",
        "Left   /   Ear and front wave",
        "Right   /   Smile",
        "Speech   /   Lids, lips and enamel",
        "Left profile   /   Shoulder drape",
        "Right profile   /   Face-framing locks",
        "Back   /   Layered waves",
        "Full bust   /   Boat-neck crepe",
    )
    for i, (img, title) in enumerate(zip(row, labels, strict=True)):
        x, y = 32 + (i % 4) * (w + gap), 171 + (i // 4) * (h + 67)
        sheet.paste(img.resize((w, h), Image.Resampling.LANCZOS), (x, y))
        label(draw, x, y + h + 14, title, 25, TEAL if i in (0, 2) else INK, True)
    draw.line((32, 3064, width - 32, 3064), fill="#bdb6ab", width=1)
    label(
        draw,
        32,
        3089,
        "Cycles   /   Calibrated reference pair   /   Warm studio in AgX   /   40 samples",
        24,
        TEAL,
        True,
    )
    label(
        draw,
        32,
        3133,
        "Meshopt geometry and transcoded KTX2 maps from the packed GLB. "
        "Offline materials approximate the live skin, eye and hair shaders.",
        20,
    )
    draw.text(
        (width - 32, 3090), "GLB   /   " + sha(PACKED)[:16], font=font(23, True), fill=TEAL, anchor="ra"
    )
    save_plate(sheet, "qa_portrait_sheet.png")


def expression_sheet():
    from PIL import Image

    checked_render("expressions", len(EXPRESSIONS) + len(CHANNELS))
    # Two rows of portrait-size combinations, then seven rows of individual
    # controls in canonical order. Each preview includes the articulated eyes.
    cell, gap, top, small = 288, 12, 172, 1780
    hero = 2 * cell + gap
    width = 64 + cell * 8 + 7 * gap
    sheet, draw = plate_frame(
        width,
        small + 7 * 381 + 26,
        "03   /   ARKIT 52",
        "Expression study",
        "Eight studio poses on the packed head, followed by all 52 channels at full strength. "
        "Gaze uses both the eyelid targets and the eye joints.",
    )
    for i, title in enumerate(EXPRESSIONS):
        x, y = 32 + i % 4 * (hero + gap), top + i // 4 * 745
        img = still(f"hero{i}").crop((0, 80, 576, 752))
        sheet.paste(img.resize((hero, 686), Image.Resampling.LANCZOS), (x, y))
        label(draw, x, y + 698, title, 24, INK, True)
    draw.line((32, 1666, width - 32, 1666), fill="#bdb6ab")
    label(draw, 32, 1696, "Individual channels   /   01 to 52", 32, TEAL, True)
    draw.text(
        (width - 32, 1700), "GLB   /   " + sha(PACKED)[:16], font=font(21, True), fill=TEAL, anchor="ra"
    )
    for i, channel in enumerate(CHANNELS):
        x, y = 32 + i % 8 * (cell + gap), small + i // 8 * 381
        img = still(f"channel{i}").crop((0, 40, 312, 404))
        sheet.paste(img.resize((cell, 336), Image.Resampling.LANCZOS), (x, y))
        label(draw, x, y + 347, f"{i + 1:02d}", 17, TEAL, True)
        label(draw, x + 32, y + 346, channel, 18, INK, True)
    x, y = 32 + 4 * (cell + gap), small + 6 * 381
    draw.rectangle((x, y, width - 32, y + 335), fill=INK)
    contact, anatomy = record("contact"), record("anatomy")
    n = len(contact["views"])
    closed = max(sum(d.values()) for row in contact["views"].values() for d in row.values())
    gap_mm = min(
        d["minLidToCorneaMm"] for eye in anatomy["eyes"].values() for d in eye.values() if isinstance(d, dict)
    )
    label(draw, x + 38, y + 32, "Closure and clearance", 31, "#faf2e2", True)
    for j, (value, caption) in enumerate(
        (
            (f"{n} views", "Front, both profiles, oblique, elevated and lower views"),
            (f"{closed} pixels", "Maximum exposed eye or oral interior at full closure"),
            (f"{gap_mm:.3f} mm", "Minimum sampled lid clearance during the blink"),
            (f"{min(record('gaze').values()):.3f} mm", "Minimum sampled clearance with gaze rotation"),
        )
    ):
        label(draw, x + 38, y + 101 + j * 52, value, 22, "#83d5c3", True)
        label(draw, x + 245, y + 101 + j * 52, caption, 22, "#faf2e2")
    save_plate(sheet, "qa_arkit52_sheet.png")


def viseme_sheet():
    """Pair a frontal view with a 1:1 cut from that same decoded pose."""
    from PIL import Image

    checked_render("visemes", len(VISEMES))
    examples = (
        "now / how",
        "teachers / be",
        "could / rewritten",
        "lets / practice",
        "homework",
        "practice / makes",
        "find / interviewer",
        "asks / this",
        "they / this",
    )
    cell, gap, stride = 576, 16, 902
    width = 64 + 3 * cell + 2 * gap
    sheet, draw = plate_frame(
        width,
        172 + 3 * stride + 16,
        "04   /   SPEECH",
        "Visemes and syllables",
        "Nine held poses from the decoded GLB. Each detail shows the mouth at native render resolution.",
    )
    draw.text((width - 32, 124), "GLB   /   " + sha(PACKED)[:16], font=font(19, True), fill=TEAL, anchor="ra")
    for i, (key, example) in enumerate(zip(VISEMES, examples, strict=True)):
        x, y = 32 + i % 3 * (cell + gap), 172 + i // 3 * stride
        img = still("viseme_" + key)
        sheet.paste(img.resize((cell, cell), Image.Resampling.LANCZOS), (x, y))
        sheet.paste(img.crop((288, 672, 864, 920)), (x, y + cell + 4))
        label(draw, x, y + 842, key, 28, TEAL, True)
        label(draw, x + 94, y + 846, example, 23)
    save_plate(sheet, "qa_viseme_syllables_sheet.png")
