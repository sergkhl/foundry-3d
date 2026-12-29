"""Two-view GNM v4 inference, calibrated cameras and neutral face fitting."""

from __future__ import annotations

import json

import numpy as np

from avatar_rig_kit._face3d import ARKIT_NAMES as CHANNELS
from avatar_rig_kit._gnm_eyes import APEX_MM, GLOBE_MM, IRIS_APEX_MM, globe_geometry
from avatar_rig_kit._gnm_io import (
    WORK,
    Frame,
    Head,
    cache,
    checkpoint,
    crops,
    dump,
    fitted_cameras,
    landmark_ids,
    save,
)
from avatar_rig_kit._gnm_lips import fitted_seam
from avatar_rig_kit._portrait import OrthographicCamera, depth_buffer, mix, silhouette_mask, smooth
from avatar_rig_kit.portrait_face import feature_loops, lash_loops, seat_lids


def openxr_to_arkit(head):
    """Resolve channels by name, including bilateral action units and gaze.

    The public v4 file contains the 63 facial controls plus 5 tongue controls.
    OPENXR_HEAD and HEAD share vertex order, but their identity bases differ.
    Apply offsets to the fitted full HEAD neutral, never truncate its identity.
    """
    with np.load(checkpoint("gnm_openxr_head.npz")) as model:
        if (
            str(model["variant"]) != "openxr_head"
            or not np.array_equal(model["triangles"], head.faces)
            or not np.allclose(model["template_vertex_positions"], head.xyz)
        ):
            raise ValueError("Incompatible GNM OPENXR_HEAD topology")
        xr = dict(zip(model["expression_names"], model["expression_basis"], strict=True))
    controls = {}
    bilateral = {
        "browDown": "brow_lowerer",
        "browOuterUp": "outer_brow_raiser",
        "cheekSquint": "cheek_raiser",
        "eyeBlink": "eyes_closed",
        "eyeLookDown": "eyes_look_down",
        "eyeLookUp": "eyes_look_up",
        "eyeSquint": "lid_tightener",
        "eyeWide": "upper_lid_raiser",
        "mouthDimple": "dimpler",
        "mouthFrown": "lip_corner_depressor",
        "mouthLowerDown": "lower_lip_depressor",
        "mouthPress": "lip_pressor",
        "mouthSmile": "lip_corner_puller",
        "mouthStretch": "lip_stretcher",
        "mouthUpperUp": "upper_lip_raiser",
        "noseSneer": "nose_wrinkler",
    }
    for side, key, inward, outward in (("Left", "l", "right", "left"), ("Right", "r", "left", "right")):
        for ar, action in bilateral.items():
            controls[ar + side] = xr[f"{action}_{key}"]
        for direction, target in (("In", inward), ("Out", outward)):
            controls["eyeLook" + direction + side] = xr[f"eyes_look_{target}_{key}"]

    def pair(name, part=""):
        return xr[name + "_l" + part] + xr[name + "_r" + part]

    controls.update(
        browInnerUp=pair("inner_brow_raiser"),
        cheekPuff=pair("cheek_puff"),
        jawForward=xr["jaw_thrust"],
        jawLeft=xr["jaw_sideways_left"],
        jawRight=xr["jaw_sideways_right"],
        jawOpen=xr["jaw_drop"],
        mouthLeft=xr["mouth_left"] * 0.34,
        mouthRight=xr["mouth_right"] * 0.34,
        mouthClose=xr["lips_toward"],
        mouthFunnel=pair("lip_funneler", "b") + pair("lip_funneler", "t"),
        mouthPucker=pair("lip_pucker"),
        mouthRollLower=pair("lip_suck", "b"),
        mouthRollUpper=pair("lip_suck", "t"),
        mouthShrugLower=xr["chin_raiser_b"],
        mouthShrugUpper=xr["chin_raiser_t"],
        tongueOut=xr["tongue_out"],
    )
    if set(controls) != set(CHANNELS):
        raise ValueError("Missing canonical ARKit control")
    deltas = np.array([controls[k] for k in CHANNELS], dtype=float)
    # Eye orientation is provided by tutorFaceDriver. Only the lids follow gaze here.
    deltas[:, head.eye, :] = 0
    return deltas


def predict_landmarks(reference_image=None):
    from gnm.prediction.predictors.backends.tflite import TFLiteOptions
    from gnm.prediction.predictors.core.rectangle import Rectangle
    from gnm.prediction.predictors.landmarks import LandmarkModel

    path = checkpoint("tflite/glr_head_large/model.tflite")
    ids = landmark_ids()
    model = LandmarkModel.from_custom_dir(path.parent, backend_options=TFLiteOptions(num_threads=4))
    # The card is already tightly framed. A face detector tends to re-center
    # the side crop on the visible eye. Seed both boxes in crop coordinates.
    boxes = ((78, 201, 609, 652), (177, 198, 540, 661))
    rois = [
        model.roi_from_box(Rectangle(top_left=np.array(box[:2], float), size=np.array(box[2:], float)))
        for box in boxes
    ]
    prediction = model.predict_from_rois(crops(reference_image), rois, batch_size=1, refinement_steps=2)
    points = prediction.image_coordinates
    sigma = np.sqrt(np.mean(prediction.image_sigmas**2, axis=-1))
    if points.shape != (2, 729, 2) or not np.isfinite(points).all() or not np.all(sigma > 0):
        raise ValueError("Invalid GLR prediction")
    save("glr", points=points, sigma=sigma, ids=ids)


def prediction_context(reference_image=None):
    from gnm.prediction import gnm_loader
    from gnm.prediction.fitter.bounding_box import BoundingBox
    from gnm.prediction.fitter.correspondences import LandmarkCorrespondences
    from gnm.prediction.fitter.landmarks import Landmarks
    from gnm.prediction.fitter.processors import image_io, intrinsics, landmark_weights
    from gnm.prediction.fitter.scenarios import collection_builder, scenario
    from gnm.shape import gnm_numpy

    model = gnm_numpy.GNM.from_custom_file(checkpoint("gnm_head.npz"))
    gnm_loader.register_fitter_vertex_groups(model)
    builder = collection_builder.CollectionBuilder.from_scenario(
        scenario.Scenario.SINGLE_PERSON_IMAGES,
        gnm_np=model,
        image_processor=image_io.ImageProcessor.from_images(crops(reference_image)),
    )
    observed, params = builder.build()
    data = cache("glr")
    if not np.array_equal(data["ids"], landmark_ids()):
        raise ValueError("Mismatched GLR correspondence cache")
    boxes = BoundingBox.create([[78, 201, 687, 853], [177, 198, 717, 859]])
    observed = observed.replace(
        boxes=boxes,
        landmarks=Landmarks.from_same_person_images(
            points=data["points"],
            weights=0.5 / np.maximum(data["sigma"], 1e-3) ** 2,
            correspondences=LandmarkCorrespondences.create(indices=data["ids"]),
        ),
    )
    observed, params = landmark_weights.OutOfFrameWeightsProcessor().process(observed, params)
    # Approximate orthographic with long lenses for PnP, then estimate the
    # separate calibrated cameras on the expression-free shape.
    observed, params = intrinsics.IntrinsicsFromImageSizeProcessor(focal_scale=7.5).process(observed, params)
    return model, observed, params


def regress(reference_image=None):
    import cv2
    from gnm.prediction.fitter.processors.gmr import GMRProcessor
    from gnm.prediction.fitter.processors.pnp_initializer import GNMPnPInitializer
    from gnm.prediction.predictors.backends.tflite import TFLiteOptions
    from gnm.prediction.predictors.gmr import GMRModel

    cv2.setRNGSeed(431)
    checkpoint("tflite/gmr_head/metadata.json")
    path = checkpoint("tflite/gmr_head/model.tflite")
    model, observed, params = prediction_context(reference_image)
    gmr = GMRModel.from_custom_dir(
        path.parent, signature="inference_with_camera_to_image", backend_options=TFLiteOptions(num_threads=4)
    )
    observed, params = GMRProcessor(model=gmr, gnm_np=model, batch_size=1).process(observed, params)
    _, params = GNMPnPInitializer(gnm_np=model, smoothing_window=1).process(observed, params)
    save(
        "gmr",
        **{
            k: np.asarray(getattr(params.gnm, k).value)
            for k in ("identity", "expression", "rotations", "translation")
        },
    )


def fit(reference_image=None):
    import jax.numpy as jnp
    from gnm.prediction.fitter import forward
    from gnm.prediction.fitter.first_order_fitter import FirstOrderFitter
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.scenarios import presets
    from gnm.shape import gnm_jax

    model, observed, params = prediction_context(reference_image)
    warm = {k: getattr(params.gnm, k).replace(value=jnp.asarray(v)) for k, v in cache("gmr").items()}
    params = params.replace(gnm=params.gnm.replace(**warm))
    jax_head = gnm_jax.GNM.from_gnm(model)

    def project(parameters, collection):
        return forward.landmark_fitting_forward(parameters, collection, gnm_jnp=jax_head)

    stages = presets.same_person_preset()
    if any(set(presets.TEMPORAL_TERM_NAMES) - set(stage.disabled_terms) for stage in stages):
        raise ValueError("Temporal smoothing must be off for independent cameras")
    fitter = FirstOrderFitter(
        stages=stages, forward_fn=project, losses=face_losses.build_face_loss(gnm_np=model), verbose=True
    )
    _, result = fitter.process(observed, params)
    prediction = project(result, observed)
    identity = np.asarray(result.gnm.identity.value).reshape(253)
    if not np.isfinite(identity).all():
        raise ValueError("Non-finite shared identity")
    # No per-view expression or eyelid rotation goes into the exported rest mesh.
    xyz = model.vertex_positions_bind_pose(identity, np.zeros(383, np.float32))
    save(
        "first_order",
        xyz=xyz,
        identity=identity,
        joints=model.joint_positions_bind_pose(identity),
        landmarks=np.asarray(prediction.landmarks_2d).reshape(2, -1, 2),
        rotations=np.asarray(result.gnm.rotations.value).reshape(2, 4, 3),
        translation=np.asarray(result.gnm.translation.value).reshape(2, 3),
        K=np.asarray(prediction.camera.intrinsic_matrix).reshape(2, 3, 3),
        transforms=np.asarray(prediction.joint_transforms).reshape(2, 4, 4, 4),
    )


def masks_for_fit(h, xyz, cams, glr):
    """Fixed visibility selection before refinement. No residual-based trimming."""
    from scipy.ndimage import minimum_filter

    ids = glr["ids"]
    frontal_skin = h.g["skin_exterior"] & (h.xyz[:, 1] > 0.166)
    base = (frontal_skin | h.g["eye_interiors"])[ids]
    masks = []
    for i, cam in enumerate(cams):
        z = depth_buffer(cam, xyz, h.faces[h.skin])
        # Account for a pixel of silhouette uncertainty without admitting
        # self-occluded landmarks through the posterior surface.
        x, y = np.rint(cam.project(xyz[ids])).astype(int).clip(0, [767, 1023]).T
        observed = glr["points"][i]
        in_frame = ((observed >= [0, 0]) & (observed <= [767, 1023])).all(1)
        front = minimum_filter(z, size=2)[y, x]
        visible = cam.camera(xyz[ids])[:, 2] <= front + 0.003
        masks.append(base & in_frame & visible & (glr["sigma"][i] <= 4))
    return np.array(masks)


def outline_samples(view, mask):
    """Compare exposed facial contours, excluding hair, lashes and the cut bust.

    Tuple entries are (measurement axis, min/max, fixed image coordinates).
    The under-chin profile uses columns to avoid a nearly horizontal tangent.
    """
    if view == 0:
        rows = np.arange(392, 755, 2)
        specs = [(0, -1, rows), (0, 1, rows)]
    else:
        specs = [(0, 1, np.r_[220:404:2, 432:842:2]), (1, 1, np.arange(450, 618, 2))]
    for axis, sign, fixed in specs:
        scan = mask if axis == 0 else mask.T
        hits = np.argmax(scan[fixed, ::-sign], axis=1)
        edge = scan.shape[1] - 1 - hits if sign == 1 else hits
        yield axis, sign, fixed, edge + 0.5 * sign


def outlines(cam, xyz, faces, view, mask):
    """Intersect scan lines with true projected silhouette segments."""
    uv = cam.project(xyz)
    a, b, c = uv[faces].transpose(1, 0, 2)
    front = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) < (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    f = faces[front]
    edges = np.concatenate([f[:, [i, (i + 1) % 3]] for i in range(3)])
    _, first, times = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    edges = edges[first[times == 1]]
    a, b = uv[edges].transpose(1, 0, 2)
    z = cam.camera(xyz)[:, 2]
    for axis, sign, fixed, target in outline_samples(view, mask):
        rise = b[:, 1 - axis] - a[:, 1 - axis]
        ratio = (fixed[:, None] - a[:, 1 - axis]) / np.where(abs(rise) < 1e-9, 1e-10, rise)
        val = a[:, axis] + ratio * (b[:, axis] - a[:, axis])
        val[(ratio < 0) | (ratio > 1)] = -sign * np.inf
        hit = np.argmax(sign * val, axis=1)
        left, right = edges[hit].T
        t = ratio[np.arange(len(hit)), hit]
        if not isinstance(cam, OrthographicCamera):
            t = t * z[left] / ((1 - t) * z[right] + t * z[left])
        pt = mix(xyz[left], xyz[right], t[:, None])
        gt = np.column_stack((target, fixed))[:, :: 1 if axis == 0 else -1]
        yield axis, pt, gt


def refine(h, xyz, cams, glr, masks, photos):
    """Solve a smooth rest-space residual field on the shared neutral mesh.

    Condition an isotropic displacement field on the two camera Jacobians
    in mm. A 5 mm scale follows features while a 24 mm scale carries the
    correction over the cheeks. Skin, eye joints and intraoral parts are
    transported together. Retain rigid eyes for bone-driven gaze.
    """
    from scipy.linalg import solve
    from scipy.spatial.distance import cdist

    def kernel(a, b):
        d2 = cdist(a, b, metric="sqeuclidean") * 1e6
        return 0.17 * np.exp(-d2 / 50) + 0.83 * np.exp(-d2 / 1152)

    p, dirs, rhs, noise = [], [], [], []
    for vi, cam in enumerate(cams):
        idx = glr["ids"][masks[vi]]
        source = xyz[idx]
        diff = (glr["points"][vi, masks[vi]] - cam.project(source)) / cam.ppm(source)[:, None]
        # Subpixel GLR sigmas correspond to high confidence. Avoid forcing
        # crossing upper/lower lip landmarks through each other on closure.
        sigma = glr["sigma"][vi, masks[vi]]
        p.append(np.repeat(source, 2, axis=0))
        dirs.append(cam.rays(source).reshape(-1, 3))
        rhs.append(diff.ravel())
        noise.append(np.repeat(0.08 + 0.065 * sigma, 2))
        if vi:
            # A single profile still constrains both sides in depth. Keep
            # the frontal image in charge of asymmetry along X and Y.
            p.append(xyz[h.mirror[idx]])
            dirs.append(cam.rays(source)[:, 0] * [-1, 1, 1])
            rhs.append(diff[:, 0])
            noise.append(0.35 + 0.055 * sigma)
        for axis, points, gt in outlines(cam, xyz, h.faces[h.skin], vi, silhouette_mask(photos[vi])):
            points, gt = points[::4], gt[::4]
            p.append(points)
            dirs.append(cam.rays(points)[:, axis])
            rhs.append(((gt - cam.project(points))[:, axis] / cam.ppm(points)).clip(-5, 5))
            noise.append(np.full(len(points), 0.18))
    p, dirs, rhs, noise = np.vstack(p), np.vstack(dirs), np.concatenate(rhs), np.concatenate(noise)
    gram = kernel(p, p) * (dirs @ dirs.T)
    gram.flat[:: len(p) + 1] += noise**2
    coefficients = dirs * solve(gram, rhs, assume_a="pos")[:, None]
    shift = np.vstack([kernel(chunk, p) @ coefficients for chunk in np.array_split(xyz, 22)]) * 0.001
    for side in ("left", "right"):
        group = h.g[side + "_eye"]
        shift[group] = np.mean(shift[group & h.g["irises"]], axis=0)
    return xyz + shift


def fit_errors(h, xyz, cams, glr, masks, photos, faces=None, marks=None):
    faces = h.faces[h.skin] if faces is None else faces
    marks = xyz[glr["ids"]] if marks is None else marks
    result, both = {}, []
    for i, (cam, name, mask) in enumerate(zip(cams, ("front", "right"), masks, strict=True)):
        observed = glr["points"][i, mask]
        measured = cam.project(marks[mask])
        lm = np.linalg.norm(observed - measured, axis=1) / cam.ppm(marks[mask])
        contour = outlines(cam, xyz, faces, i, silhouette_mask(photos[i]))
        sil = np.concatenate(
            [np.linalg.norm(cam.project(p) - gt, axis=1) / cam.ppm(p) for axis, p, gt in contour]
        )
        residual = np.r_[lm, sil]
        both.append(residual)
        result[name] = {
            "yawDegrees": cam.yaw
            if isinstance(cam, OrthographicCamera)
            else float(np.rad2deg(np.arctan2(cam.R[0, 2], cam.R[0, 0]))),
            "landmarks": len(lm),
            "silhouetteSamples": len(sil),
            "landmarkRmsMm": float(np.sqrt(np.mean(lm**2))),
            "silhouetteRmsMm": float(np.sqrt(np.mean(sil**2))),
            "rmsMm": float(np.sqrt(np.mean(residual**2))),
            "p95Mm": float(np.percentile(residual, 95)),
            "maxMm": float(np.max(residual)),
        }
    result["rmsMm"] = float(np.sqrt(np.mean(np.concatenate(both) ** 2)))
    return result


def propagate(h, ids, corrections, distance_mm):
    """Extend a rim constraint by geodesic distance along the skin, never across the opening."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    mask = h.skin & ~h.g["eye_sockets"][h.faces].all(1) & ~h.g["mouth_sock"][h.faces].all(1)
    faces = h.faces[mask]
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    a, b = edges.T
    length = np.linalg.norm(h.xyz[a] - h.xyz[b], axis=1) * 1e3
    graph = csr_matrix((length, (a, b)), shape=(len(h.xyz),) * 2)
    d = dijkstra(graph, directed=False, indices=ids, limit=distance_mm * 2)
    weight = np.exp(-0.5 * (d / 2.5) ** 2) * np.maximum(d, 0.25) ** -1
    weight /= np.maximum(1e-12, weight.sum(axis=0))
    effect = weight.T @ corrections
    effect *= smooth(distance_mm, 0, d.min(0))[:, None]
    effect[ids] = corrections
    return effect


def fit_features(h, xyz, first):
    """Refit contact surfaces to a neutral identity without a live corrector."""
    p = xyz.copy()
    eye, _, lip = feature_loops(h)
    joints = first["joints"].astype(float).copy()
    deltas = openxr_to_arkit(h)

    # The innermost lip loop is occluded, with the outer vermilion
    # untouched. Match opposing edges exactly, including the commissures.
    rim = lip.perimeter()
    p += propagate(h, rim, fitted_seam(lip, p) - p[rim], 3.2)
    # Shape the lip seal and labiodental tuck on the fitted wet and dry
    # rings. The template's jaw-relative actions also move the mentum.
    for action in ("mouthClose", "mouthRollLower", "mouthShrugLower"):
        deltas[CHANNELS.index(action), h.g["skin"]] = 0
    # The dental hinge and tongue blade are built separately in millimeters.
    # Keep just the small supporting motion in the overlying skin.
    tongue = CHANNELS.index("tongueOut")
    jaw = CHANNELS.index("jawOpen")
    deltas[tongue, h.g["skin"]] = 0.215 * deltas[jaw, h.g["skin"]]
    # Protrusion needs incisor disclusion before the lower arch can slide
    # forward. The lip remains sealed while the mandible drops slightly.
    lower = h.g["lower_teeth_and_gums"]
    for action, drop in (("jawForward", 0.18), ("jawLeft", 0.225), ("jawRight", 0.225)):
        deltas[CHANNELS.index(action), lower] += drop * deltas[jaw, lower]
    deltas[CHANNELS.index("cheekPuff"), h.g["mouth_sock"]] *= 0.18

    # Keep the approved brow lowerer in the original bind frame, before
    # projecting its endpoints and enforcing contact at the paired rims.
    for i, side in enumerate(("Left", "Right")):
        eye_mask = h.g[side.lower() + "_eye"]
        joints[2 + i] += (xyz[eye_mask] - first["xyz"][eye_mask]).mean(0)
        height = p[:, 1] - joints[2 + i, 1]
        deltas[CHANNELS.index("browDown" + side)] *= (0.26 + 0.74 * smooth(0.005, 0.018, height))[:, None]

    # Neutral is independent of tiny PCA tails. Keep contacts and reject
    # roundoff before sharing sparse targets across the draw primitives.
    protected = np.unique(np.r_[eye.ravel(), h.mirror[eye].ravel(), rim])
    keep = np.zeros(len(p), bool)
    keep[protected] = True
    deltas[(np.linalg.norm(deltas, axis=2) < 0.000043) & ~keep] = 0
    # The neck continuation is rigidly skinned. Fade the head's expression
    # envelope before the shared boundary to keep every seam watertight.
    # The chin goes well below 200 mm. A height-only fade at that level
    # folds the jaw back through the mental crease at full opening. Keep
    # the GNM mandibular arc down to the hyoid and fade into the seam.
    skin = h.g["skin_exterior"]
    y, z = h.xyz[skin, 1:].T
    influence = smooth(0.170, 0.181, y)
    influence *= np.maximum(smooth(0.170, 0.200, y), smooth(0.060, 0.091, z))
    deltas[:, skin] *= influence[None, :, None]
    deltas[:, h.eye] = 0
    return p, deltas, joints


def orthographic_pair(frame, points, observations, front):
    """Use the camera-calibrated interpupillary plane as the metric origin.

    Fix the side optical axis perpendicular to the front one. In this frame
    the observed side ordinate is a linear combination of the image abscissa,
    the shared model height and a translation. Estimate roll and scale from
    that relation, without using the unknown depth of a profile feature.
    """
    local = frame.local(points) * 1000
    design = np.column_stack((observations[:, 0], local[:, 1], np.ones(len(local))))
    slope, height, intercept = np.linalg.lstsq(design, observations[:, 1], rcond=None)[0]
    roll = np.arctan(slope)
    c, s = np.cos(roll), np.sin(roll)

    def make(yaw, axes, origin, scale):
        r = np.array(axes) @ frame.rotation
        t = [0.0, 0.0, 1.0] - r @ frame.eyes
        k = np.array([[scale, 0.0, origin[0]], [0.0, scale, origin[1]], [0.0, 0.0, 1.0]])
        return OrthographicCamera(r, t, k, yaw)

    straight = make(0.0, np.diag([1, -1, -1]), front.project(frame.eyes), front.ppm(frame.eyes) * 1000.0)
    # The choice of horizontal origin sets the zero of the solved depth.
    anchor = 768.0 * (2.0 / 3.0)
    side = make(
        90.0,
        [[0.0, s, c], [0.0, -c, s], [1.0, 0.0, 0.0]],
        [anchor, intercept + slope * anchor],
        -1000.0 * height * c,
    )
    return [straight, side]


class ProfileField:
    """Transport the shared fit and its 52 actions into the orthographic pair.

    The GLR/GMR camera estimate is an initialization. Treating it as the
    final camera would leave the second view at an oblique yaw. Solve for
    smooth changes of depth and height in a single symmetric field (mm).
    Keep the actual globes rigid, constrain the orbital returns, and fit
    the changing apparent contour in three passes.
    """

    def __init__(self, h, frame, reference, cams, glr, masks, photo, *, bind=False):
        from scipy.linalg import solve

        self.frame = frame
        self.front = fitted_cameras()[0]
        self.ortho, profile = cams
        local = frame.local(reference) * 1000
        # A skin field cannot simultaneously model the surface of the
        # rotating globe. Fit that rigid part independently from the iris.
        pick = masks[1] if bind else masks[1] & ~h.eye[glr["ids"]]
        ids = glr["ids"][pick]
        pixels_per_mm = profile.K[0, 0] / 1000
        r = profile.R[:2] @ frame.rotation[1:].T
        goal = (glr["points"][1, pick] - profile.project(reference[ids])) @ r / pixels_per_mm

        sigma = 0.13 * (1 + 0.3 * glr["sigma"][1, pick])
        constraints = [(local[ids], goal * [0.46, 1.0], sigma)]
        # The global skin reduction and the fixed head outside the orbital
        # patch use the registered cranium. The optical field has no such
        # constraints and gets depth entirely from the side photograph.
        self.datum = None
        if bind:
            self.datum = _bind_depth(frame, profile)
            u, v = np.mgrid[-12:17:7j, -10:10:5j].reshape(2, -1)
            cap = np.sqrt(np.maximum(0.0, 16**2 - u**2 - v**2))
            points = np.column_stack((u + 33.5, v, cap + 0.8))
            dz = self.datum + np.clip(-u * 0.16, -0.12, 0.72) * np.exp(-v * v / 150)
            sigma = (0.07 + 0.21 * (v / 10) ** 2) * 0.8
            constraints.append((points, np.column_stack((np.zeros_like(u), dz)), sigma))
        background = silhouette_mask(photo)
        for step in range(3):
            samples = constraints.copy()
            model = reference if not step else self.transform(reference, h.eye)
            for axis, points, gt in outlines(profile, model, h.faces[h.skin], 1, background):
                points, gt = points[::5], gt[::5]
                current = frame.local(points) * 1000
                source = current.copy()
                if step:
                    for _ in range(4):
                        source[:, 1:] = current[:, 1:] - self.displace(source)
                residual = (gt - profile.project(points)) @ r / pixels_per_mm
                # Fit the exposed face in depth and the underside of the
                # chin in height. A tangent sample supplies one constraint.
                residual[:, axis] = 0.0
                error = current[:, 1:] - source[:, 1:] + residual
                if axis == 0:
                    error[:, 1] = np.minimum(error[:, 1], 11.5)
                sigma = np.full(len(points), 0.077 if axis == 0 else 0.17)
                samples.append((source, error, sigma))
            controls, targets, sigmas = zip(*samples, strict=True)
            self.centers = np.vstack(controls)
            gram = self.kernel(self.centers)
            gram.ravel()[:: len(gram) + 1] += np.concatenate(sigmas) ** 2
            self.weights = solve(gram, np.vstack(targets), assume_a="pos")

    def kernel(self, xyz):
        from scipy.spatial.distance import cdist

        def radial(points):
            d = cdist(xyz, points, metric="sqeuclidean")
            return 0.18 * np.exp(-d / (2 * 12.0**2)) + 0.82 * np.exp(-d / (2 * 34.0**2))

        return 0.5 * (radial(self.centers) + radial(self.centers * [-1, 1, 1]))

    def displace(self, xyz):
        raw = np.vstack(
            [self.kernel(c) @ self.weights for c in np.array_split(xyz, (len(xyz) + 2047) // 2048)]
        )

        if self.datum is not None:
            # Preserve the approved, stiffer supraorbital ridge on the
            # registration surface. Never limit the moving eye field.
            x, y, z = xyz.T
            u = abs(x) - 33.46
            distance = np.sqrt(u**2 + y**2 + (0.64 * (z - 8)) ** 2)
            nasal = smooth(-1, -10, u)
            free = smooth(13.2 - 1.8 * nasal, 19.5 - 1.7 * nasal, distance)
            dz = raw[:, 1] - self.datum
            scale = 0.65 * (1 + nasal)
            support = scale * np.tanh((np.sqrt(dz**2 + 0.015) + dz) / (2 * scale))
            raw[:, 1] = self.datum + mix(support * smooth(6, 12, distance), dz, free)
            raw[:, 0] *= smooth(12, 21, distance)
        return raw

    def transform(self, points, eye):
        local = self.frame.local(points) * 1000
        step = self.displace(local)
        step[eye] = 0.0
        local[:, 1:] += step
        # Undo frontal perspective foreshortening at the jaw and ears. X
        # is orthogonal to both coordinates of the profile image.
        mask = smooth(-6, -32, local[:, 2]) * smooth(36, 56, abs(local[:, 0]))
        mask[eye] = 0.0
        depth = self.front.project(points)[:, 0] - self.ortho.project(points)[:, 0]
        local[:, 0] += mask * depth / self.ortho.ppm(points)
        return self.frame.original(local * 0.001)

    def apply(self, h, xyz, deltas):
        base = self.transform(xyz, h.eye)
        # Transform the endpoint of each sparse action as well as its base.
        # Reusing the initial deltas would drive the lip over the incisors.
        moves = deltas.astype(np.float32).astype(float)
        for d in moves:
            active = np.any(d != 0, axis=1)
            if not active.any():
                continue  # Fitted lip actions are authored after reduction.
            moved = self.transform(xyz[active] + d[active], h.eye[active])
            d[active] = moved - base[active]
        # Taper the lower lip into the mental fold. The profile constraints
        # span the vermilion and the chin, with few data points between.
        # Avoid an abrupt ridge when that strip is reduced to triangles.
        x, y, z = self.frame.local(base).T * 1000
        zone = np.exp(-(((x - 0.30) / 12.5) ** 4)) * smooth(25, 30, z) * h.g["skin_exterior"]
        ridge = 1.08 * np.exp(-(((y + 83.5) / 2.8) ** 2)) - 0.38 * np.exp(-(((y + 89.3) / 3.4) ** 2))
        base -= (zone * ridge * 0.001)[:, None] * self.frame.rotation[2]
        return base, moves


# Registration of the approved head, independent of the new optical fit.
# X and Y in front pixels, magnification in px/m and the profile abscissa
# of the rig datum. Changing the datum would also move the jaw and groom.
_FRONT_BIND_XY = (380.62415183, 431.253240626)
_FRONT_BIND_SCALE = 3789.4243342873
_PROFILE_BIND_X = 497.6032114044

# Photo measurements in the right-hand panel of the side-by-side reference image.
_PROFILE_PUPIL_X = 558.5
_PROFILE_APEX_X = 567.5
# Manually registered wet edges in the locked, 768 px wide front camera.
# Each row is (x, upper y, lower y), from the duct to the temporal corner.
# The sparse GLR observations lie on the lash ridge, outside this opening.
# fmt: off
_APERTURES = (
    (
        (447, 455, 455), (454, 447, 455), (465, 438, 454.5), (478, 429, 456),
        (492, 424, 458), (507, 422, 458.5), (521, 422.5, 458), (536, 426, 455),
        (549, 432, 449), (556, 436, 444), (559.3, 438.8, 438.8),
    ),
    (
        (313.5, 455.5, 455.5), (306, 448, 455.5), (295, 438, 454.9), (282, 429, 456),
        (268, 424, 457.7), (254, 422, 458.4), (239, 423, 457.8), (225, 426, 455),
        (212, 432, 449), (205, 435.5, 443.5), (201.7, 438.2, 438.2),
    ),
)


# Quad column stations, resolving the puncta and both narrow returns.
_LID_STATIONS = np.array([
    0, 2.6, 6.2, 11.5, 17.8, 23.7, 30, 37.5, 45.25, 54.70, 64.75, 74.56, 83.33,
    91.33, 98.10, 102.39, 105.42, 107.66, 109.48, 111.30, 113,
]) / 113

# Upper/lower travel (mm), lateral travel (mm), follicle roll (radians).
# Blink targets a shared contact curve. Solve pitch before compound gaze.
_LID_ACTIONS = (
    ("eyeBlink", None, 0, (0.945, 0.30)),
    ("eyeLookUp", (2.60, 0.75), 0, (0.11, 0)),
    ("eyeLookDown", (-4.10, -2.95), 0, (0.39, 0)),
    ("eyeWide", (3.10, -0.25), 0, (0.095, 0)),
    ("eyeSquint", (-0.72, 2.20), 0, None),
    ("eyeLookIn", (0.53, 0), -0.82, None),
    ("eyeLookOut", (0, 0), 0.82, None),
)
# fmt: on


def _bind_depth(frame, profile):
    scale = profile.K[0, 0] / 1000
    return (_PROFILE_BIND_X - profile.K[0, 2]) / (scale * (profile.R[0] @ frame.rotation[2]))


def _bind_surface(h, xyz, frame, joints):
    """Reconstruct the fixed reduction guide without loading a previous bake.

    A different quadric ordering inside one orbit changes which triangles
    support the eyebrows, lips and hair across the entire head. Use the
    original rest curvature for the registration and reduction only.
    """
    eye, crest, _ = feature_loops(h)
    guide = xyz.copy()
    for j, side in enumerate(("left", "right")):
        center = joints[2 + j] + (frame.eyes - joints[2:].mean(0))
        globe = h.g[side + "_eye"]
        guide[globe] += center - joints[2 + j]
        cap = globe & h.g["eye_interiors"] & (guide[:, 2] > center[2] + 0.010)
        d2 = ((guide[cap, :2] - center[:2]) ** 2).sum(1)
        guide[cap, 2] = center[2] + np.sqrt(0.01417**2 - d2)
        ring = eye if not j else h.mirror[eye]
        lift = np.zeros((len(ring[1]), 3))
        dx = (guide[ring[1, 1:-1], 0] - center[0]) * 1000
        lift[1:-1, 1] = 0.00093 * np.exp(-0.5 * (dx / 7.9) ** 2)
        guide += propagate(h, ring[1], lift, 10)
        region = h.g[side + "_orbital_region"] | (
            (np.linalg.norm(xyz - center, axis=1) < 0.020) & h.g["skin_exterior"]
        )
        region[ring] = region[crest if not j else h.mirror[crest]] = True
        x, y, z = ((guide[region] - center) * 1000).T
        d2 = x * x + y * y
        gap = np.sqrt(np.maximum(0, 15.04**2 - d2)) + 1.05 * np.exp(-d2 / 32) - z
        guide[region, 2] += 0.001 * (gap.clip(0) + 0.09 * np.exp(-abs(gap) / 0.4)) * smooth(1, 3, z)
        ridge = np.zeros((*ring.shape, 3))
        dx = (guide[ring[0, 1:-1], 0] - center[0]) * 1000
        ridge[:, 1:-1, 2] = np.array([[1], [0.12]]) * 0.00096 * np.exp(-0.5 * (dx / 6.9) ** 2)
        guide += propagate(h, ring.ravel(), ridge.reshape(-1, 3), 8)
    return guide


def _fit_gaze_pivots(h, glr, cams, frame):
    """Triangulate the pupils, preserving interpupillary span and one common profile."""
    front, profile = cams
    masks = [h.g[side + "_eye"][glr["ids"]] for side in ("left", "right")]
    xy = np.array([glr["points"][0, mask].mean(0) for mask in masks], float)
    pupils = (xy - front.K[:2, 2]) * [1, -1] / (front.K[0, 0] * 0.001)
    pupils[:, 0] -= pupils[:, 0].mean()
    rotate = profile.R[:2] @ frame.rotation[1:].T
    side = glr["points"][1, masks[1]] - profile.K[:2, 2]
    yz = side.mean(0) @ rotate / (profile.K[0, 0] * 0.001)
    pupils[:, 1] += 0.5 * (yz[0] - pupils[:, 1].mean())
    # The silhouette includes the tear film. Fit a common axial distance
    # to both the apex and the observed pigment plane in the side view.
    x = (np.array([_PROFILE_APEX_X, _PROFILE_PUPIL_X]) - profile.K[0, 2]) / (profile.K[0, 0] * 0.001)
    z = (x - rotate[0, 0] * pupils[:, 1].mean()) / rotate[0, 1]
    depth = np.mean(z - [APEX_MM, IRIS_APEX_MM])
    return np.column_stack((pupils, np.full(2, depth)))


def fit_globes(h, xyz, joints, glr, cams, frame):
    """The cornea, iris and rotation axis are concentric in the frontal frame."""
    centers = _fit_gaze_pivots(h, glr, cams, frame)
    for j, side in enumerate(("left", "right")):
        for _, ids, surface in globe_geometry(h, side):
            xyz[ids] = centers[j] + surface
    joints[2:] = centers
    return centers[:, :2]


def lid_support(h, ids, local):
    """Screened harmonic extension on the exposed skin, with a fixed brow boundary."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import splu

    faces = h.faces[h.skin & ~h.g["eye_sockets"][h.faces].all(1)]
    edges = np.vstack([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    a, b = edges.T
    weights = 1 / np.maximum(0.20, np.linalg.norm(h.xyz[a] - h.xyz[b], axis=1) * 1000) ** 2
    graph = csr_matrix((weights, (a, b)), shape=(len(local),) * 2)
    graph = graph.maximum(graph.T)
    x, y, z = (local - local[ids].mean(0)).T
    patch = (x / 27) ** 2 + (y / 19) ** 2 + (z / 27) ** 2 < 1
    patch &= (local[:, 1] < 10) & (abs(local[:, 0]) > 8) & h.g["skin_exterior"]
    patch &= ~(h.g["left_brow_region"] | h.g["right_brow_region"])
    patch[ids] = False
    free = np.flatnonzero(patch)
    matrix = -graph[free][:, free]
    matrix.setdiag(graph[free].sum(1).A1 + 0.038)
    influence = splu(matrix.tocsc()).solve(graph[free][:, ids].toarray())
    return free, influence


def fit_eyelids(h, base, moves, joints, frame, cams, glr):
    """Work in calibrated millimeters for both the resting lid and its poses."""
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d

    front = cams[0]
    local = frame.local(base) * 1000
    centers = frame.local(joints) * 1000
    pupils = fit_globes(h, local, centers, glr, cams, frame)
    rim, margin, _ = feature_loops(h)
    strips = np.stack((rim, margin, *lash_loops(h)), axis=2)
    for j, (side, sign) in enumerate((("Left", 1), ("Right", -1))):
        rows = strips if not j else h.mirror[strips]
        center = centers[2 + j]
        globe = h.g[side.lower() + "_eye"] & h.g["eye_exteriors"]
        lift = seat_lids(local[globe], center)
        idx = np.unique(rows)
        patch, support = lid_support(h, idx, local)
        # Anchor the nasal return to the bridge as it folds behind the
        # duct. Only the lash-bearing region follows the whole aperture.
        support *= (1 - 0.25 * smooth(-10, -15, sign * (local[patch, 0] - center[0])))[:, None]
        before = local[idx].copy()
        station = _LID_STATIONS
        x, upper, lower = np.array(_APERTURES[j]).T
        sx = x[0] + station * (x[-1] - x[0])
        arc = PchipInterpolator(sign * x, np.array([upper, lower]), axis=1)(sign * sx)
        xy = np.stack((np.broadcast_to(sx, arc.shape), arc), axis=2)
        xy = (xy - front.K[:2, 2]) * [1, -1] / front.ppm(base[0])
        # Carry the outer punctum a fraction of a millimeter laterally.
        # This lets the lid turn behind the tangent to the new dome.
        xy[..., 0] += sign * 0.35 * smooth(0.71, 1, station)
        original = local[rows].copy()
        offset = original[:, :, :, :2] - original[:, :, :1, :2]
        offset[..., 0] *= 0.73
        lateral = smooth(0.51, 0.74, station) * smooth(1, 0.74, station)
        offset[..., 0] += sign * 0.28 * lateral[:, None] * [0, 0.27, 0.72, 1]
        taper = smooth(0, 0.08, np.sin(station * np.pi))
        dy = np.array([0, 0.14, 0.38, 0.74])
        offset[..., 1] = np.array([0.72, -1])[:, None, None] * taper[:, None] * dy
        # The lower fan sits farther down the cheek than the wet margin.
        # Follow the observed profile around the sphere instead of lifting
        # this whole ridge onto a common anterior tangent.
        lower_band = smooth(0.25, 0.60, station) * smooth(1, 0.87, station)
        lower_turn = smooth(0.46, 0.70, station) * smooth(0.94, 0.70, station)
        offset[1, :, :, 1] -= 1.04 * lower_band[:, None] * [0, 0.44, 1, 1.20]
        offset[1, :, :, 0] += sign * 1.32 * lower_turn[:, None] * [0, 0.48, 1, 1.18]
        # Shorter, converging quad columns at the puncta share their
        # outer endpoint. Do not extrapolate a full-width return there.
        shared = rows[:, :, 1] == rows[:, :, 3]
        offset[shared, 1:, 1] *= 0.43
        offset[:, [0, -1], :, 1] = (original[:, [0, -1], :, 1] - original[:, [0, -1], :1, 1]) * 0.50
        target = original.copy()
        target[:, :, :, :2] = xy[:, :, None] + offset
        # Both eyes share the same profile. Keep the fan's attachment
        # above the wet edge and soften its turn into the two canthi.
        target[..., 2] = local[h.mirror[strips], 2]
        thickness = np.array([0.0, 0.33, 0.70, 1.26])
        target[1, :, :, 2] = np.minimum(target[1, :, :, 2], target[1, :, :1, 2] + thickness)
        # Ease the lateral turn into the temple before the contact solve.
        target[..., 0] += sign * (0.70 * smooth(0.64, 0.91, station) * smooth(1.0, 0.91, station))[:, None]
        local[rows] = target
        affected = np.r_[idx, patch]
        delta = moves[:, affected] @ frame.rotation.T * 1000
        layer = np.zeros(len(base))
        thickness = (1 - 0.76 * smooth(0.90, 1.0, station)) * (1 - 0.26 * smooth(0.34, 0.64, station))
        layer[rows] = thickness[:, None] * [0.83, 1.08, 1.38, 1.71]
        local[patch] += support @ (local[idx] - before)
        # The nasal return folds back into the tear lake. Grade it
        # through the lid thickness, leaving the orbital wall in place.
        inward = sign * (target[..., 0] - target[0, 0, 0, 0])
        local[rows, 2] -= 2.2 * smooth(10, 3, inward) * np.linspace(1, 0.5, 4)
        local[rows, 2] -= 0.80 * (smooth(0.54, 0.78, station) * smooth(1, 0.91, station))[:, None]
        contact = lift(local[idx], layer[idx])
        local[idx, 2] += contact
        # Maintain the thickness of the lash ridge along the lateral
        # tangent, where an independent Z projection could shear a fold.
        temporal = smooth(0.65, 0.94, station)[:, None]
        shift = local[rows, 2] - local[rows[:, :, :1], 2]
        tangent = -0.896 * (offset[..., 0] * sign)
        tangent[1] -= 1.27 * lower_band[:, None] * [0, 0.60, 1, 1.34]
        local[rows, 2] -= temporal * np.minimum(shift - tangent, 0)
        arc = smooth(0.70, 0.86, station) * smooth(1.0, 0.92, station)
        local[rows, 2] += 0.20 * arc[:, None]
        nasal = np.exp(-(((station - 0.31) / 0.115) ** 2))
        local[rows[1], 2] += nasal[:, None] * [0.0, 0.12, 0.31, 0.56]
        local[patch, 2] += support @ (
            local[idx, 2] - target.reshape(-1, 3)[np.unique(rows, return_index=True)[1], 2]
        )
        # The lower temporal return spans longer triangles after
        # simplification. Give its chord clearance from the socket wall.
        x, y, _ = (local[patch] - center).T
        lower = smooth(4, 10, sign * x) * smooth(-6, -10, y)
        local[patch, 2] += lift(local[patch], 1.71 + 0.41 * lower)
        # One common tangent into the temporal seam keeps the upper
        # and lower return from crossing during partial closure.
        local[rows[:, -2]] = 0.5 * (local[rows[:, -3]] + local[rows[:, -1]])
        original = local[rows].copy()
        # Extend a paired lid displacement to the surrounding skin. Keep
        # the rim welded for every expression that can coexist with blink.
        ids = np.zeros(len(base), int)
        ids[affected] = np.arange(len(affected))
        lookup = ids[rows]
        tips = lookup[:, :, 0]
        delta[:, tips] = delta[:, tips].mean(1, keepdims=True)
        xmid = (xy[:, :, 0].mean(0) - pupils[j, 0]) * sign
        span = np.sin(station * np.pi)
        travel = smooth(0, 0.23, span)
        center_weight = np.exp(-((xmid / 12.0) ** 4)) * travel
        tarsus = smooth(-2, 2, local[patch, 1]) * smooth(53, 39, abs(local[patch, 0]))
        strength = support.sum(1)
        for action, amount, lateral, roll in _LID_ACTIONS:
            k = CHANNELS.index(action + side)
            pose = original.copy()
            if amount is None:
                contact = mix(original[0, :, 0], original[1, :, 0], 0.78)
                contact[:, 2] = original[:, :, 0, 2].max(0)
                pose += (contact - original[:, :, 0])[:, :, None]
                pose[:, :, 0] = contact
                # Let the last canthal fold converge along the tangent
                # of the closed rim instead of swinging across the tip.
                along = sign * np.gradient(contact[:, 1], contact[:, 0])
                pose[..., 1] += smooth(0.91, 0.99, station)[:, None] * along[:, None] * sign * offset[..., 0]
            else:
                pose[..., 1] += np.array(amount)[:, None, None] * center_weight[None, :, None]
                pose[..., 0] += sign * lateral * center_weight[:, None]
            # Roll the lash-bearing strip, the actual support frame for
            # individual fibers. On closure the lower fan turns down
            # alongside the upper one. Leave both shared corners fixed.
            if roll is not None:
                angle = np.array(roll)[:, None] * smooth(0.15, 0.45, station) * smooth(0.99, 0.68, station)
                c, s = np.cos(angle), np.sin(angle)
                y, z = np.moveaxis(pose[:, :, 3, 1:] - pose[:, :, 2, 1:], -1, 0)
                pose[:, :, 3, 1] += (c - 1) * y - s * z
                pose[:, :, 3, 2] += (c - 1) * z + s * y
            # A morph linearly interpolates the chord. Solve for the
            # smallest endpoint lift clearing the globe along that chord.
            reserve = np.zeros(rows.shape[:2])
            for w in (0.25, 0.5, 0.75, 1.0):
                # The support sphere encloses the entire rotating dome,
                # including a stationary cornea under a moving lid.
                gap = lift(mix(original, pose, w), layer[rows] - 0.075)
                reserve = np.maximum(reserve, gap.max(axis=-1) / w)
            if lateral:
                for pitch in ("eyeLookUp", "eyeLookDown"):
                    motion = delta[CHANNELS.index(pitch + side), lookup]
                    for w in (0.25, 0.5, 0.75, 1.0):
                        gap = lift(pose + w * motion, layer[rows] - 0.15)
                        reserve = np.maximum(reserve, gap.max(axis=-1))
            if amount is None:
                reserve[:] = reserve.max(0)
            # Blend the interpolated lift along the tarsus. A moving cap
            # needs a tangent rather than a secant through compound gaze.
            reserve = np.maximum(reserve, gaussian_filter1d(maximum_filter1d(reserve, 5, axis=-1), 1.25))
            reserve *= travel
            pose[..., 2] += reserve[:, :, None]
            posed = local.copy()
            posed[rows] = pose
            # The flexible lid glides across the fat pad. Preserve more
            # of the tangent of the motion near the lash-bearing margin.
            motion = support @ (posed[idx] - local[idx])
            if action == "eyeSquint":
                # The lid tightener also contracts the infraorbital cheek.
                # Return the free harmonic weight to that native motion so
                # the mobile patch meets the unchanged cheek continuously.
                motion += (1 - strength[:, None]) * delta[k, len(idx) :]
            elif action == "eyeLookDown":
                motion[:, 1] /= np.sqrt(strength).clip(0.25)
            elif action in ("eyeLookUp", "eyeWide"):
                # The tarsal plate slides as a unit near the roots.
                # Follow the local mean instead of attenuating it twice.
                motion[:, 1] /= strength.clip(0.06) ** (0.8 * tarsus)
                motion[:, 1] *= 1 + 0.09 * strength * tarsus
            posed[patch] += motion
            posed[patch, 2] += lift(posed[patch], 1.38)
            if action == "eyeBlink":
                posed[patch, 2] += 1.1 * smooth(0, 4, local[patch, 1] - posed[patch, 1])
            delta[k] = posed[affected] - local[affected]
        moves[:, affected] = (delta * 0.001) @ frame.rotation
    joints[2:] = frame.original(centers[2:] * 0.001)
    base[:] = frame.original(local * 0.001)


def _brow_motion(h, frame, guide, stable, joints, depth):
    """Apply the existing pitch and widening response on the registered cranium."""
    up, forward = frame.rotation[1:]
    for i, side in enumerate(("Left", "Right")):
        center = joints[2 + i] - joints[2:].mean(0) + frame.eyes + 0.001 * depth * forward
        x, y, z = ((guide - center) @ frame.rotation.T * 1000).T
        x *= 1 - 2 * i
        orbit = np.exp(-((x / 14.8) ** 4)) * smooth(1, 9, z) * smooth(-18, -6.3, y)
        falloff = orbit * smooth(24, 7, y) * h.g["skin_exterior"]
        falloff[falloff < 0.008] = 0
        arc = smooth(-7, 1.9, y)
        shift = mix(0.24, 0.57, arc)[:, None] * up + mix(0.22, 0.06, arc)[:, None] * forward
        stable[CHANNELS.index("eyeLookUp" + side)] = 0.001 * falloff[:, None] * shift

        # Retain the brow response to the widener outside the mobile lid.
        hood = np.exp(-(((x + 6) / 6.1) ** 2 + ((y - 4.3) / 5) ** 2))
        hood *= smooth(5, 13, z) * h.g["skin_exterior"]
        hood[hood < 0.05] = 0
        wide = CHANNELS.index("eyeWide" + side)
        stable[wide] *= 0.85
        stable[wide] += 0.0011 * hood[:, None] * up


def project_identity(reference_image=None):
    h = Head()
    first, glr = cache("first_order"), cache("glr")
    p, raw, photos = first["xyz"].astype(float), fitted_cameras(), crops(reference_image)
    free_masks = masks_for_fit(h, p, raw, glr)
    initial = fit_errors(h, p, raw, glr, free_masks, photos)
    p = refine(h, p, raw, glr, free_masks, photos)
    p, delta, joints = fit_features(h, p, first)
    calibrated = fit_errors(h, p, raw, glr, free_masks, photos)
    sel = free_masks[1]
    # Keep the scale of the approved front registration independent of
    # the optical fit. The same metric frame drives the teeth and groom.
    front = raw[0]
    origin = np.linalg.solve(front.K, [*_FRONT_BIND_XY, 1])
    world = np.linalg.solve(front.R, origin * (front.K[0, 0] / _FRONT_BIND_SCALE) - front.t)
    frame = Frame(world)
    guide = _bind_surface(h, p, frame, joints)
    cams = orthographic_pair(frame, guide[glr["ids"][sel]], glr["points"][1, sel], raw[0])
    save("orthographic", R=[c.R for c in cams], t=[c.t for c in cams], K=[c.K for c in cams])
    # Freeze the two visibility sets BEFORE changing the shape. Retain the
    # full original selection for a second, independently reported control.
    masks = masks_for_fit(h, first["xyz"], cams, glr)
    before = fit_errors(h, p, cams, glr, masks, photos)
    bind = ProfileField(h, frame, guide, cams, glr, masks, photos[1], bind=True)
    guide, stable = bind.apply(h, guide, delta)
    _brow_motion(h, frame, guide, stable, joints, bind.datum)
    field = ProfileField(h, frame, p, cams, glr, masks, photos[1])
    # Only the mobile eye patch uses the free solution. Keep both its
    # neutral and endpoint transitions below the brow and off the nose.
    x, y, z = (frame.local(p) * 1000).T
    x = abs(x)
    support = np.hypot((x - 33.46) / 26, y / 20)
    w = smooth(1.28, 0.96, support) * smooth(9.5, 6.55, y) * smooth(7, 14, x) * smooth(-18, -1, z)
    brow = h.g["left_brow_region"] | h.g["right_brow_region"] | h.g["middle_brow_region"]
    w[brow | h.g["forehead_region"] | h.g["nose_region"]] = 0
    w[h.eye] = 1
    for strip in (*feature_loops(h)[:2], *lash_loops(h)):
        w[strip] = w[h.mirror[strip]] = 1
    p, delta = field.apply(h, p, delta)
    fit_eyelids(h, p, delta, joints, frame, cams, glr)
    p = mix(guide, p, w[:, None])
    delta = mix(stable, delta, w[None, :, None])
    # Mask the skin before attaching the tear film, conjunctiva and fibers.
    # Filtering just the accessory deltas would open their shared splits.
    y = (p - frame.eyes) @ frame.rotation[1] * 1000
    for name, motion in zip(CHANNELS, delta, strict=True):
        if name.startswith(("mouth", "jaw", "tongue", "cheekPuff")):
            motion *= smooth(-25, -47, y)[:, None]
        elif name.startswith(("cheekSquint", "noseSneer")):
            motion *= smooth(3, -3, y)[:, None]
    # Registration stays fixed at the calibrated bind origin. A shift of
    # the physical pivots must not move the cranium, cameras or garment.
    socket_centers = frame.eyes + 0.001 * bind.datum * frame.rotation[2] + joints[2:] - joints[2:].mean(0)
    socket_radii = np.full(2, GLOBE_MM)
    refined = fit_errors(h, p, cams, glr, masks, photos)
    print(json.dumps(refined, indent=2))
    save(
        "neutral",
        xyz=p,
        reduction=guide,
        joints=joints,
        socket_centers=socket_centers,
        socket_radii=socket_radii,
        deltas=delta.astype(np.float32),
        masks=masks,
        free_masks=free_masks,
    )
    dump(
        WORK / "fit.json",
        {
            "initial": initial,
            "freePoseRefined": calibrated,
            "beforeOrthographicCorrection": before,
            "refined": refined,
        },
    )
