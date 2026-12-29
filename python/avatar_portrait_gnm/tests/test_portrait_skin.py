"""Skin projection math and detail maps on small synthetic, linear inputs."""

import numpy as np
import pytest
from avatar_portrait_gnm import portrait_skin as skin
from avatar_rig_kit._portrait import area_resize, linear_to_srgb, srgb_to_linear


def test_linear_exposure_uses_only_shared_unclipped_samples():
    swatches = np.array([[117, 153, 83], [86, 128, 95], [164, 130, 92]], np.uint8)
    reference = srgb_to_linear(np.tile(swatches, (3, 1)))
    np.testing.assert_allclose(linear_to_srgb(reference), np.tile(swatches, (3, 1)), atol=1e-4)
    other = reference * [0.8, 1.1, 0.7]
    other[0] = [0.4, 0.5, 0.3]  # Local shadow or highlight.
    other[4:6] = [1.0, 0.9, 0.9]  # Clipped red.
    other[6:] *= 3  # Visible in only one camera.
    overlap = np.arange(9) < 6
    np.testing.assert_allclose(skin.exposure_gain(reference, other, overlap), 1 / np.array([0.8, 1.1, 0.7]))
    np.testing.assert_array_equal(skin.exposure_gain(reference, other, ~np.ones(9, bool)), np.ones(3))
    with pytest.raises(ValueError):
        skin.exposure_gain(reference, other[:-1], overlap)


@pytest.mark.parametrize("mm", [2.5, 20.0, 60.0, 105.0])
@pytest.mark.parametrize("cone", [0, 12])
def test_inward_rays_hit_the_nearest_opposite_surface_in_millimeters(mm, cone):
    # A triangle fan at z = 0, two rear planes and one unreferenced vertex.
    # The center rays hit shared edges. The far plane must never win.
    plane = np.array([[0, 0, 0], [-0.1, -0.1, 0], [0.1, -0.1, 0], [0.1, 0.1, 0], [-0.1, 0.1, 0]])
    fan = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]])
    p = np.vstack((plane, plane - [0, 0, 0.112], plane - [0, 0, mm / 1000], plane[:1]))
    f = np.vstack((fan, fan[:, ::-1] + 5, fan[:, ::-1] + 10))
    thickness = skin.raycast_thickness_mm(p, f, cone_degrees=cone)
    assert thickness[0] == pytest.approx(mm)
    assert thickness[-1] == 120
    short = skin.raycast_thickness_mm(p, f, max_mm=mm / 2, cone_degrees=cone)
    assert short[0] == pytest.approx(mm / 2)
    np.testing.assert_array_equal(skin.raycast_thickness_mm(plane, fan), np.full(5, 120))


def test_thickness_falloff_is_monotone_and_holes_stay_dark():
    distance = np.array([0, 2, 5, 30, 120], dtype=np.uint8)
    plain = skin.thickness_channel(distance)
    thin = skin.thickness_channel(distance, 1)
    assert plain[0] == thin[0] == 1
    assert np.all(np.diff(plain) < 0) and np.all(np.diff(thin) < 0)
    assert thin[-1] < 0.001 and np.all(thin[1:] > plain[1:])
    with pytest.raises(ValueError):
        skin.thickness_channel([np.nan, 1])
    with pytest.raises(ValueError):
        skin.thickness_channel([-1])


def test_roughness_accounts_for_unresolved_normals_once_without_oil_weighting():
    orm = np.empty((4, 8, 4), np.float32)
    orm[:, ::2] = [1, 0.2, 0, 0]
    orm[:, 1::2] = [0, 0.4, 1, 1]
    original = orm.copy()
    normal = np.full((8, 8, 3), [0.5, 0.5, 1], np.float32)
    smooth = skin.roughness_variance_mipmaps(orm, normal)
    # Unit tangent-space normals alternate +/-0.6 in X with a common Z of 0.8.
    normal[::2] = [0.2, 0.5, 0.9]
    normal[1::2] = [0.8, 0.5, 0.9]
    rough = skin.roughness_variance_mipmaps(orm, normal)
    assert [m.shape[:2] for m in rough] == [(4, 8), (2, 4), (1, 2), (1, 1)]
    np.testing.assert_array_equal(original, orm)
    np.testing.assert_array_equal(original, rough[0])
    mean_r4 = (0.2**4 + 0.4**4) / 2
    for mip, flat in zip(rough[1:], smooth[1:], strict=True):
        np.testing.assert_allclose(mip[..., [0, 2, 3]], 0.5)
        np.testing.assert_allclose(flat[..., 1], mean_r4**0.25, atol=1e-6)
        np.testing.assert_allclose(mip[..., 1], (mean_r4 + 0.36) ** 0.25, atol=1e-6)
        assert mip.dtype == orm.dtype
    with pytest.raises(ValueError):
        skin.roughness_variance_mipmaps(orm[..., :3], normal)
    with pytest.raises(ValueError):
        skin.roughness_variance_mipmaps(orm, normal * 0 + 0.5)


def test_fractional_area_filter_preserves_each_linear_channel_on_odd_sizes():
    rgba = np.random.default_rng(3).integers(0, 256, (7, 13, 4), dtype=np.uint8)
    np.testing.assert_allclose(area_resize(rgba, 3, 6).mean((0, 1)), rgba.mean((0, 1)), rtol=2e-7)
    normals = np.full((21, 13, 3), [128, 128, 255], np.uint8)
    base, one, two = skin.roughness_variance_mipmaps(rgba, normals, levels=2)
    np.testing.assert_array_equal(base, rgba)
    assert one.shape == (3, 6, 4) and two.shape == (1, 3, 4)
    assert one.dtype == two.dtype == rgba.dtype
    expected = np.rint(area_resize(rgba, 3, 6))
    np.testing.assert_array_equal(one[..., [0, 2, 3]], expected[..., [0, 2, 3]])


@pytest.mark.parametrize("size", [128, 256])
def test_micro_pores_share_the_same_height_and_roughness_field(size):
    tile = skin.micro_pore_tile(size)
    assert tile.shape == (size, size, 4) and tile.dtype == np.uint8
    np.testing.assert_array_equal(tile, skin.micro_pore_tile(size, seed=9474))
    assert not np.array_equal(tile, skin.micro_pore_tile(size, seed=1))
    xy = tile[..., :2] / 127.5 - 1
    power = (xy**2).sum(-1)
    # The shader multiplies ambient light by B. Depressions have less
    # visibility, with a correlated increase in slope variance in A.
    visibility, roughness = tile[..., 2:].astype(float).transpose(2, 0, 1)
    cavity = 255 - visibility
    assert np.all(power < 1) and np.ptp(cavity) > 200
    assert np.corrcoef(power.ravel(), roughness.ravel())[0, 1] > 0.7
    assert roughness[cavity > 210].mean() > roughness[cavity == 0].mean()
    assert np.corrcoef(cavity.ravel(), roughness.ravel())[0, 1] > 0.5
    assert visibility.mean() > 240


def test_wrinkle_tile_has_four_localized_masks_and_directional_arkit_controls():
    tile = skin.wrinkle_tile()
    assert tile.shape == (128, 128, 4) and tile.dtype == np.uint8
    np.testing.assert_array_equal(tile, skin.wrinkle_tile())
    assert np.all(tile.max(axis=(0, 1)) > 220)
    rest = skin.wrinkle_normal_roughness(tile, {})
    np.testing.assert_array_equal(rest, np.broadcast_to([128, 128, 255, 0], rest.shape))
    for channel, action in enumerate(("mouthSmile", "browDown", "browOuterUp", "cheekSquint")):
        both = skin.wrinkle_normal_roughness(tile, {action + "Left": 1, action + "Right": 1})
        np.testing.assert_allclose(both[..., 3], np.rint(0.09 * tile[..., channel]), atol=1)
        assert np.any(both[..., :2] != 128)
    left = skin.wrinkle_normal_roughness(tile, {"mouthSmileLeft": 1})
    assert not np.any(left[:, :64, 3]) and np.any(left[:, 64:, 3])
    np.testing.assert_array_equal(left, skin.wrinkle_normal_roughness(tile, {"mouthSmileLeft": 1.5}))
    with pytest.raises(ValueError):
        skin.wrinkle_normal_roughness(tile, {"cheekSquintLeft": np.nan})


def test_calibrated_projection_masks_occlusions_and_corrects_linear_shading():
    from avatar_rig_kit._portrait import OrthographicCamera

    cam = OrthographicCamera(np.eye(3), np.zeros(3), np.diag([100, 100, 1]), 0)
    points = np.array(
        [[0.02, 0.02, 1], [0.03, 0.02, 1], [0.03, 0.02, 1.02], [-0.2, 0.02, 1], [0.01, 0.02, 1]]
    )
    normals = np.array([[0, 0, -1], [0.6, 0, -0.8], [0, 0, -1], [0, 0, -1], [0, 0, 1]])
    color = np.full((6, 6, 3), [0.3, 0.2, 0.1], np.float32)
    confidence = np.ones((6, 6))
    depth = np.ones_like(confidence)
    rgb, weight = skin.projected_samples(cam, points, normals, depth, (color, confidence))
    # The second sample has a smaller diffuse term, the last three are hidden,
    # beyond the camera crop and back-facing, respectively.
    np.testing.assert_allclose(weight.ravel(), [1, 0.8**4, 0, 0, 0])
    assert np.all(rgb[1] > rgb[0])
    np.testing.assert_allclose(rgb[:, 0] / rgb[:, 1], 1.5, rtol=1e-6)
