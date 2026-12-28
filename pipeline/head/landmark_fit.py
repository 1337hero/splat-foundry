"""Fit one shared GNM identity to s11 plus splat views with known cameras. usage: fit.py <image_dir> <cams.json> <out_dir> <steps> <s11_fov>"""

import dataclasses, json, pickle, sys, time, pathlib
import jax.numpy as jnp, numpy as np
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection, first_order_fitter, forward, parameter_container, parameters, pytree, sample_data_loader
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import (
    box,
    gmr as gmr_proc,
    intrinsics,
    landmark_weights,
    landmarks as lm_proc,
    pipeline,
    pnp_initializer,
)
from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr, landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_jax, gnm_numpy

src, out = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[3])
cams, steps, s11_fov = json.load(open(sys.argv[2])), int(sys.argv[4]), float(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
v = dict(version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
S = scenario.Scenario.SINGLE_PERSON_IMAGES
sample = sample_data_loader.load_sample(str(src))
g = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, **v)
gj = gnm_jax.GNM.from_gnm(g)
sharing = parameters.CameraSharing(intrinsics=parameter_container.ParameterSharing.PER_FRAME_VIEW)
b = collection_builder.CollectionBuilder.from_scenario(S, gnm_np=g, image_processor=sample.image_processor, camera_sharing=sharing)
size = sample.images.shape[1]
known = [cams.get(p.stem, [size / 2 / np.tan(np.radians(s11_fov) / 2), size / 2, size / 2]) for p in sample.media_paths]


@pytree.pytree_dataclass
class KnownIntrinsics(intrinsics.IntrinsicsFromImageSizeProcessor):
    def process(self, collection, parameters):
        k = np.asarray(known, np.float32)[None, :, None]
        cam = parameters.camera
        cam = dataclasses.replace(
            cam,
            focal_length=cam.focal_length.update(jnp.asarray(k[..., [0, 0]])),
            principal_point=cam.principal_point.update(jnp.asarray(k[..., 1:])),
        )
        return collection, parameters.replace(camera=cam)


fwd = lambda parameters, collection: forward.landmark_fitting_forward(gnm_jnp=gj, parameters=parameters, collection=collection)
stages = (
    ()
    if steps == 0
    else tuple(
        dataclasses.replace(
            x,
            num_steps=steps,
            learning_rate=presets.warmup_cosine_schedule(steps),
            overrides={**x.overrides, 'camera.focal_length.optimize': False, 'camera.principal_point.optimize': False},
        )
        for x in presets.same_person_preset()
    )
)
fitter = (
    None
    if steps == 0
    else first_order_fitter.FirstOrderFitter(stages=stages, forward_fn=fwd, losses=face_losses.build_face_loss(gnm_np=g), verbose=False)
)
cache = src.parent / f'{src.name}_detections.pkl'
if not cache.exists():
    lm = landmarks.LandmarkModel.from_remote(**v, preset=catalog.LandmarkModelPreset.VIT_LARGE)
    gm = gmr.GMRModel.from_remote(**v, preset=catalog.GMRModelPreset.VIT_LARGE, signature='inference_with_camera_to_image')
    detected = pipeline.ProcessorPipeline(
        processors=(
            b.processors[0],
            box.IndependentImageBoxProcessor(detector=iterative_detector.IterativeDetector(model=lm)),
            lm_proc.DenseLandmarksProcessor(model=lm, refinement_steps=0),
            *b.processors[1:],
            landmark_weights.OutOfFrameWeightsProcessor(),
            KnownIntrinsics(),
            gmr_proc.GMRProcessor(model=gm, gnm_np=g),
        )
    ).process(collection.Collection(), parameters.FittingParameters())
    cache.write_bytes(pickle.dumps(detected))
if steps == 0:
    sys.exit()
obs, par = pipeline.ProcessorPipeline(processors=(KnownIntrinsics(), pnp_initializer.GNMPnPInitializer(gnm_np=g), fitter)).process(
    *pickle.loads(cache.read_bytes())
)
o = fwd(par, obs)
pts, fit = np.asarray(obs.points[0, :, 0]), np.asarray(o.landmarks_2d[0, :, 0])
err = np.linalg.norm(pts - fit, axis=-1)
names = [p.name for p in sample.media_paths]
for i, n in enumerate(names):
    print(f'{n}: landmark error median {np.median(err[i]):.2f}px p95 {np.percentile(err[i], 95):.2f}px')
W, K = (np.asarray(m) for m in o.camera.get_opencv_matrices())
np.savez(
    out / 'fit.npz',
    identity=np.asarray(par.gnm.identity.value),
    expression=np.asarray(par.gnm.expression.value),
    rotations=np.asarray(par.gnm.rotations.value),
    translation=np.asarray(par.gnm.translation.value),
    K=K,
    W=W,
    images=np.asarray(sample.images),
    names=names,
    points=pts,
    fitted=fit,
    weights=np.asarray(obs.landmarks.weights),
    vertices=np.asarray(o.gnm_output.vertices),
)
print(f'done {time.time() - t0:.0f}s')
