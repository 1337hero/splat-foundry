# Splat Foundry

![The demo character turning in the splat viewer](docs/images/turntable.gif)

An experiment: take one photo of a character and a rough splat of the same face, build a solid 3D version that can be relit and seen from any side, then turn that into a Gaussian splat that runs in real time.

The demo character is not a real person. The target photo is a generated image.

![Target photo beside the path-traced 3D model](docs/images/front.jpg)

## See the demo

You need Rust. Nothing else.

```sh
./foundry view
```

## How it works

| Step | What happens |
|---|---|
| `head` | Fits Google's GNM head model to the photo and to three views of a rough reference splat |
| `light` | Renders the plain head under 285 candidate lights and solves for the mix that explains the photo's shading |
| `skin` | Divides that light out of the photo, leaving skin color with no baked-in shadows |
| `body` | Fits a MakeHuman body to the head and shoulders and dresses it in the tank top |
| `hair` | Grows about 100,000 strands from the scalp, plus about 66,000 traced from locks in the photo |
| `paint` | Renders, compares with the photo and corrects the body color, three times |
| `views` | Path traces 252 pictures from all around her |
| `splat` | Trains the real-time splat on those pictures |

[docs/process.md](docs/process.md) explains each step and what went wrong along the way. [docs/results.md](docs/results.md) has the measurements and the known flaws.

## Rebuild the demo

You need:

- Linux, with [Blender](https://www.blender.org) 5.3 on your path and the [MPFB](https://extensions.blender.org/add-ons/mpfb/) add-on (2.0.18) installed in it
- [uv](https://docs.astral.sh/uv/), Rust and ffmpeg
- A GPU that Blender Cycles can use
- For `splat` only: Docker and an AMD card. The container is built for the RX 9070 / R9700 generation (`gfx1201`)

```sh
uv sync --extra head            # Python packages, about 3.3 GB
cp local.env.example local.env  # then choose your GPUs
./foundry model                   # build the 3D model
./foundry check                   # compare it with the photo
docker/build.sh                 # once, for the training container
./foundry views splat             # replaces models/demo.ply
```

The first `head` run also downloads the GNM weights, about 3.4 GB. Everything intermediate goes in `work/`, which git ignores. Run `./foundry` alone to list every step.

This was built and run on AMD cards. `local.env` has a setting for NVIDIA, but it has not been tested, and the training container will not work there.

## Use your own character

Replace `refs/target.png` (1408 × 1408, facing the camera) and `refs/reference_splat.ply`. The reference splat only has to give a believable shape from the side; it can be soft.

The head and light steps should carry over. **The hair, body and clothing steps will need work:** the hairline, parting, strap curves and neckline are numbers tuned for the demo character inside `pipeline/hair/` and `pipeline/body/`.

## Layout

```
foundry      the one command that runs everything
pipeline/    the code, one folder per step, plus checks/
configs/     hair settings and test lights
refs/        the target photo and the reference splat
models/      the finished splat
viewer/      the splat viewer (Rust)
docker/      the splat training container
docs/        process, results and pictures
```

## Built on

[GNM](https://github.com/google/GNM) (Google), [MPFB / MakeHuman](https://static.makehumancommunity.org/mpfb.html), [Blender Cycles](https://www.cycles-renderer.org), and [gsplat](https://github.com/nerfstudio-project/gsplat) through [Painter3000's AMD port](https://github.com/Painter3000/amd-gsplat-rocm72-gfx1201). Each has its own license.

## License

The code is [MIT](LICENSE). That does not cover the character files: the photo and splat in `refs/`, the model in `models/` and the pictures in `docs/images/`.
