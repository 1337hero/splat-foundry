//! Offline viewer for Gaussian splat models.

mod app;
mod camera;
mod order;
mod ply;
mod renderer;

use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Parser;
use glam::UVec2;

use crate::app::NamedModel;
use crate::camera::Camera;
use crate::renderer::{Renderer, open_device};

const CONTROLS: &str = "\
Controls:
  left drag    turn her        1  front      Space  spin
  right drag   move            2  face       Tab    next model
  scroll       zoom            3  left side  Esc    quit
                               4  right side
                               5  back";

/// View one or more Gaussian splat models.
#[derive(Debug, Parser)]
#[command(after_help = CONTROLS)]
struct Args {
    /// Models to load; Tab switches between them at the same angle
    #[arg(required = true, value_name = "MODEL.PLY")]
    models: Vec<PathBuf>,

    /// Save one image of the first model instead of opening a window
    #[arg(long, value_name = "IMAGE.PNG")]
    screenshot: Option<PathBuf>,

    #[arg(long, default_value_t = Camera::FRONT.yaw, allow_negative_numbers = true, requires = "screenshot")]
    yaw: f32,

    #[arg(long, default_value_t = Camera::FRONT.pitch, allow_negative_numbers = true, requires = "screenshot")]
    pitch: f32,

    /// Width and height of the screenshot
    #[arg(long, default_value_t = 1080, value_parser = clap::value_parser!(u32).range(16..=8192), requires = "screenshot")]
    size: u32,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(output) = &args.screenshot {
        let camera = Camera { yaw: args.yaw, pitch: args.pitch, ..Camera::FRONT };
        return save_screenshot(&args.models[0], &camera, UVec2::splat(args.size), output);
    }
    let models = args
        .models
        .iter()
        .map(|path| {
            let splats = ply::load(path)?;
            println!("{}: {} splats", path.display(), splats.len());
            Ok(NamedModel { name: model_name(path), splats })
        })
        .collect::<Result<_>>()?;
    println!("\n{CONTROLS}\n");
    app::run(models)
}

/// Every run saves `model.ply`, so the folder is the useful part of the name.
fn model_name(path: &Path) -> String {
    let folder = path.parent().and_then(Path::file_name);
    let stem = path.file_stem().filter(|stem| *stem != "model");
    stem.or(folder).unwrap_or(path.as_os_str()).to_string_lossy().into_owned()
}

fn save_screenshot(model: &Path, camera: &Camera, size: UVec2, output: &Path) -> Result<()> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .context("finding a GPU")?;
    let (device, queue) = pollster::block_on(open_device(&adapter))?;
    let mut renderer = Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm, vec![ply::load(model)?])?;
    let pixels = renderer.capture(camera, size)?;

    let file = File::create(output).with_context(|| format!("creating {}", output.display()))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), size.x, size.y);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().context("writing the image header")?;
    writer.write_image_data(&pixels).context("writing the image")?;
    writer.finish().context("finishing the image")
}
