//! The interactive window.

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use glam::{DVec2, UVec2};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

use crate::camera::Camera;
use crate::ply::Splat;
use crate::renderer::{Renderer, open_device};

const DEGREES_PER_PIXEL: f32 = 0.3;
const SPIN_DEGREES_PER_SECOND: f32 = 30.0;
const ZOOM_PER_LINE: f32 = 0.9;
const PIXELS_PER_LINE: f32 = 40.0;

#[derive(Debug)]
pub(crate) struct NamedModel {
    pub(crate) name: String,
    pub(crate) splats: Vec<Splat>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Drag {
    Orbit,
    Pan,
}

#[derive(Debug)]
struct Gpu {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
}

#[derive(Debug)]
struct App {
    pending: Vec<Vec<Splat>>,
    names: Vec<String>,
    shown: usize,
    camera: Camera,
    drag: Option<Drag>,
    cursor: DVec2,
    spinning_since: Option<Instant>,
    gpu: Option<Gpu>,
    failure: Option<anyhow::Error>,
}

pub(crate) fn run(models: Vec<NamedModel>) -> Result<()> {
    let (names, pending) = models.into_iter().map(|model| (model.name, model.splats)).unzip();
    let mut app = App {
        pending,
        names,
        shown: 0,
        camera: Camera::FRONT,
        drag: None,
        cursor: DVec2::ZERO,
        spinning_since: None,
        gpu: None,
        failure: None,
    };
    EventLoop::new().context("connecting to the desktop")?.run_app(&mut app).context("running the window")?;
    app.failure.map_or(Ok(()), Err)
}

impl Gpu {
    fn new(event_loop: &ActiveEventLoop, models: Vec<Vec<Splat>>) -> Result<Self> {
        let attributes = Window::default_attributes().with_inner_size(LogicalSize::new(1100, 1100));
        let window = Arc::new(event_loop.create_window(attributes).context("opening a window")?);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(Box::new(
            event_loop.owned_display_handle(),
        )));
        let surface = instance.create_surface(Arc::clone(&window)).context("creating the drawing surface")?;
        let options = wgpu::RequestAdapterOptions { compatible_surface: Some(&surface), ..Default::default() };
        let adapter = pollster::block_on(instance.request_adapter(&options)).context("finding a GPU")?;
        let info = adapter.get_info();
        println!("GPU: {} ({}, {})", info.name, info.device_pci_bus_id, info.driver_info);
        let (device, queue) = pollster::block_on(open_device(&adapter))?;

        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .context("this GPU cannot draw to the window")?;
        config.format = config.format.remove_srgb_suffix();
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);
        let renderer = Renderer::new(device, queue, config.format, models)?;
        Ok(Self { window, surface, config, renderer })
    }

    fn size(&self) -> UVec2 {
        UVec2::new(self.config.width, self.config.height)
    }

    fn reconfigure(&self) {
        self.surface.configure(self.renderer.device(), &self.config);
        self.window.request_redraw();
    }

    fn draw(&mut self, model: usize, camera: &Camera) -> Result<()> {
        use wgpu::CurrentSurfaceTexture as Frame;
        let (frame, stale) = match self.surface.get_current_texture() {
            Frame::Success(frame) => (frame, false),
            Frame::Suboptimal(frame) => (frame, true),
            Frame::Outdated | Frame::Lost => {
                self.reconfigure();
                return Ok(());
            }
            Frame::Timeout => {
                self.window.request_redraw();
                return Ok(());
            }
            Frame::Occluded => return Ok(()),
            Frame::Validation => anyhow::bail!("the GPU rejected the window surface"),
        };
        let size = self.size();
        self.renderer.draw(model, camera, &frame.texture.create_view(&wgpu::TextureViewDescriptor::default()), size);
        self.window.pre_present_notify();
        frame.present();
        if stale {
            self.reconfigure();
        }
        Ok(())
    }
}

impl App {
    fn redraw(&mut self) -> Result<()> {
        if let Some(last) = self.spinning_since {
            self.camera.turn(last.elapsed().as_secs_f32() * SPIN_DEGREES_PER_SECOND, 0.0);
            self.spinning_since = Some(Instant::now());
        }
        let Some(gpu) = &mut self.gpu else { return Ok(()) };
        gpu.window.set_title(&format!(
            "{}  |  yaw {:.0}  pitch {:.0}  zoom {:.1}x",
            self.names[self.shown],
            self.camera.yaw,
            self.camera.pitch,
            Camera::FRONT.span / self.camera.span
        ));
        gpu.draw(self.shown, &self.camera)?;
        if self.spinning_since.is_some() {
            gpu.window.request_redraw();
        }
        Ok(())
    }

    fn move_cursor(&mut self, cursor: DVec2) {
        let moved = (cursor - self.cursor).as_vec2();
        self.cursor = cursor;
        let Some(gpu) = &self.gpu else { return };
        match self.drag {
            Some(Drag::Orbit) => {
                let degrees = moved * DEGREES_PER_PIXEL / gpu.window.scale_factor() as f32;
                self.camera.turn(-degrees.x, degrees.y);
            }
            Some(Drag::Pan) => self.camera.pan(moved, gpu.size().as_vec2()),
            None => return,
        }
        gpu.window.request_redraw();
    }

    fn press(&mut self, key: &Key, event_loop: &ActiveEventLoop) {
        match key.as_ref() {
            Key::Named(NamedKey::Escape) => event_loop.exit(),
            Key::Named(NamedKey::Tab) => self.shown = (self.shown + 1) % self.names.len(),
            Key::Named(NamedKey::Space) => {
                self.spinning_since = if self.spinning_since.is_some() { None } else { Some(Instant::now()) };
            }
            Key::Character("1") => self.camera = Camera::FRONT,
            Key::Character("2") => self.camera = Camera::FACE,
            Key::Character("3") => self.camera = Camera::LEFT,
            Key::Character("4") => self.camera = Camera::RIGHT,
            Key::Character("5") => self.camera = Camera::BACK,
            _ => return,
        }
        self.request_redraw();
    }

    fn request_redraw(&self) {
        if let Some(gpu) = &self.gpu {
            gpu.window.request_redraw();
        }
    }

    fn fail(&mut self, error: anyhow::Error, event_loop: &ActiveEventLoop) {
        self.failure = Some(error);
        event_loop.exit();
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        match Gpu::new(event_loop, std::mem::take(&mut self.pending)) {
            Ok(gpu) => self.gpu = Some(gpu),
            Err(error) => self.fail(error, event_loop),
        }
        self.request_redraw();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => {
                if let Err(error) = self.redraw() {
                    self.fail(error, event_loop);
                }
            }
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                if let Some(gpu) = &mut self.gpu {
                    (gpu.config.width, gpu.config.height) = (size.width, size.height);
                    gpu.reconfigure();
                }
            }
            WindowEvent::CursorMoved { position, .. } => self.move_cursor(DVec2::new(position.x, position.y)),
            WindowEvent::MouseInput { state: ElementState::Released, .. } => self.drag = None,
            WindowEvent::MouseInput { button: MouseButton::Left, .. } => {
                self.drag = Some(Drag::Orbit);
                self.spinning_since = None;
            }
            WindowEvent::MouseInput { button: MouseButton::Right | MouseButton::Middle, .. } => {
                self.drag = Some(Drag::Pan);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(position) => position.y as f32 / PIXELS_PER_LINE,
                };
                self.camera.zoom(ZOOM_PER_LINE.powf(lines));
                self.request_redraw();
            }
            WindowEvent::KeyboardInput { event, .. } if event.state.is_pressed() && !event.repeat => {
                self.press(&event.logical_key, event_loop);
            }
            _ => {}
        }
    }
}
