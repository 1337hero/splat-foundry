//! Draws sorted splats into a float target, then resolves it to the window or an image.

use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, UVec2, Vec2};
use wgpu::util::{BufferInitDescriptor, DeviceExt};

use crate::camera::Camera;
use crate::order::DepthOrder;
use crate::ply::Splat;

const SCENE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const BACKGROUND: wgpu::Color = wgpu::Color { r: 41.0 / 255.0, g: 39.0 / 255.0, b: 43.0 / 255.0, a: 1.0 };
/// Training supervised about 1536 rows, so smaller outputs are drawn at twice their size.
const FULL_DETAIL_ROWS: u32 = 1400;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ViewUniform {
    world_to_camera: Mat4,
    viewport: Vec2,
    focal: f32,
    _padding: f32,
}

#[derive(Debug)]
struct Model {
    splats: Vec<Splat>,
    order_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    sorted_for: Option<Mat4>,
}

#[derive(Debug)]
struct Scene {
    output_size: UVec2,
    size: UVec2,
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}

#[derive(Debug)]
pub(crate) struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    view_buffer: wgpu::Buffer,
    splat_pipeline: wgpu::RenderPipeline,
    resolve_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    models: Vec<Model>,
    scene: Option<Scene>,
    order: DepthOrder,
}

pub(crate) async fn open_device(adapter: &wgpu::Adapter) -> Result<(wgpu::Device, wgpu::Queue)> {
    let descriptor = wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() };
    adapter.request_device(&descriptor).await.context("opening the GPU")
}

fn pipeline(
    device: &wgpu::Device,
    shader: wgpu::ShaderModuleDescriptor<'_>,
    topology: wgpu::PrimitiveTopology,
    target: wgpu::ColorTargetState,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(shader);
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState { topology, ..Default::default() },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(target)],
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl Renderer {
    pub(crate) fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        output_format: wgpu::TextureFormat,
        models: Vec<Vec<Splat>>,
    ) -> Result<Self> {
        let splat_pipeline = pipeline(
            &device,
            wgpu::include_wgsl!("splat.wgsl"),
            wgpu::PrimitiveTopology::TriangleStrip,
            wgpu::ColorTargetState {
                format: SCENE_FORMAT,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            },
        );
        let resolve_pipeline = pipeline(
            &device,
            wgpu::include_wgsl!("resolve.wgsl"),
            wgpu::PrimitiveTopology::TriangleList,
            output_format.into(),
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let view_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: size_of::<ViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = splat_pipeline.get_bind_group_layout(0);
        let models = models
            .into_iter()
            .map(|splats| Model::new(&device, &layout, &view_buffer, splats))
            .collect::<Result<_>>()?;
        Ok(Self {
            device,
            queue,
            view_buffer,
            splat_pipeline,
            resolve_pipeline,
            sampler,
            models,
            scene: None,
            order: DepthOrder::default(),
        })
    }

    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub(crate) fn draw(&mut self, model: usize, camera: &Camera, output: &wgpu::TextureView, output_size: UVec2) {
        if self.scene.as_ref().is_none_or(|scene| scene.output_size != output_size) {
            self.scene = Some(self.create_scene(output_size));
        }
        let scene = self.scene.as_ref().expect("the scene was created above");
        let model = &mut self.models[model];

        let world_to_camera = camera.view();
        if model.sorted_for != Some(world_to_camera) {
            let indices = self.order.sort(model.splats.iter().map(|splat| splat.position), &world_to_camera);
            self.queue.write_buffer(&model.order_buffer, 0, bytemuck::cast_slice(indices));
            model.sorted_for = Some(world_to_camera);
        }
        let viewport = scene.size.as_vec2();
        let uniform = ViewUniform { world_to_camera, viewport, focal: camera.focal(viewport), _padding: 0.0 };
        self.queue.write_buffer(&self.view_buffer, 0, bytemuck::bytes_of(&uniform));

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = begin_pass(&mut encoder, &scene.view);
            pass.set_pipeline(&self.splat_pipeline);
            pass.set_bind_group(0, &model.bind_group, &[]);
            pass.draw(0..4, 0..model.splats.len() as u32);
        }
        {
            let mut pass = begin_pass(&mut encoder, output);
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, &scene.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
    }

    fn create_scene(&self, output_size: UVec2) -> Scene {
        let factor = if output_size.min_element() < FULL_DETAIL_ROWS { 2 } else { 1 };
        let limit = self.device.limits().max_texture_dimension_2d;
        let size = if output_size.max_element() * factor <= limit { output_size * factor } else { output_size };
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let view = create_texture(&self.device, size, SCENE_FORMAT, usage)
            .create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.resolve_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        Scene { output_size, size, view, bind_group }
    }

    /// Renders one RGBA image without a window.
    pub(crate) fn capture(&mut self, camera: &Camera, size: UVec2) -> Result<Vec<u8>> {
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        let texture = create_texture(&self.device, size, wgpu::TextureFormat::Rgba8Unorm, usage);
        self.draw(0, camera, &texture.create_view(&wgpu::TextureViewDescriptor::default()), size);

        let row = size.x * 4;
        let padded_row = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(padded_row) * u64::from(size.y),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        self.queue.submit([encoder.finish()]);

        let (sender, receiver) = std::sync::mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            sender.send(result).expect("capture waits for the result");
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).context("waiting for the GPU")?;
        receiver.recv().context("the GPU dropped the image")?.context("reading the image")?;
        let pixels = buffer.get_mapped_range(..);
        Ok(pixels.chunks_exact(padded_row as usize).flat_map(|line| &line[..row as usize]).copied().collect())
    }
}

impl Model {
    fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        view_buffer: &wgpu::Buffer,
        splats: Vec<Splat>,
    ) -> Result<Self> {
        let contents: &[u8] = bytemuck::cast_slice(&splats);
        let limit = device.limits().max_storage_buffer_binding_size;
        ensure!(contents.len() as u64 <= limit, "{} splats exceed this GPU's buffer limit", splats.len());
        let splat_buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let order_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (splats.len() * size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: view_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: splat_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: order_buffer.as_entire_binding() },
            ],
        });
        Ok(Self { splats, order_buffer, bind_group, sorted_for: None })
    }
}

fn create_texture(
    device: &wgpu::Device,
    size: UVec2,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: size.x, height: size.y, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

fn begin_pass<'encoder>(
    encoder: &'encoder mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
) -> wgpu::RenderPass<'encoder> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(BACKGROUND), store: wgpu::StoreOp::Store },
        })],
        ..Default::default()
    })
}
