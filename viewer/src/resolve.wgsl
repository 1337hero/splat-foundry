@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var scene_sampler: sampler;

struct Fragment {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> Fragment {
    let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return Fragment(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
}

@fragment
fn fragment(in: Fragment) -> @location(0) vec4f {
    return vec4f(textureSampleLevel(scene, scene_sampler, in.uv, 0.0).rgb, 1.0);
}
