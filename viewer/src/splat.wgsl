struct View {
    world_to_camera: mat4x4f,
    viewport: vec2f,
    focal: f32,
}

struct Splat {
    position: vec3f,
    opacity: f32,
    color: vec3f,
    covariance_diagonal: vec3f,
    covariance_off_diagonal: vec3f,
}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> splats: array<Splat>;
@group(0) @binding(2) var<storage, read> order: array<u32>;

const NEAR = 0.05;
const MAX_EXTENT_SIGMAS = 3.33;
// gsplat drops fainter contributions during training, so drawing them adds a haze.
const MIN_ALPHA = 1.0 / 255.0;

struct Fragment {
    @builtin(position) position: vec4f,
    @location(0) sigmas: vec2f,
    @location(1) @interpolate(flat) color: vec4f,
}

@vertex
fn vertex(@builtin(vertex_index) corner_index: u32, @builtin(instance_index) instance: u32) -> Fragment {
    let splat = splats[order[instance]];
    let seen = (view.world_to_camera * vec4f(splat.position, 1.0)).xyz;
    var out: Fragment;
    if seen.z < NEAR || splat.opacity < MIN_ALPHA {
        out.position = vec4f(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    let d = splat.covariance_diagonal;
    let o = splat.covariance_off_diagonal;
    let covariance = mat3x3f(d.x, o.x, o.y, o.x, d.y, o.z, o.y, o.z, d.z);
    let rotation = mat3x3f(view.world_to_camera[0].xyz, view.world_to_camera[1].xyz, view.world_to_camera[2].xyz);
    let to_camera = transpose(rotation);
    let gradient_x = to_camera * (vec3f(1.0, 0.0, -seen.x / seen.z) * view.focal / seen.z);
    let gradient_y = to_camera * (vec3f(0.0, 1.0, -seen.y / seen.z) * view.focal / seen.z);
    let xx = dot(gradient_x, covariance * gradient_x);
    let yy = dot(gradient_y, covariance * gradient_y);
    let xy = dot(gradient_x, covariance * gradient_y);

    let middle = 0.5 * (xx + yy);
    let spread = length(vec2f(0.5 * (xx - yy), xy));
    let angle = 0.5 * atan2(2.0 * xy, xx - yy);
    let major = vec2f(cos(angle), sin(angle));
    let minor = vec2f(-major.y, major.x);

    let corner = vec2f(f32(corner_index & 1u), f32(corner_index >> 1u)) * 2.0 - 1.0;
    out.sigmas = corner * min(MAX_EXTENT_SIGMAS, sqrt(2.0 * log(splat.opacity / MIN_ALPHA)));
    let offset = major * out.sigmas.x * sqrt(middle + spread) + minor * out.sigmas.y * sqrt(max(middle - spread, 0.0));
    let pixel = seen.xy / seen.z * view.focal + offset;
    out.position = vec4f(pixel * vec2f(2.0, -2.0) / view.viewport, 0.0, 1.0);
    out.color = vec4f(splat.color, splat.opacity);
    return out;
}

@fragment
fn fragment(in: Fragment) -> @location(0) vec4f {
    let alpha = in.color.a * exp(-0.5 * dot(in.sigmas, in.sigmas));
    if alpha < MIN_ALPHA {
        discard;
    }
    return vec4f(in.color.rgb * alpha, alpha);
}
