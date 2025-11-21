struct Uniforms {
    camera_pos: vec3f,
    zoom: f32,
    screen_size: vec2f,
    time: f32,
    frame_count: u32,
}

struct Sphere {
    position: vec3f,
    radius: f32,
    material: RayTraceMaterial,
}

struct RayTraceMaterial {
    colour: vec4f,
    emission_colour: vec3f,
    emission_strength: f32,
}

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

@group(0) @binding(1)
var<storage, read> spheres: array<Sphere>;

const VERTEX_POSITIONS = array<vec2f, 6>(
    vec2f(-1.0, -1.0), // bottom-left
    vec2f( 1.0, -1.0), // bottom-right
    vec2f(-1.0,  1.0), // top-left
    vec2f(-1.0,  1.0), // top-left
    vec2f( 1.0, -1.0), // bottom-right
    vec2f( 1.0,  1.0), // top-right
);

// Ray tracing
const RAY_BOUNCE_LIMIT: u32 = 3;
const RAYS_PER_PIXEL: u32 = 300;

// Skybox
const SKY_COLOUR_HORIZON: vec3f = vec3f(0.6, 0.75, 0.9);
const SKY_COLOUR_ZENITH: vec3f = vec3f(0.25, 0.5, 0.9);
const GROUND_COLOUR: vec3f = vec3f(0.35, 0.3, 0.25);
// Sun
const SUN_LIGHT_DIR: vec3f = vec3f(0.4, 0.7, 0.5);
const SUN_FOCUS: f32 = 500.0;
const SUN_INTENSITY: f32 = 100.0;

// ----- Pseudo-random number generator -----

var<private> rng_state: u32;

fn pcg_hash(input: u32) -> u32 {
    var state = input * 747796405u + 2891336453u;
    var word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Produces a pseudo-random number and updates the state so each sequential call is different.
fn rand_pcg() -> f32 {
    rng_state = pcg_hash(rng_state);
    return f32(rng_state) / f32(0xffffffffu);
}

// Initialises the RNG state for the given fragment based on the pixel coordinates and the current
// frame.
fn init_rng(pixel: vec2<u32>, frame: u32) {
    rng_state = pcg_hash(pixel.x + pcg_hash(pixel.y + pcg_hash(frame)));
}

fn rand_normal_distribution() -> f32 {
    let theta = 2 * 3.1415926 * rand_pcg();
    let rho = sqrt(-2 * log(max(rand_pcg(), 1e-10)));
    return rho * cos(theta);
}

fn random_direction() -> vec3f {
    let x = rand_normal_distribution();
    let y = rand_normal_distribution();
    let z = rand_normal_distribution();
    return normalize(vec3f(x, y, z));
}

// ----- Shader functions -----

struct VertexOutput {
    @builtin(position) clip_position: vec4f,
    @location(0) vert_position: vec3f,
};

@vertex
fn vs_main(
    @builtin(vertex_index) in_vertex_index: u32,
) -> VertexOutput {
    var out: VertexOutput;

    let pos = VERTEX_POSITIONS[in_vertex_index];

    out.clip_position = vec4f(pos, 0.0, 1.0);
    out.vert_position = out.clip_position.xyz;

    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    init_rng(vec2<u32>(in.clip_position.xy), uniforms.frame_count);

    let ndc = (in.clip_position.xy / uniforms.screen_size * 2.0 - 1.0)
        * vec2f(uniforms.screen_size.x / uniforms.screen_size.y, -1.0);

    var ray = Ray();
    ray.origin = vec3f(0, 0, -3);
    ray.dir = normalize(vec3f(ndc, 1));

    var total_incoming_light = vec3f(0);
    for (var i = 0u; i < RAYS_PER_PIXEL; i++) {
        total_incoming_light += ray_trace(ray);
    }

    let pixel_colour = total_incoming_light / f32(RAYS_PER_PIXEL);
    return vec4f(pixel_colour, 1);
}

// ----- Ray tracing -----

struct Ray {
    origin: vec3f,
    dir: vec3f,
}

struct HitInfo {
    did_hit: bool,
    dist: f32,
    hit_point: vec3f,
    normal: vec3f,
    material: RayTraceMaterial,
}

fn ray_trace(in_ray: Ray) -> vec3f {
    var ray = in_ray;
    var incoming_light = vec3f(0);
    var ray_colour = vec3f(1);

    for (var i = 0u; i < RAY_BOUNCE_LIMIT; i++) {
        let hit_info = ray_collision(ray);
        if !hit_info.did_hit {
            incoming_light += calculate_skybox_colour(ray) * ray_colour;
            break;
        }

        ray.origin = hit_info.hit_point + hit_info.normal * 0.0001;
        ray.dir = normalize(hit_info.normal + random_direction());

        var material = hit_info.material;
        let emitted_light = material.emission_colour * material.emission_strength;
        incoming_light += emitted_light * ray_colour;
        ray_colour *= material.colour.rgb;
    }

    return incoming_light;
}

fn ray_trace_sphere(ray: Ray, sphere_center: vec3f, sphere_radius: f32) -> HitInfo {
    var hit_info = HitInfo();

    let offset_ray_origin = ray.origin - sphere_center;

    let b = 2. * dot(offset_ray_origin, ray.dir);
    let c = dot(offset_ray_origin, offset_ray_origin) - sphere_radius * sphere_radius;

    let discriminant = b * b - 4 * c;

    if discriminant >= 0 {
        let dist = (-b - sqrt(discriminant)) / 2;

        if (dist >= 0) {
            hit_info.did_hit = true;
            hit_info.dist = dist;
            hit_info.hit_point = ray.origin + ray.dir * dist;
            hit_info.normal = normalize(hit_info.hit_point - sphere_center);
        }
    }

    return hit_info;
}

fn ray_collision(ray: Ray) -> HitInfo {
    var closest_hit = HitInfo();
    closest_hit.dist = 100000;

    for (var i = 0u; i < arrayLength(&spheres); i++) {
        let sphere = spheres[i];
        let hit_info = ray_trace_sphere(ray, sphere.position, sphere.radius);

        if hit_info.did_hit && hit_info.dist < closest_hit.dist {
            closest_hit = hit_info;
            closest_hit.material = sphere.material;
        }
    }

    return closest_hit;
}

fn calculate_skybox_colour(ray: Ray) -> vec3f {
    let sun_light_dir = normalize(vec3f(cos(uniforms.time), .5, sin(uniforms.time)));
    let sky_gradient_t = pow(smoothstep(0, .4, ray.dir.y), .35);
    let sky_gradient = mix(SKY_COLOUR_HORIZON, SKY_COLOUR_ZENITH, sky_gradient_t);
    let sun = pow(max(0, dot(ray.dir, sun_light_dir)), SUN_FOCUS) * SUN_INTENSITY;

    let ground_to_sky_t = smoothstep(-0.01, 0, ray.dir.y);
    let sun_mask = ground_to_sky_t >= 1;
    return mix(GROUND_COLOUR, sky_gradient, ground_to_sky_t) + sun * f32(sun_mask);
}
