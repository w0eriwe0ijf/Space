SKYBOX_VERTEX_SHADER = """
#version 330
in vec3 in_pos;
uniform mat4 u_vp_rot_only;
out vec3 v_dir;

void main() {
    v_dir = in_pos;
    vec4 pos = u_vp_rot_only * vec4(in_pos, 1.0);
    gl_Position = pos.xyww;
}
"""

SKYBOX_FRAGMENT_SHADER = """
#version 330
in vec3 v_dir;
out vec4 frag_color;

float hash31(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yxz + 19.19);
    return fract((p.x + p.y) * p.z);
}

float valueNoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(mix(hash31(i), hash31(i + vec3(1,0,0)), f.x),
            mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), f.x), f.y),
        mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), f.x),
            mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), f.x), f.y),
        f.z
    );
}

void main() {
    vec3 dir = normalize(v_dir);

    float n1 = valueNoise(dir * 3.5);
    float n2 = valueNoise(dir * 9.0);
    float band = exp(-abs(dot(dir, normalize(vec3(0.35, 0.85, 0.25)))) * 5.5);
    float dust_lane = smoothstep(0.35, 0.78, n1 * 0.65 + n2 * 0.35) * band;

    vec3 deep_space = vec3(0.004, 0.006, 0.012);
    vec3 nebula_warm = vec3(0.045, 0.026, 0.055);
    vec3 nebula_cool = vec3(0.016, 0.036, 0.068);
    vec3 bg = mix(deep_space, mix(nebula_cool, nebula_warm, n2), dust_lane);

    vec3 cell1 = floor(dir * 240.0);
    float h1 = hash31(cell1);
    if (h1 > 0.9962) {
        vec3 center = (cell1 + 0.5) / 240.0;
        float d = length(dir - normalize(center)) * 240.0;
        float spark = smoothstep(0.42, 0.0, d) * ((h1 - 0.9962) / 0.0038);
        vec3 star_tint = mix(vec3(0.72, 0.84, 1.0), vec3(1.0, 0.88, 0.68), fract(h1 * 97.0));
        bg += star_tint * spark * 2.2;
    }

    vec3 cell2 = floor(dir * 540.0);
    float h2 = hash31(cell2);
    if (h2 > 0.9978) {
        vec3 center2 = (cell2 + 0.5) / 540.0;
        float d2 = length(dir - normalize(center2)) * 540.0;
        float spark2 = smoothstep(0.4, 0.0, d2) * 0.65;
        bg += vec3(0.82, 0.88, 1.0) * spark2;
    }

    frag_color = vec4(bg, 1.0);
}
"""

VERTEX_SHADER = """
#version 330
in vec3 in_pos;
in vec3 in_color;
in vec3 in_normal;
in float in_shininess;

in vec4 in_model_0;
in vec4 in_model_1;
in vec4 in_model_2;
in vec4 in_model_3;

uniform mat4 u_vp;

out vec3 v_color;
out vec3 v_normal;
out vec3 v_world_pos;
out vec3 v_local_pos;
out float v_shininess;

void main() {
    mat4 model = mat4(in_model_0, in_model_1, in_model_2, in_model_3);
    vec4 world_pos = model * vec4(in_pos, 1.0);
    gl_Position = u_vp * world_pos;

    mat3 normal_mat = transpose(inverse(mat3(model)));
    v_normal = normal_mat * in_normal;
    v_color = in_color;
    v_world_pos = world_pos.xyz;
    v_local_pos = in_pos;
    v_shininess = in_shininess;
}
"""

FRAGMENT_SHADER = """
#version 330
#define MAX_STARS 8

in vec3 v_color;
in vec3 v_normal;
in vec3 v_world_pos;
in vec3 v_local_pos;
in float v_shininess;

uniform vec3 u_camera_pos;
uniform int u_num_stars;
uniform vec3 u_star_positions[MAX_STARS];
uniform vec3 u_star_colors[MAX_STARS];
uniform float u_ambient;

out vec4 frag_color;

float hash31(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yxz + 19.19);
    return fract((p.x + p.y) * p.z);
}

void main() {
    if (u_ambient >= 0.99) {
        vec3 n = normalize(v_normal);
        vec3 view_dir = normalize(u_camera_pos - v_world_pos);
        float center_hot = pow(max(abs(dot(n, view_dir)), 1e-4), 0.65);
        vec3 hdr_emissive = v_color * mix(1.4, 2.8, center_hot);
        frag_color = vec4(hdr_emissive, 1.0);
        return;
    }

    vec3 n = normalize(v_normal);
    vec3 view_dir = normalize(u_camera_pos - v_world_pos);
    float ndotv = max(dot(n, view_dir), 0.0);

    float micro = (hash31(floor(v_local_pos * 48.0)) - 0.5) * 0.055;
    vec3 base_col = clamp(v_color + micro * (1.0 - v_shininess), 0.0, 1.0);

    vec3 total_diffuse = vec3(u_ambient);
    vec3 total_spec = vec3(0.0);
    vec3 rim_glow = vec3(0.0);

    for (int i = 0; i < u_num_stars; ++i) {
        vec3 light_dir = normalize(u_star_positions[i] - v_world_pos);
        float raw_dot = dot(n, light_dir);

        float diff = smoothstep(-0.08, 1.0, raw_dot);
        total_diffuse += u_star_colors[i] * diff * 1.15;

        if (raw_dot > 0.0 && v_shininess > 0.01) {
            vec3 half_vec = normalize(light_dir + view_dir);
            float spec = pow(max(dot(n, half_vec), 1e-4), 72.0) * v_shininess * 1.6;
            total_spec += u_star_colors[i] * spec;
        }

        float limb = pow(max(1.0 - ndotv, 1e-4), 3.5) * smoothstep(-0.2, 0.5, raw_dot);
        rim_glow += u_star_colors[i] * limb * 0.22;
    }

    vec3 lit = base_col * total_diffuse + total_spec + rim_glow;
    frag_color = vec4(lit, 1.0);
}
"""

RING_VERTEX_SHADER = """
#version 330
in vec3 in_pos;
in vec3 in_color;
in vec3 in_normal;
in float in_shininess;

in vec4 in_model_0;
in vec4 in_model_1;
in vec4 in_model_2;
in vec4 in_model_3;

uniform mat4 u_vp;

out vec3 v_world_pos;
out vec3 v_local_pos;
out vec3 v_color;
out vec3 v_planet_center;
out float v_planet_radius;

void main() {
    mat4 model = mat4(in_model_0, in_model_1, in_model_2, in_model_3);
    vec4 world_pos = model * vec4(in_pos, 1.0);
    gl_Position = u_vp * world_pos;

    v_world_pos = world_pos.xyz;
    v_local_pos = in_pos;
    v_color = in_color;
    v_planet_center = in_model_3.xyz;
    v_planet_radius = length(in_model_0.xyz) / 1.35;
}
"""

RING_FRAGMENT_SHADER = """
#version 330
#define MAX_STARS 8

in vec3 v_world_pos;
in vec3 v_local_pos;
in vec3 v_color;
in vec3 v_planet_center;
in float v_planet_radius;

uniform vec3 u_camera_pos;
uniform int u_num_stars;
uniform vec3 u_star_positions[MAX_STARS];
uniform vec3 u_star_colors[MAX_STARS];

out vec4 frag_color;

void main() {
    float r = length(v_local_pos.xz);
    float t = clamp((r - 1.35) / 1.30, 0.0, 1.0);

    float fine_bands = 0.72 + 0.28 * sin(r * 68.0) * cos(r * 23.0);
    float cassini_gap = 1.0 - 0.85 * exp(-pow((t - 0.62) * 26.0, 2.0));
    float encke_gap = 1.0 - 0.65 * exp(-pow((t - 0.84) * 42.0, 2.0));
    float edge_fade = smoothstep(0.0, 0.08, t) * smoothstep(1.0, 0.88, t);

    float density = fine_bands * cassini_gap * encke_gap * edge_fade;
    if (density < 0.02) discard;

    vec3 view_dir = normalize(u_camera_pos - v_world_pos);
    vec3 lit = vec3(0.03);

    for (int i = 0; i < u_num_stars; ++i) {
        vec3 to_star = u_star_positions[i] - v_world_pos;
        float dist_star = length(to_star);
        vec3 light_dir = to_star / max(dist_star, 1e-5);

        vec3 oc = v_world_pos - v_planet_center;
        float b = dot(oc, light_dir);
        float shadow = 1.0;
        if (b < 0.0) {
            vec3 closest = oc - light_dir * b;
            float perp_dist = length(closest);
            shadow = smoothstep(v_planet_radius * 0.94, v_planet_radius * 1.04, perp_dist);
        }

        float forward_scatter = pow(max(dot(-view_dir, light_dir), 1e-4), 4.0) * 0.45;
        lit += u_star_colors[i] * shadow * (0.85 + forward_scatter);
    }

    vec3 ring_col = v_color * (0.8 + 0.2 * sin(r * 35.0)) * lit;
    frag_color = vec4(ring_col, clamp(density * 0.86, 0.0, 0.92));
}
"""

CLOUD_VERTEX_SHADER = """
#version 330
in vec3 in_pos;
in vec3 in_color;
in vec3 in_normal;
in float in_shininess;

in vec4 in_model_0;
in vec4 in_model_1;
in vec4 in_model_2;
in vec4 in_model_3;

uniform mat4 u_vp;

out vec3 v_world_pos;
out vec3 v_normal;
out vec3 v_local_dir;
out vec3 v_color;
out float v_density;

void main() {
    mat4 model = mat4(in_model_0, in_model_1, in_model_2, in_model_3);
    vec4 world_pos = model * vec4(in_pos, 1.0);
    gl_Position = u_vp * world_pos;

    v_world_pos = world_pos.xyz;
    v_normal = normalize(mat3(model) * in_normal);
    v_local_dir = normalize(in_pos);
    v_color = in_color;
    v_density = in_shininess;
}
"""

CLOUD_FRAGMENT_SHADER = """
#version 330
#define MAX_STARS 8

in vec3 v_world_pos;
in vec3 v_normal;
in vec3 v_local_dir;
in vec3 v_color;
in float v_density;

uniform vec3 u_camera_pos;
uniform int u_num_stars;
uniform vec3 u_star_positions[MAX_STARS];
uniform vec3 u_star_colors[MAX_STARS];
uniform float u_time;

out vec4 frag_color;

float hash31(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yxz + 19.19);
    return fract((p.x + p.y) * p.z);
}

float valueNoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(mix(hash31(i), hash31(i + vec3(1,0,0)), f.x),
            mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), f.x), f.y),
        mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), f.x),
            mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), f.x), f.y),
        f.z
    );
}

float fbm(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; ++i) {
        v += a * valueNoise(p);
        p = p * 2.07 + vec3(13.1, 7.7, 5.3);
        a *= 0.5;
    }
    return v;
}

void main() {
    float lat = v_local_dir.y;
    float drift = u_time * (0.015 + 0.012 * cos(lat * 6.2831));
    float ca = cos(drift), sa = sin(drift);
    vec3 p = vec3(
        v_local_dir.x * ca - v_local_dir.z * sa,
        v_local_dir.y * 1.35,
        v_local_dir.x * sa + v_local_dir.z * ca
    );

    float wisp = fbm(p * 3.8 + vec3(0.0, u_time * 0.004, 0.0));
    float coverage = smoothstep(0.46, 0.78, wisp * 0.7 + v_density * 0.45);
    if (coverage < 0.02) discard;

    vec3 n = normalize(v_normal);
    vec3 view_dir = normalize(u_camera_pos - v_world_pos);
    float ndotv = max(dot(n, view_dir), 0.0);
    float limb_fade = smoothstep(0.04, 0.35, ndotv);

    vec3 total_light = vec3(0.02);
    for (int i = 0; i < u_num_stars; ++i) {
        vec3 light_dir = normalize(u_star_positions[i] - v_world_pos);
        float facing = dot(n, light_dir);
        float diff = smoothstep(-0.15, 0.85, facing);
        float sunset = exp(-pow((facing - 0.02) * 6.0, 2.0));
        vec3 tint = mix(vec3(1.0), vec3(1.0, 0.48, 0.22), sunset * 0.65);
        total_light += u_star_colors[i] * tint * diff * 1.15;
    }

    vec3 cloud_col = v_color * total_light;
    frag_color = vec4(cloud_col, coverage * limb_fade * 0.82);
}
"""

REENTRY_VERTEX_SHADER = """
#version 330
in vec3 in_pos;
in vec3 in_color;
in vec3 in_normal;
in float in_shininess;

in vec4 in_model_0;
in vec4 in_model_1;
in vec4 in_model_2;
in vec4 in_model_3;

uniform mat4 u_vp;

out vec3 v_world_pos;
out vec3 v_normal;
out vec3 v_local_pos;
out vec3 v_color;
out float v_heat;

void main() {
    mat4 model = mat4(in_model_0, in_model_1, in_model_2, in_model_3);
    vec4 world_pos = model * vec4(in_pos, 1.0);
    gl_Position = u_vp * world_pos;

    v_world_pos = world_pos.xyz;
    v_normal = normalize(mat3(model) * in_normal);
    v_local_pos = in_pos;
    v_color = in_color;
    v_heat = clamp((length(in_model_2.xyz) - 1.0) * 0.5, 0.2, 2.5);
}
"""

REENTRY_FRAGMENT_SHADER = """
#version 330
in vec3 v_world_pos;
in vec3 v_normal;
in vec3 v_local_pos;
in vec3 v_color;
in float v_heat;

uniform vec3 u_camera_pos;
uniform float u_time;

out vec4 frag_color;

float hash31(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yxz + 19.19);
    return fract((p.x + p.y) * p.z);
}

void main() {
    vec3 n = normalize(v_normal);
    vec3 view_dir = normalize(u_camera_pos - v_world_pos);
    float rim = pow(max(1.0 - abs(dot(n, view_dir)), 1e-4), 1.5);

    float nose_factor = smoothstep(-1.2, 0.85, v_local_pos.z);
    float streak = 0.72 + 0.28 * sin(v_local_pos.z * 18.0 - u_time * 38.0 + atan(v_local_pos.y, v_local_pos.x) * 6.0);
    float flicker = 0.88 + 0.12 * hash31(vec3(floor(u_time * 30.0), v_local_pos.xy * 10.0));

    vec3 outer_plasma = vec3(1.0, 0.26, 0.05);
    vec3 core_plasma = vec3(1.0, 0.86, 0.62);
    vec3 hot_blue = vec3(0.68, 0.88, 1.0);

    vec3 plasma = mix(outer_plasma, core_plasma, nose_factor * streak);
    plasma = mix(plasma, hot_blue, clamp((v_heat - 1.1) * 0.65 * nose_factor, 0.0, 0.8));

    float intensity = (0.45 + rim * 1.15) * nose_factor * streak * flicker * (1.1 + v_heat * 1.3);
    frag_color = vec4(plasma * v_color * intensity, 1.0);
}
"""

PLUME_VERTEX_SHADER = """
#version 330
in vec3 in_pos;
in vec3 in_color;
in vec3 in_normal;
in float in_shininess;

in vec4 in_model_0;
in vec4 in_model_1;
in vec4 in_model_2;
in vec4 in_model_3;

uniform mat4 u_vp;

out vec3 v_world_pos;
out vec3 v_normal;
out vec3 v_local_pos;
out vec3 v_color;
out float v_throttle;

void main() {
    mat4 model = mat4(in_model_0, in_model_1, in_model_2, in_model_3);
    vec4 world_pos = model * vec4(in_pos, 1.0);
    gl_Position = u_vp * world_pos;

    v_world_pos = world_pos.xyz;
    v_normal = normalize(mat3(model) * in_normal);
    v_local_pos = in_pos;
    v_color = in_color;
    v_throttle = clamp(length(in_model_2.xyz) * 0.5, 0.2, 3.0);
}
"""

PLUME_FRAGMENT_SHADER = """
#version 330
in vec3 v_world_pos;
in vec3 v_normal;
in vec3 v_local_pos;
in vec3 v_color;
in float v_throttle;

uniform vec3 u_camera_pos;
uniform float u_time;

out vec4 frag_color;

void main() {
    vec3 n = normalize(v_normal);
    vec3 view_dir = normalize(u_camera_pos - v_world_pos);
    float center_core = pow(max(abs(dot(n, view_dir)), 1e-4), 1.4);

    float t = clamp(v_local_pos.z, 0.0, 1.0);
    float nozzle_hot = pow(max(1.0 - t, 1e-4), 1.35);

    float mach_wave = 0.78 + 0.22 * cos(t * 24.0 - u_time * 48.0);
    float flicker = 0.90 + 0.10 * sin(u_time * 65.0 + t * 12.0);

    vec3 white_core = vec3(1.4, 1.45, 1.6);
    vec3 jet_col = mix(v_color * 1.6, white_core, nozzle_hot * center_core * 0.85);

    float alpha = nozzle_hot * (0.45 + 0.85 * center_core) * mach_wave * flicker * (0.85 + v_throttle * 0.65);
    frag_color = vec4(jet_col * alpha, 1.0);
}
"""

ATMOSPHERE_VERTEX_SHADER = """
#version 330
in vec3 in_pos;
in vec3 in_color;
in vec3 in_normal;
in float in_shininess;

in vec4 in_model_0;
in vec4 in_model_1;
in vec4 in_model_2;
in vec4 in_model_3;

uniform mat4 u_vp;

out vec3 v_world_pos;
out vec3 v_normal;
out vec3 v_color;

void main() {
    mat4 model = mat4(in_model_0, in_model_1, in_model_2, in_model_3);
    vec4 world_pos = model * vec4(in_pos, 1.0);
    gl_Position = u_vp * world_pos;

    v_world_pos = world_pos.xyz;
    v_normal = normalize(mat3(model) * in_normal);
    v_color = in_color;
}
"""

ATMOSPHERE_FRAGMENT_SHADER = """
#version 330
#define MAX_STARS 8

in vec3 v_world_pos;
in vec3 v_normal;
in vec3 v_color;

uniform vec3 u_camera_pos;
uniform int u_num_stars;
uniform vec3 u_star_positions[MAX_STARS];
uniform vec3 u_star_colors[MAX_STARS];
uniform int u_is_corona;

out vec4 frag_color;

void main() {
    vec3 n = normalize(v_normal);
    vec3 view_dir = normalize(u_camera_pos - v_world_pos);
    float ndotv = abs(dot(n, view_dir));

    if (u_is_corona == 1) {
        float halo = pow(max(ndotv, 1e-4), 3.2) * 1.85;
        frag_color = vec4(v_color * halo, 1.0);
        return;
    }

    float fresnel = pow(max(1.0 - ndotv, 1e-4), 2.8);
    vec3 scatter = vec3(0.0);

    for (int i = 0; i < u_num_stars; ++i) {
        vec3 light_dir = normalize(u_star_positions[i] - v_world_pos);
        float facing = dot(-n, light_dir);
        float sun_facing = smoothstep(-0.32, 0.45, facing);

        float sunset_band = exp(-pow((facing - 0.03) * 5.0, 2.0));
        vec3 atmo_tint = mix(v_color, vec3(1.0, 0.38, 0.14), sunset_band * 0.65);

        scatter += atmo_tint * u_star_colors[i] * sun_facing;
    }

    frag_color = vec4(scatter * fresnel * 1.75, 1.0);
}
"""

LINE_VERTEX_SHADER = """
#version 330
in vec3 in_pos;
in vec4 in_color;
uniform mat4 u_vp;
out vec4 v_color;
void main() {
    gl_Position = u_vp * vec4(in_pos, 1.0);
    v_color = in_color;
}
"""

LINE_FRAGMENT_SHADER = """
#version 330
in vec4 v_color;
out vec4 frag_color;
void main() {
    frag_color = v_color;
}
"""

QUAD_VERTEX_SHADER = """
#version 330
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BRIGHT_EXTRACT_FRAGMENT_SHADER = """
#version 330
in vec2 v_uv;
uniform sampler2D u_scene;
uniform float u_threshold;
out vec4 frag_color;
void main() {
    vec3 col = texture(u_scene, v_uv).rgb;
    if (any(isnan(col)) || any(isinf(col))) col = vec3(0.0);
    float brightness = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float knee = smoothstep(u_threshold - 0.25, u_threshold + 0.35, brightness);
    frag_color = vec4(col * knee, 1.0);
}
"""

BLUR_FRAGMENT_SHADER = """
#version 330
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_direction;
out vec4 frag_color;

void main() {
    vec2 texel = 1.0 / vec2(textureSize(u_tex, 0));
    float weights[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 result = texture(u_tex, v_uv).rgb * weights[0];
    for (int i = 1; i < 5; ++i) {
        vec2 offset = u_direction * texel * float(i) * 1.75;
        result += texture(u_tex, v_uv + offset).rgb * weights[i];
        result += texture(u_tex, v_uv - offset).rgb * weights[i];
    }
    frag_color = vec4(result, 1.0);
}
"""

COMPOSITE_FRAGMENT_SHADER = """
#version 330
in vec2 v_uv;
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform float u_bloom_strength;
uniform float u_exposure;
out vec4 frag_color;

vec3 aces_tonemap(vec3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec3 scene_col = texture(u_scene, v_uv).rgb;
    vec3 bloom_col = texture(u_bloom, v_uv).rgb;
    if (any(isnan(scene_col)) || any(isinf(scene_col))) scene_col = vec3(0.0);
    if (any(isnan(bloom_col)) || any(isinf(bloom_col))) bloom_col = vec3(0.0);

    vec3 hdr = (scene_col + bloom_col * u_bloom_strength) * u_exposure;
    vec2 centered = v_uv * 2.0 - 1.0;
    float vignette = 1.0 - dot(centered, centered) * 0.12;
    hdr *= max(vignette, 0.65);

    vec3 mapped = aces_tonemap(max(hdr, vec3(0.0)));
    mapped = pow(mapped, vec3(1.0 / 2.2));
    frag_color = vec4(mapped, 1.0);
}
"""
