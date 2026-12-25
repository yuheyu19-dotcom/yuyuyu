#version 440
layout(location = 0) in vec2 v_at;
layout(location = 1) in vec3 v_light;
layout(location = 0) out vec4 color;
layout(std140, binding = 0) uniform Scene {
    mat4 clip;
    vec4 view;
    vec4 sprite;
    vec4 halo;
    vec4 wave[16];
    vec4 phase[16];
    vec4 tint[16];
};

float bell(float d2, float sigma, float weight) {
    return weight > 0. ? weight * exp(-d2 / (2. * sigma * sigma)) / (6.2831853 * sigma * sigma) : 0.;
}

void main() {
    float d2 = dot(v_at, v_at);
    color = vec4(v_light * (bell(d2, sprite.y, sprite.z) + bell(d2, halo.x, halo.y)), 1.);
}
