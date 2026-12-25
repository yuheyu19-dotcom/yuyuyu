#version 440
// One grain of light: where it is on its bundle right now, and how bright.
layout(location = 0) in vec2 corner;
layout(location = 1) in vec4 grain;  // place along the meeting, strand (-1..1), scatter, strength
layout(location = 2) in vec4 habit;  // voice, twinkle phase, twinkle rate, 1 for a loose spark
layout(location = 0) out vec2 v_at;
layout(location = 1) out vec3 v_light;
layout(std140, binding = 0) uniform Scene {
    mat4 clip;
    vec4 view;      // width, height, seconds, strength
    vec4 sprite;    // half size, then (sigma, weight) of the inner gaussian
    vec4 halo;      // (sigma, weight) of the outer gaussian, where the replay light is, how strong
    vec4 wave[16];  // lane, and three frequencies, per voice
    vec4 phase[16];
    vec4 tint[16];
};
layout(binding = 1) uniform sampler2D presence;
const float TAU = 6.2831853;

void main() {
    int who = int(habit.x + .5);
    vec4 w = wave[who], ph = phase[who];
    float now = view.z, h = view.y, loose = habit.w;
    // grains travel with the meeting's time; every wave has its own slow pace
    float t = fract(grain.x + now * mix(.0052, .0030, loose) * (.75 + .5 * fract(habit.z * 7.3)));
    float e = textureLod(presence, vec2(t, (habit.x + .5) / 16.), 0.).r;
    float k = grain.y;
    float drift = w.x * h - .16 * h * (t - .5) + h * .10 * sin(TAU * w.y * t + ph.x + now * .11);
    float y, power;
    if (loose > .5) {
        y = drift + grain.z * h * (.05 + .12 * e) + h * .008 * sin(now * .35 * habit.z + habit.y);
        power = (.1 + e) * grain.w * .8;
    } else {
        y = drift + h * .035 * sin(TAU * w.z * t + ph.y - now * .17)
            + h * .155 * (.16 + e) * k * sin(TAU * w.z * .5 * t + ph.z + k * .9 + now * .13)
            + h * .045 * e * sin(TAU * w.w * t + ph.w + k * 2.4 - now * .55) * (1. - .5 * abs(k))
            + grain.z * h * (.0016 + .004 * e);
        power = (.16 + .95 * e) * grain.w * (.45 + .55 * (1. - abs(k)));
    }
    power *= 1. + .38 * sin(now * habit.z + habit.y);
    if (sprite.x > 12.) power *= 1. - loose;              // a lone spark casts no haze
    power *= smoothstep(0., .03, t) * smoothstep(1., .97, t);  // grains come and go outside the window
    float near = (t - halo.z) / .05;
    power *= 1. + halo.w * e * exp(-near * near);
    vec2 px = vec2((t * 1.16 - .08) * view.x, y) + corner * sprite.x;
    v_at = corner * sprite.x;
    v_light = tint[who].rgb * power * view.w;
    gl_Position = clip * vec4(px.x / view.x * 2. - 1., 1. - px.y / h * 2., 0., 1.);
}
