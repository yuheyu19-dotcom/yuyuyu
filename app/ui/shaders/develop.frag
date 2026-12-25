#version 440
// Turn piled-up light into a picture: bright cores go white on black, ink pools on white.
layout(location = 0) in vec2 v_at;
layout(location = 0) out vec4 color;
layout(std140, binding = 0) uniform Frame {
    mat4 clip;
    vec4 view;
    vec4 paper;
    vec4 veil;
    vec4 card;
    vec4 glass;
};
layout(binding = 1) uniform sampler2D fine;
layout(binding = 2) uniform sampler2D soft;

void main() {
    vec2 at = v_at * view.xy;
    vec2 uv = vec2(v_at.x, view.z > .5 ? 1. - v_at.y : v_at.y);
    vec3 light = texture(fine, uv).rgb + texture(soft, uv).rgb;
    // behind the card the same light, out of focus
    vec2 half_ = (card.zw - card.xy) * .5;
    vec2 q = abs(at - (card.xy + card.zw) * .5) - half_ + glass.x;
    float edge = length(max(q, 0.)) + min(max(q.x, q.y), 0.) - glass.x;
    float inside = card.z > card.x ? clamp(.5 - edge, 0., 1.) : 0.;
    if (inside > 0.) {
        vec3 sum = vec3(0.);
        float all = 0.;
        vec2 one = view.w * 13. / view.xy;
        for (int i = -3; i <= 3; i++) for (int j = -3; j <= 3; j++) {
            float g = exp(-float(i * i + j * j) / 5.);
            sum += texture(soft, uv + vec2(i, j) * one).rgb * g;
            all += g;
        }
        light = mix(light, sum / all * glass.y, inside);
    }
    vec3 base = paper.rgb;
    vec3 seen = paper.a > .5 ? base + (1. - base) * (1. - exp(-light)) : base * exp(-light);
    float y = at.y, thin = y < veil.x ? 0.
        : y < veil.y ? mix(0., .6, (y - veil.x) / (veil.y - veil.x))
        : y < veil.z ? mix(.6, .88, (y - veil.y) / (veil.z - veil.y))
        : mix(.88, 1., clamp((y - veil.z) / max(1., view.y - veil.z), 0., 1.));
    seen = mix(base, seen, (1. - thin) * veil.w);
    float grit = fract(sin(dot(floor(at), vec2(12.9898, 78.233))) * 43758.5453) - .5;  // hides banding
    color = vec4(seen + grit / 255., 1.);
}
