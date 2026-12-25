#version 440
layout(location = 0) out vec2 v_at;  // 0..1 from the top left
layout(std140, binding = 0) uniform Frame {
    mat4 clip;
    vec4 view;   // width, height, 1 if textures start at the bottom, device pixels per unit
    vec4 paper;  // page color, 1 in the dark theme
    vec4 veil;   // three heights where the picture thins out for the words, overall opacity
    vec4 card;   // the glass card lying on the picture: left, top, right, bottom
    vec4 glass;  // its corner radius, strength of the light behind it
};

void main() {
    vec2 c = vec2(gl_VertexIndex == 1 ? 3. : -1., gl_VertexIndex == 2 ? 3. : -1.);
    v_at = vec2(c.x * .5 + .5, .5 - c.y * .5);
    gl_Position = clip * vec4(c, 0., 1.);
}
