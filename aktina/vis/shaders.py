VERT = """
#version 330
in vec3 in_position;
in vec4 in_color;
out vec4 v_color;
uniform mat4 m_proj;
uniform mat4 m_view;
void main() {
    gl_Position = m_proj * m_view * vec4(in_position, 1.0);
    v_color = in_color;
}
"""

FRAG = """
#version 330
in vec4 v_color;
out vec4 f_color;
void main() {
    f_color = v_color;
}
"""
