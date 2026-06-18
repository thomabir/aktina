from __future__ import annotations
import numpy as np
import moderngl
import moderngl_window as mglw
import pyglm.glm as glm
from moderngl_window.scene.camera import KeyboardCamera
from aktina.vis.scene_builder import RenderScene
from aktina.vis.shaders import VERT, FRAG


def _mat4_bytes(m) -> bytes:
    # pyglm stores matrices row-major; GLSL mat4 uniforms need column-major bytes.
    return bytes(glm.transpose(m))


# Rotate scene so world z-up maps to OpenGL y-up (rotate −90° around X).
_WORLD = glm.rotate(glm.mat4(1.0), glm.radians(-90.0), glm.vec3(1, 0, 0))


def make_renderer(render_scene: RenderScene) -> type[mglw.WindowConfig]:
    """Return a WindowConfig subclass that renders the given RenderScene.

    Using a factory lets us pass data to the class without global state,
    since run_window_config takes a class, not an instance.
    """

    class AktinaRenderer(mglw.WindowConfig):
        gl_version = (3, 3)
        window_size = (1280, 720)
        title = "Aktina Raytracer — WASD+mouse to fly, RMB to grab mouse, Esc to quit"
        resizable = True
        samples = 4

        def __init__(self, **kwargs):
            super().__init__(**kwargs)

            self.camera = KeyboardCamera(
                self.wnd.keys,
                fov=60.0,
                aspect_ratio=self.wnd.aspect_ratio,
                near=0.01,
                far=200.0,
            )
            self.camera.velocity = 3.0
            self.camera.set_position(5.0, 5.0, 4.0)
            self.camera.set_rotation(-128.7, -32.0)  # aimed at scene center (1,1,1) in z-up world

            self._prog = self.ctx.program(vertex_shader=VERT, fragment_shader=FRAG)

            self._line_vao = None
            self._tri_vao = None

            if len(render_scene.line_data) > 0:
                vbo = self.ctx.buffer(render_scene.line_data.tobytes())
                self._line_vao = self.ctx.vertex_array(
                    self._prog,
                    [(vbo, "3f 4f", "in_position", "in_color")],
                )

            if len(render_scene.triangle_data) > 0:
                vbo = self.ctx.buffer(render_scene.triangle_data.tobytes())
                self._tri_vao = self.ctx.vertex_array(
                    self._prog,
                    [(vbo, "3f 4f", "in_position", "in_color")],
                )

            self._crosshair_vao = self._build_crosshair()
            self._held = set()   # currently pressed keys for custom movement

        def _build_crosshair(self):
            a = self.wnd.aspect_ratio   # width/height
            # arm half-length and half-thickness in equal pixel units
            L = 0.022          # arm half-length in NDC x units
            T = 0.0025         # arm half-thickness in NDC x units
            Ly = L * a         # same pixel length in NDC y
            Ty = T * a         # same pixel thickness in NDC y
            c = (1.0, 1.0, 1.0, 0.9)

            def quad(x0, y0, x1, y1):
                return [
                    [x0, y1, 0, *c], [x0, y0, 0, *c], [x1, y1, 0, *c],
                    [x1, y1, 0, *c], [x0, y0, 0, *c], [x1, y0, 0, *c],
                ]

            verts = np.array(
                quad(-L, -Ty, L, Ty) +    # horizontal bar
                quad(-T, -Ly, T, Ly),     # vertical bar
                dtype=np.float32,
            )
            vbo = self.ctx.buffer(verts.tobytes())
            return self.ctx.vertex_array(
                self._prog,
                [(vbo, "3f 4f", "in_position", "in_color")],
            )

        def on_render(self, time: float, frametime: float):
            self.ctx.clear(0.05, 0.05, 0.08)
            self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
            self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

            self._prog["m_proj"].write(_mat4_bytes(self.camera.projection.matrix))
            self._prog["m_view"].write(_mat4_bytes(self.camera.matrix * _WORLD))

            if self._line_vao:
                self.ctx.line_width = 2.0
                self._line_vao.render(moderngl.LINES)

            if self._tri_vao:
                self._tri_vao.render(moderngl.TRIANGLES)

            # all movement handled here; camera.key_input is not used
            k = self.wnd.keys
            if self._held:
                d = np.array(self.camera.dir, dtype=float)
                up = np.array([0.0, 1.0, 0.0])

                fwd_h = np.array([d[0], 0.0, d[2]])
                fhm = np.linalg.norm(fwd_h)
                fwd_h = fwd_h / fhm if fhm > 1e-6 else np.array([1.0, 0.0, 0.0])
                right_h = np.cross(fwd_h, up)
                rhm = np.linalg.norm(right_h)
                right_h = right_h / rhm if rhm > 1e-6 else right_h

                move = np.zeros(3, dtype=float)
                # arrows: horizontal projection only
                if k.UP    in self._held: move += fwd_h
                if k.DOWN  in self._held: move -= fwd_h
                if k.RIGHT in self._held: move += right_h
                if k.LEFT  in self._held: move -= right_h
                # Shift/Space: world vertical only
                if k.SPACE in self._held: move += up
                if k.LEFT_SHIFT in self._held or k.RIGHT_SHIFT in self._held: move -= up
                # WASD: same horizontal projection as arrows
                if k.W in self._held: move += fwd_h
                if k.S in self._held: move -= fwd_h
                if k.D in self._held: move += right_h
                if k.A in self._held: move -= right_h

                mag = np.linalg.norm(move)
                if mag > 1e-6:
                    move /= mag
                pos = np.array([self.camera.position.x,
                                self.camera.position.y,
                                self.camera.position.z]) + move * 3.0 * frametime
                self.camera.set_position(pos[0], pos[1], pos[2])

            # 2D crosshair overlay — identity matrices, no depth test
            identity = _mat4_bytes(glm.mat4(1.0))
            self._prog["m_proj"].write(identity)
            self._prog["m_view"].write(identity)
            self.ctx.disable(moderngl.DEPTH_TEST)
            self._crosshair_vao.render(moderngl.TRIANGLES)
            self.ctx.enable(moderngl.DEPTH_TEST)

        def on_key_event(self, key, action, modifiers):
            k = self.wnd.keys
            movement_keys = {k.UP, k.DOWN, k.LEFT, k.RIGHT, k.SPACE,
                             k.LEFT_SHIFT, k.RIGHT_SHIFT, k.W, k.A, k.S, k.D}
            if action == k.ACTION_PRESS:
                if key in movement_keys:
                    self._held.add(key)
                elif key == k.ESCAPE:
                    self.wnd.close()
            elif action == k.ACTION_RELEASE:
                self._held.discard(key)

        def on_mouse_press_event(self, x: int, y: int, button: int):
            if button == self.wnd.mouse.right:
                self.wnd.mouse_exclusivity = not self.wnd.mouse_exclusivity

        def on_mouse_position_event(self, x: int, y: int, dx: int, dy: int):
            if self.wnd.mouse_exclusivity:
                self.camera.rot_state(-dx, -dy)

        def on_resize(self, width: int, height: int):
            self.camera.projection.update(aspect_ratio=width / height)

    return AktinaRenderer
