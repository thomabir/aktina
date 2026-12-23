"""ModernGL interactive 3D window renderer for ``RenderScene``."""

from __future__ import annotations

import moderngl
import moderngl_window as mglw
import numpy as np
import pyglm.glm as glm
from moderngl_window.scene.camera import KeyboardCamera

from aktina.vis.scene_builder import RenderScene
from aktina.vis.shaders import FRAG, VERT


def _mat4_bytes(m) -> bytes:
    # pyglm stores matrices row-major; GLSL mat4 uniforms expect column-major bytes.
    return bytes(glm.transpose(m))


def make_renderer(render_scene: RenderScene) -> type[mglw.WindowConfig]:
    """Return a ``WindowConfig`` subclass configured to render ``render_scene``."""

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
            self.camera.set_position(5.0, 4.0, -2.0)
            self.camera.set_rotation(125.0, -30.0)

            self._prog = self.ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
            self._line_vao = self._upload_buffer(render_scene.line_data)
            self._tri_vao = self._upload_buffer(render_scene.triangle_data)
            self._crosshair_vao = self._build_crosshair()
            self._held: set[int] = set()

        def _upload_buffer(self, data: np.ndarray):
            if len(data) == 0:
                return None
            vbo = self.ctx.buffer(data.tobytes())
            return self.ctx.vertex_array(
                self._prog,
                [(vbo, "3f 4f", "in_position", "in_color")],
            )

        def _build_crosshair(self):
            aspect = self.wnd.aspect_ratio
            half_len = 0.022
            half_thick = 0.0025
            half_len_y = half_len * aspect
            half_thick_y = half_thick * aspect
            color = (1.0, 1.0, 1.0, 0.9)

            def quad(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
                return [
                    [x0, y1, 0.0, *color],
                    [x0, y0, 0.0, *color],
                    [x1, y1, 0.0, *color],
                    [x1, y1, 0.0, *color],
                    [x0, y0, 0.0, *color],
                    [x1, y0, 0.0, *color],
                ]

            verts = np.array(
                quad(-half_len, -half_thick_y, half_len, half_thick_y)
                + quad(-half_thick, -half_len_y, half_thick, half_len_y),
                dtype=np.float32,
            )
            return self._upload_buffer(verts)

        def _update_camera(self, frametime: float) -> None:
            if not self._held:
                return

            keys = self.wnd.keys
            look = np.array(self.camera.dir, dtype=float)
            up = np.array([0.0, 1.0, 0.0])

            fwd = np.array([look[0], 0.0, look[2]])
            fwd_norm = np.linalg.norm(fwd)
            fwd = fwd / fwd_norm if fwd_norm > 1e-6 else np.array([1.0, 0.0, 0.0])
            right = np.cross(fwd, up)

            move = np.zeros(3, dtype=float)
            if keys.UP in self._held or keys.W in self._held:
                move += fwd
            if keys.DOWN in self._held or keys.S in self._held:
                move -= fwd
            if keys.RIGHT in self._held or keys.D in self._held:
                move += right
            if keys.LEFT in self._held or keys.A in self._held:
                move -= right
            if keys.SPACE in self._held:
                move += up
            if keys.LEFT_SHIFT in self._held or keys.RIGHT_SHIFT in self._held:
                move -= up

            mag = np.linalg.norm(move)
            if mag > 1e-6:
                move /= mag
            pos = (
                np.array([self.camera.position.x, self.camera.position.y, self.camera.position.z])
                + move * self.camera.velocity * frametime
            )
            self.camera.set_position(pos[0], pos[1], pos[2])

        def on_render(self, time: float, frametime: float):
            self.ctx.clear(0.05, 0.05, 0.08)
            self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
            self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

            self._prog["m_proj"].write(_mat4_bytes(self.camera.projection.matrix))
            self._prog["m_view"].write(_mat4_bytes(self.camera.matrix))

            if self._line_vao is not None:
                self.ctx.line_width = 2.0
                self._line_vao.render(moderngl.LINES)

            if self._tri_vao is not None:
                self._tri_vao.render(moderngl.TRIANGLES)

            self._update_camera(frametime)

            # 2D crosshair overlay in NDC
            identity = _mat4_bytes(glm.mat4(1.0))
            self._prog["m_proj"].write(identity)
            self._prog["m_view"].write(identity)
            self.ctx.disable(moderngl.DEPTH_TEST)
            self._crosshair_vao.render(moderngl.TRIANGLES)
            self.ctx.enable(moderngl.DEPTH_TEST)

        def on_key_event(self, key, action, modifiers):
            keys = self.wnd.keys
            movement_keys = {
                keys.UP,
                keys.DOWN,
                keys.LEFT,
                keys.RIGHT,
                keys.SPACE,
                keys.LEFT_SHIFT,
                keys.RIGHT_SHIFT,
                keys.W,
                keys.A,
                keys.S,
                keys.D,
            }
            if action == keys.ACTION_PRESS:
                if key in movement_keys:
                    self._held.add(key)
                elif key == keys.ESCAPE:
                    self.wnd.close()
            elif action == keys.ACTION_RELEASE:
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
