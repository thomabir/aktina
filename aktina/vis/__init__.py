"""Interactive 3D visualization of aktina traces.

``build_render_scene`` depends only on NumPy. ``make_renderer`` and ``show``
import ModernGL lazily so importing ``aktina.vis`` does not require a GL context.
"""

from __future__ import annotations

from aktina.vis.scene_builder import RenderScene, build_render_scene

__all__ = ["RenderScene", "build_render_scene", "make_renderer", "show"]


def make_renderer(render_scene: RenderScene):
    """Return a ``moderngl_window.WindowConfig`` subclass rendering ``render_scene``."""
    from aktina.vis.renderer import make_renderer as _make

    return _make(render_scene)


def show(traces, elements, e_in=None) -> None:
    """Build a render scene and open the interactive 3D viewer."""
    import moderngl_window as mglw

    scene = build_render_scene(traces, elements, e_in=e_in)
    mglw.run_window_config(make_renderer(scene))
