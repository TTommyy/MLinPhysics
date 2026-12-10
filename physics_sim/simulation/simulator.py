import logging
import uuid

import numpy as np
from kivy.app import App
from kivy.clock import Clock
from kivy.config import Config
from kivy.core.window import Window
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.textinput import TextInput

from physics_sim.core import PhysicsEngine
from physics_sim.engines import NumpyPhysicsEngine
from physics_sim.forces import get_supported_forces
from physics_sim.scene.model import SceneData
from physics_sim.simulation.config import SimulationConfig
from physics_sim.simulation.scene_controller import SceneController
from physics_sim.ui import EntitySelector
from physics_sim.ui.sections import (
    ControlPanelSection,
    EnergyManagerSection,
    ForceManagerSection,
    InventoryPanelSection,
    ViewportSection,
)

logger = logging.getLogger(__name__)

BACKGROUND_COLOR = (229 / 255, 228 / 255, 226 / 255, 1)  # platinum

# Kivy key codes used for shortcuts
KEY_NAMES = {
    27: "escape",
    9: "tab",
    103: "g",
    102: "f",
    97: "a",
    32: "space",
}


class Simulator(App):
    """Main simulation controller built on Kivy (supports 2D and 3D)."""

    def __init__(
        self,
        config: SimulationConfig,
        engine: PhysicsEngine,
        fps: float = 60.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.title = config.window_title
        self._config = config
        self.engine = engine
        self._fps = fps
        self._is_setup = False
        self._update_event = None
        force_types = get_supported_forces()

        Config.set("kivy", "exit_on_escape", "0")
        # Right-drag orbits the camera. Without this, Kivy treats each right click as a
        # simulated second touch and leaves a red dot on the window.
        Config.set("input", "mouse", "mouse,disable_multitouch")

        self.layout = config.create_layout_manager()

        init_dim = int(getattr(engine, "dimensions", len(engine.bounds)))
        sim_depth = (
            float(engine.bounds[2])
            if len(engine.bounds) >= 3
            else float(config.sim_depth)
        )

        self.control_section = ControlPanelSection(self.layout.control_panel)
        self.viewport_section = ViewportSection(
            self.layout.viewport,
            config.sim_width,
            config.sim_height,
            sim_depth=sim_depth,
            dimensions=init_dim,
        )
        self.inventory_section = InventoryPanelSection(self.layout.inventory_panel)
        self.force_manager_section = ForceManagerSection(
            self.layout.top_placeholder,
            forces=force_types,
            dimensions=init_dim,
        )
        self.energy_manager_section = EnergyManagerSection(
            self.layout.bottom_placeholder
        )
        self.root_widget = self._build_root()

        self.entity_selector = EntitySelector()
        self._setup_callbacks()
        self.scene = SceneController(self)

        self.add_mode = False

        self._fps_timer = 0.0
        self._fps_counter = 0
        self._current_fps = fps

        self._energy_timer = 0.0
        self._inventory_timer = 0.0
        self._simulation_time = 0.0
        self._forces_render_cache: dict | None = None

    # ------------------------------------------------------------------ layout
    def _build_root(self) -> BoxLayout:
        cfg = self._config
        cp = cfg.control_panel_width_pct
        inv = cfg.inventory_panel_width_pct
        vp = cfg.viewport_height_pct
        top = (1.0 - vp) / 2

        root = BoxLayout(orientation="horizontal")
        middle = BoxLayout(
            orientation="vertical", size_hint_x=max(0.05, 1.0 - cp - inv)
        )

        self.control_section.size_hint_x = cp
        self.inventory_section.size_hint_x = inv
        self.force_manager_section.size_hint_y = top
        self.viewport_section.size_hint_y = vp
        self.energy_manager_section.size_hint_y = 1.0 - vp - top

        middle.add_widget(self.force_manager_section)
        middle.add_widget(self.viewport_section)
        middle.add_widget(self.energy_manager_section)

        root.add_widget(self.control_section)
        root.add_widget(middle)
        root.add_widget(self.inventory_section)
        root.size = (cfg.screen_width, cfg.screen_height)
        return root

    def _setup_callbacks(self):
        placement = self.control_section.placement_controls
        display = self.control_section.display_controls
        editor = self.control_section.entity_editor

        placement.on_add_mode_toggle = self._on_add_mode_toggle
        placement.on_object_type_change = self._on_object_type_change
        display.on_dimension_toggle = self._on_dimension_toggle
        display.on_grid_toggle = self._on_grid_toggle
        display.on_pause_toggle = self._on_pause_toggle
        display.on_forces_toggle = self._on_forces_toggle
        display.on_edit_entity = self._on_edit_entity_button
        editor.on_save = self._on_entity_editor_save
        editor.on_delete = self._on_entity_editor_delete

        self.force_manager_section.on_force_toggle = self._on_force_toggle
        self.force_manager_section.on_force_params_update = (
            self._on_force_params_update
        )

        self.viewport_section.on_click = self._on_viewport_click
        self.viewport_section.on_camera_changed = self._on_camera_changed

    # ------------------------------------------------------------------ app
    def setup(self):
        if self._is_setup:
            return
        logger.info("Setting up simulator")

        dims = int(getattr(self.engine, "dimensions", len(self.engine.bounds)))
        self.control_section.display_controls.set_dimensions(dims)
        self.control_section.entity_editor.set_dimensions(dims)
        self.force_manager_section.set_dimensions(dims)
        self.control_section.display_controls.set_grid_enabled(
            self.viewport_section.renderer.show_grid
        )
        self.control_section.display_controls.set_forces_enabled(
            self.viewport_section.renderer.show_forces
        )
        self.control_section.display_controls.set_pause_enabled(
            self.engine.is_paused()
        )

        entity_types = self.engine.get_supported_entity_types()
        self.control_section.placement_controls.set_available_entity_types(
            entity_types
        )

        active_forces = self.engine.get_forces()
        self.force_manager_section.update_active_forces(active_forces)

        self._refresh_inventory()
        self._update_status()
        self._is_setup = True
        logger.info("Simulator setup complete")

    def build(self):
        self.setup()
        return self.root_widget

    def on_start(self):
        Window.clearcolor = BACKGROUND_COLOR
        Window.bind(on_key_down=self._on_window_key_down)
        try:
            Window.size = (self._config.screen_width, self._config.screen_height)
            Window.maximize()
        except Exception as e:  # pragma: no cover
            logger.debug(f"Could not resize/maximize window: {e}")
        self._update_event = Clock.schedule_interval(self.on_update, 1.0 / self._fps)

    def on_stop(self):
        if self._update_event is not None:
            self._update_event.cancel()
            self._update_event = None
        Window.unbind(on_key_down=self._on_window_key_down)

    def run(self):
        self.setup()
        super().run()

    def close(self):
        self.stop()

    def pause(self) -> None:
        self.engine.toggle_pause()
        self.viewport_section.renderer.toggle_pause()
        self.control_section.display_controls.set_pause_enabled(
            self.engine.is_paused()
        )
        self._update_status()

    # ------------------------------------------------------------------ 2D / 3D switching
    def set_dimensions(self, dimensions: int) -> None:
        """Switch between 2D and 3D simulation modes.

        Removes all entities and forces, replaces the engine with a fresh 2D/3D
        engine, and switches viewport rendering and UI editors to the new dimension.
        """
        if dimensions not in (2, 3):
            raise ValueError(f"Unsupported dimensions: {dimensions}")
        dims = int(dimensions)
        logger.info(f"Switching simulation dimensions to {dims}D")

        was_paused = self.engine.is_paused()
        friction_enabled = getattr(self.engine, "friction_enabled", True)
        bvh_enabled = getattr(self.engine, "_bvh_enabled", True)

        # Clear existing engine state so any held references are emptied as well
        self.engine.clear()
        self.engine.clear_forces()

        if dims == 3:
            bounds: tuple[float, ...] = (
                self._config.sim_width,
                self._config.sim_height,
                self._config.sim_depth,
            )
        else:
            bounds = (self._config.sim_width, self._config.sim_height)

        new_engine = NumpyPhysicsEngine(
            bounds=bounds,
            bvh=bvh_enabled,
            friction_enabled=friction_enabled,
        )
        if was_paused:
            new_engine.pause()
        self._install_engine(new_engine)

    def _install_engine(self, new_engine: NumpyPhysicsEngine) -> None:
        """Switch the app to ``new_engine``, whose bounds are already in the config."""
        dims = new_engine.dimensions
        self.engine = new_engine

        self.viewport_section.renderer.set_dimensions(
            dims,
            sim_width=self._config.sim_width,
            sim_height=self._config.sim_height,
            sim_depth=self._config.sim_depth,
        )

        self.entity_selector.clear_selection()
        self.control_section.display_controls.set_dimensions(dims)
        self.control_section.entity_editor.set_dimensions(dims)
        self.force_manager_section.set_dimensions(dims)
        self.force_manager_section.update_active_forces(self.engine.get_forces())
        self.energy_manager_section.clear_history()

        self._simulation_time = 0.0
        self._energy_timer = 0.0
        self._inventory_timer = 0.0
        self._forces_render_cache = None

        self._refresh_inventory()
        self._refresh_forces_render_cache()
        self._update_status()
        self.on_draw()

    def apply_scene_replace(self, scene: SceneData) -> None:
        """Replace the whole simulation. Raises before changing anything if invalid."""
        new_engine = NumpyPhysicsEngine(
            bounds=scene.bounds,
            bvh=scene.bvh_enabled,
            friction_enabled=scene.friction_enabled,
        )
        new_engine.import_scene(scene, "replace")
        if self.engine.is_paused():
            new_engine.pause()

        self.control_section.placement_controls.set_add_mode(False)
        self._on_add_mode_toggle(False)
        self.control_section.entity_editor.clear()

        self._config.sim_width = scene.bounds[0]
        self._config.sim_height = scene.bounds[1]
        if scene.dimensions == 3:
            self._config.sim_depth = scene.bounds[2]
        self._install_engine(new_engine)
        self._simulation_time = scene.sim_time

    def refresh_after_merge(self) -> None:
        self.force_manager_section.update_active_forces(self.engine.get_forces())
        self._refresh_inventory()
        self._refresh_forces_render_cache()
        self.on_draw()

    def toggle_dimensions(self) -> int:
        """Toggle between 2D and 3D modes and return the new dimension count."""
        current = int(getattr(self.engine, "dimensions", len(self.engine.bounds)))
        target = 3 if current == 2 else 2
        self.set_dimensions(target)
        return target

    # ------------------------------------------------------------------ loop
    def on_update(self, delta_time: float):
        if not self.engine.is_paused():
            self.engine.step(self._config.timestep)
            self._simulation_time += self._config.timestep

        self._fps_counter += 1
        self._fps_timer += delta_time
        if self._fps_timer >= 1.0:
            self._current_fps = self._fps_counter / self._fps_timer
            self._fps_counter = 0
            self._fps_timer = 0.0

        if not self.engine.is_paused():
            self._energy_timer += delta_time
            if self._energy_timer >= self._config.energy_calc_interval:
                self._sample_energy()
                self._energy_timer = 0.0

        self._inventory_timer += delta_time
        if (
            self._inventory_timer >= self._config.inventory_update_interval
            and not self.scene.is_editing
        ):
            self._refresh_inventory()
            self.force_manager_section.update_active_forces(
                self.engine.get_forces()
            )
            self._refresh_forces_render_cache()
            self._inventory_timer = 0.0

        self.on_draw()

    def _sample_energy(self):
        energies = self.engine.get_energies()
        self.energy_manager_section.add_energy_sample(
            ke=energies["kinetic"],
            pe=energies["potential"],
            total=energies["total"],
            time=self._simulation_time,
        )

    def _refresh_inventory(self):
        data = (
            self.engine.get_scene_inventory_data()
            if self.scene.is_editing
            else self.engine.get_inventory_data()
        )
        self.inventory_section.render_with_data(data)

    def _refresh_forces_render_cache(self):
        renderer = self.viewport_section.renderer
        if not renderer.show_forces:
            self._forces_render_cache = None
            return
        d = int(getattr(self.engine, "dimensions", len(self.engine.bounds)))
        points_list = renderer.get_grid_sample_points()
        sample_points = np.asarray(points_list, dtype=np.float64).reshape(-1, d)
        self._forces_render_cache = self.engine.get_forces_render_data(
            sample_points
        )

    def _update_status(self):
        self.control_section.update_status(
            self.add_mode, self.engine.is_paused(), self.scene.is_editing
        )

    def on_draw(self):
        renderer = self.viewport_section.renderer
        selected = self.entity_selector.get_selected_entity()
        if self.scene.is_editing:
            renderer.selected_entity_ids = set(self.scene.selection.entity_ids)
        else:
            renderer.selected_entity_ids = {selected} if selected else set()

        if renderer.show_forces and (
            self._forces_render_cache is None or not renderer._grid_sample_points
        ):
            self._refresh_forces_render_cache()
        renderer.render_forces_data(self._forces_render_cache)

        render_data = self.engine.get_render_data()
        self.viewport_section.render_with_data(render_data)

        self.control_section.status_display.update_debug_info(
            fps=self._current_fps,
            entity_counts=self.engine.get_entity_counts_by_type(),
        )

    # ------------------------------------------------------------------ input
    def _any_text_input_focused(self) -> bool:
        for widget in self.root_widget.walk(restrict=True):
            if isinstance(widget, TextInput) and widget.focus:
                return True
        return False

    def _on_window_key_down(self, window, key, scancode, codepoint, modifiers):
        name = KEY_NAMES.get(key)
        if name is None:
            return False
        handled = self.scene.handle_key(name)
        if handled is not None:
            return handled
        if name != "escape" and self._any_text_input_focused():
            return False
        return bool(self.on_key_press(name, modifiers))

    def on_key_press(self, key, modifiers=None):
        if isinstance(key, int):
            key = KEY_NAMES.get(key, "")
        key = str(key).lower()
        logger.debug(f"Key pressed: {key} (modifiers: {modifiers})")

        if key == "g":
            self._on_grid_toggle()
        elif key == "f":
            self._on_forces_toggle()
        elif key == "space":
            self._on_pause_toggle()
        elif key == "a":
            self.control_section.placement_controls.set_add_mode(not self.add_mode)
            self._on_add_mode_toggle(not self.add_mode)
        elif key == "escape":
            if self.add_mode:
                logger.info("Exiting add mode via ESC")
                self.control_section.placement_controls.set_add_mode(False)
                self._on_add_mode_toggle(False)
            else:
                logger.info("Closing window via ESC")
                self.close()
        elif key == "tab" and self.add_mode:
            self.control_section.placement_controls.cycle_type()
        else:
            return False
        return True

    def _on_viewport_click(self, x: float, y: float, button: str):
        self.on_mouse_press(x, y, button, [])

    def _on_camera_changed(self):
        self._refresh_forces_render_cache()
        self.on_draw()

    def on_mouse_press(self, x: float, y: float, button="left", modifiers=None):
        logger.debug(f"Mouse click: button={button}, screen=({x:.2f}, {y:.2f})")
        if button not in ("left", 1) or self.scene.is_editing:
            return

        renderer = self.viewport_section.renderer
        dims = int(getattr(self.engine, "dimensions", len(self.engine.bounds)))

        if dims == 3:
            if self.add_mode:
                pos_3d = renderer.screen_to_physics_3d(x, y, clamp_to_bounds=True)
                if pos_3d is None:
                    logger.info("Click outside 3D simulation box; entity not added")
                    return
                self._add_entity_at(pos_3d)
                return

            if self.engine.is_paused():
                render_data = self.engine.get_render_data()
                selected_id = self.entity_selector.select_entity_screen_3d(
                    x, y, render_data, renderer
                )
                if selected_id:
                    self._load_entity_into_editor(selected_id)
                else:
                    self.control_section.entity_editor.clear()
            return

        phys_x = renderer.screen_to_physics_x(x)
        phys_y = renderer.screen_to_physics_y(y)
        click_pos = np.array([phys_x, phys_y], dtype=np.float64)

        if self.add_mode:
            self._add_entity_at(click_pos)
            return

        if self.engine.is_paused():
            render_data = self.engine.get_render_data()
            selected_id = self.entity_selector.select_entity(click_pos, render_data)
            if selected_id:
                self._load_entity_into_editor(selected_id)
            else:
                logger.debug("No entity selected at click position")
                self.control_section.entity_editor.clear()

    def _add_entity_at(self, click_pos: np.ndarray):
        entity_class = (
            self.control_section.placement_controls.get_selected_entity_type()
        )
        if not entity_class:
            logger.warning("Add mode active but no entity type selected")
            return
        bounds = self.engine.bounds
        if len(click_pos) != len(bounds) or not all(
            0.0 <= float(click_pos[k]) <= float(bounds[k])
            for k in range(len(bounds))
        ):
            logger.info("Click outside simulation bounds; entity not added")
            return
        try:
            entity = self.control_section.entity_editor.get_entity_object(
                click_pos, entity_id=self._generate_entity_id()
            )
            if entity is None:
                logger.error("Failed to create entity from editor")
                return
            self.engine.add_entity(entity)
            logger.info(f"Created {entity_class.__name__} at {click_pos.tolist()}")
            self._refresh_inventory()
        except Exception as e:
            logger.error(f"Failed to create entity: {e}")

    def _existing_entity_ids(self) -> set[str]:
        return {str(d["id"]) for d in self.engine.get_render_data()}

    def _generate_entity_id(self) -> str:
        existing = self._existing_entity_ids()
        while True:
            candidate = uuid.uuid4().hex[:8]
            if candidate not in existing:
                return candidate

    def _load_entity_into_editor(self, entity_id: str) -> bool:
        entity = self.engine.get_entity_for_editing(entity_id)
        if entity is None:
            return False
        logger.info(f"Entity selected: {entity.__class__.__name__}")
        self.control_section.entity_editor.set_entity_instance(entity)
        return True

    def on_mouse_scroll(self, x: int, y: int, scroll_x: int, scroll_y: int):
        self.inventory_section.on_mouse_scroll(x, y, scroll_x, scroll_y)

    # ------------------------------------------------------------------ entities
    def add_entity(self, entity):
        if entity.id in self._existing_entity_ids():
            entity.id = self._generate_entity_id()
        logger.info(
            f"Adding entity: {entity.__class__.__name__} at position {entity.position}"
        )
        self.engine.add_entity(entity)
        self._refresh_inventory()

    def clear_entities(self):
        self.engine.clear()
        self.entity_selector.clear_selection()
        self.control_section.entity_editor.clear()
        self._refresh_inventory()

    # ------------------------------------------------------------------ UI callbacks
    def _on_dimension_toggle(self, new_dimensions: int | None = None):
        if new_dimensions is None:
            self.toggle_dimensions()
        else:
            self.set_dimensions(int(new_dimensions))

    def _on_add_mode_toggle(self, enabled: bool):
        self.add_mode = enabled
        logger.info(f"Add mode: {enabled}")
        if enabled:
            self.entity_selector.clear_selection()
            entity_class = (
                self.control_section.placement_controls.get_selected_entity_type()
            )
            if entity_class:
                self.control_section.entity_editor.set_entity_type(entity_class)
        else:
            self.control_section.entity_editor.clear()
        self._update_status()

    def _on_object_type_change(self, entity_class: type):
        logger.info(f"Entity type changed to: {entity_class.__name__}")
        if self.add_mode:
            self.control_section.entity_editor.set_entity_type(entity_class)

    def _on_grid_toggle(self):
        self.viewport_section.renderer.toggle_grid()
        self.control_section.display_controls.set_grid_enabled(
            self.viewport_section.renderer.show_grid
        )

    def _on_pause_toggle(self):
        self.pause()
        if not self.engine.is_paused():
            self.entity_selector.clear_selection()
            if self.control_section.entity_editor.mode == "edit":
                self.control_section.entity_editor.clear()
        self._refresh_inventory()

    def _on_edit_entity_button(self):
        entity_id = self.entity_selector.get_selected_entity()
        if entity_id:
            self._load_entity_into_editor(entity_id)

    def _on_forces_toggle(self):
        renderer = self.viewport_section.renderer
        renderer.toggle_forces()
        self.control_section.display_controls.set_forces_enabled(
            renderer.show_forces
        )
        self._refresh_forces_render_cache()

    def _on_entity_editor_save(self, params: dict):
        logger.info("Saving entity from editor")
        editor = self.control_section.entity_editor
        entity = editor.entity_instance
        if not entity:
            return
        try:
            entity.update_physics_data(params)
            success = self.engine.update_entity_from_object(entity)
            if success:
                logger.info(f"Entity updated: {entity.__class__.__name__}")
                errors = list(editor.validation_errors)
                self._load_entity_into_editor(entity.id)
                if errors:
                    editor.validation_errors = errors
                    editor._report_errors()
                self._refresh_inventory()
            else:
                logger.error("Failed to update entity in engine")
        except Exception as e:
            logger.error(f"Failed to update entity: {e}")

    def _on_entity_editor_delete(self, entity_id):
        logger.info(f"Delete entity {entity_id} from engine")
        if not entity_id:
            return
        try:
            self.engine.remove_entity(entity_id)
        except Exception as e:
            logger.error(f"Failed to remove entity: {e}")
            return
        if self.entity_selector.get_selected_entity() == entity_id:
            self.entity_selector.clear_selection()
        self.control_section.entity_editor.clear()
        self._refresh_inventory()

    def _create_default_force_for_engine(self, force_class: type):
        dims = int(getattr(self.engine, "dimensions", len(self.engine.bounds)))
        try:
            defaults = force_class.get_default_parameters(dimensions=dims)
        except TypeError:
            defaults = force_class.get_default_parameters()
        if "center" in defaults:
            center = np.asarray(self.engine.bounds, dtype=np.float64) * 0.5
            return force_class(center=center)
        return force_class()

    def _on_force_toggle(self, force_class: type, enabled: bool):
        force_name = force_class.__name__
        logger.info(f"Force toggle: {force_name} -> {enabled}")

        if enabled:
            self.engine.add_force(self._create_default_force_for_engine(force_class))
            logger.info(f"Added force: {force_name}")
        else:
            for force in list(self.engine.get_forces()):
                if type(force).__name__ == force_name:
                    self.engine.remove_force(force)
                    logger.info(f"Removed force: {force_name}")
                    break

        self.force_manager_section.update_active_forces(self.engine.get_forces())
        self._refresh_forces_render_cache()

    def _on_force_params_update(self, force_instance, params: dict):
        force_name = type(force_instance).__name__
        logger.info(f"Updating force parameters: {force_name}")
        if force_instance.update_parameters(params):
            logger.info(f"Force parameters updated: {force_name}")
        else:
            logger.error(f"Failed to update force parameters: {force_name}")

        self.force_manager_section.update_active_forces(self.engine.get_forces())
        self._refresh_forces_render_cache()
