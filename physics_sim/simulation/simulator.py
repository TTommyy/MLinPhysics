import logging
import uuid

import numpy as np
from kivy.app import App
from kivy.clock import Clock
from kivy.config import Config
from kivy.core.window import Window
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.textinput import TextInput

from physics_sim.core import BallStates, Force, PhysicsEngine, SceneData
from physics_sim.forces import get_supported_forces
from physics_sim.simulation.blending import blend
from physics_sim.simulation.config import SimulationConfig
from physics_sim.simulation.scene_controller import SceneController
from physics_sim.simulation.sim_clock import SimClock
from physics_sim.simulation.style_controller import StyleController
from physics_sim.simulation.trail_controller import TrailController
from physics_sim.speeds import SPEEDS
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
    101: "e",
    116: "t",
    97: "a",
    32: "space",
    45: "minus",
    61: "equals",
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

        init_dim = engine.dimensions

        self.control_section = ControlPanelSection(self.layout.control_panel)
        self.viewport_section = ViewportSection(
            self.layout.viewport,
            bounds=engine.bounds,
            textures=config.textures,
            view=config.view,
            trails=config.trails,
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
        self.trails = TrailController(self)
        self.styles = StyleController(self)

        self.add_mode = False
        # The values of forces that are off
        self._inactive_forces: dict[type[Force], Force] = {}

        self._fps_timer = 0.0
        self._fps_counter = 0
        self._current_fps = fps

        self._energy_timer = 0.0
        self._inventory_timer = 0.0
        self.simulation_time = 0.0

        self.clock = SimClock(config.timestep)
        self._before: BallStates | None = None
        self._after: BallStates | None = None

    @property
    def settings(self) -> SimulationConfig:
        return self._config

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
        style = self.control_section.style_controls
        speed = self.control_section.speed_controls
        editor = self.control_section.entity_editor

        placement.on_add_mode_toggle = self.set_add_mode
        placement.on_object_type_change = self._on_object_type_change
        self.control_section.scene_controls.on_dimension_toggle = self.set_dimensions
        style.on_grid_toggle = self._on_grid_toggle
        speed.on_pause_toggle = self._on_pause_toggle
        speed.on_speed_change = self.set_speed
        style.on_forces_toggle = self._on_forces_toggle
        style.on_entities_toggle = self._on_entities_toggle
        editor.on_change = self._on_entity_change
        editor.on_delete = self._on_entity_editor_delete
        editor.on_close = self._on_entity_editor_close

        self.force_manager_section.on_force_toggle = self._on_force_toggle
        self.force_manager_section.on_parameter_change = self._on_force_change
        self.force_manager_section.get_inactive_force = self._inactive_force

        self.viewport_section.on_click = self._on_viewport_click
        self.viewport_section.on_camera_changed = self._on_camera_changed

    # ------------------------------------------------------------------ app
    def setup(self):
        if self._is_setup:
            return
        logger.info("Setting up simulator")

        dims = self.engine.dimensions
        self.control_section.scene_controls.set_dimensions(dims)
        self.control_section.entity_editor.set_dimensions(dims)
        self.force_manager_section.set_dimensions(dims)
        self.control_section.style_controls.set_grid_enabled(
            self.viewport_section.renderer.show_grid
        )
        self.control_section.style_controls.set_forces_enabled(
            self.viewport_section.renderer.show_forces
        )
        self.control_section.style_controls.set_entities_enabled(
            self.viewport_section.renderer.show_entities
        )
        self.control_section.speed_controls.set_pause_enabled(
            self.engine.is_paused()
        )

        entity_types = self.engine.get_supported_entity_types()
        self.control_section.placement_controls.set_available_entity_types(
            entity_types
        )

        active_forces = self.engine.get_forces()
        self.force_manager_section.update_active_forces(active_forces)

        self.refresh_inventory()
        self.update_status()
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
        self.clock.show_exact()
        self.control_section.speed_controls.set_pause_enabled(
            self.engine.is_paused()
        )
        self.update_status()

    def set_speed(self, speed: float) -> None:
        self.clock.speed = speed
        self.control_section.speed_controls.set_speed(speed)
        self.control_section.status_display.update_speed(speed, 1.0)

    def _move_speed(self, stops: int) -> None:
        index = SPEEDS.index(self.clock.speed) + stops
        if 0 <= index < len(SPEEDS):
            self.set_speed(SPEEDS[index])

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
        friction_enabled = self.engine.friction_enabled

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

        new_engine = self.engine.create_empty(
            bounds=bounds,
            friction_enabled=friction_enabled,
        )
        if was_paused:
            new_engine.pause()
        self._install_engine(new_engine)

    def _install_engine(self, new_engine: PhysicsEngine) -> None:
        """Switch the app to ``new_engine``, whose bounds are already in the config."""
        dims = new_engine.dimensions
        self.engine = new_engine
        self._inactive_forces.clear()
        self._before = self._after = None
        self.clock.show_exact()

        self.viewport_section.renderer.set_bounds(new_engine.bounds)

        self.entity_selector.clear_selection()
        self.control_section.scene_controls.set_dimensions(dims)
        self.control_section.entity_editor.set_dimensions(dims)
        self.force_manager_section.set_dimensions(dims)
        self.force_manager_section.update_active_forces(self.engine.get_forces())
        self.energy_manager_section.clear_history()
        self.trails.reset()

        self.simulation_time = 0.0
        self._energy_timer = 0.0
        self._inventory_timer = 0.0

        self.refresh_inventory()
        self.update_status()
        self.on_draw()

    def apply_scene_replace(self, scene: SceneData) -> None:
        """Replace the whole simulation. Raises before changing anything if invalid."""
        new_engine = self.engine.create_empty(
            bounds=scene.bounds,
            friction_enabled=scene.friction_enabled,
        )
        new_engine.import_scene(scene, "replace")
        if self.engine.is_paused():
            new_engine.pause()

        self.control_section.placement_controls.set_add_mode(False)
        self.set_add_mode(False)
        self.control_section.entity_editor.clear()

        self._config.sim_width = scene.bounds[0]
        self._config.sim_height = scene.bounds[1]
        if scene.dimensions == 3:
            self._config.sim_depth = scene.bounds[2]
        self._install_engine(new_engine)
        self.simulation_time = scene.sim_time

    def refresh_after_merge(self) -> None:
        self.force_manager_section.update_active_forces(self.engine.get_forces())
        self.refresh_inventory()
        self.on_draw()

    def toggle_dimensions(self) -> int:
        """Toggle between 2D and 3D modes and return the new dimension count."""
        current = self.engine.dimensions
        target = 3 if current == 2 else 2
        self.set_dimensions(target)
        return target

    # ------------------------------------------------------------------ loop
    def on_update(self, delta_time: float):
        if not self.engine.is_paused():
            self._run_steps(delta_time)

        self._fps_counter += 1
        self._fps_timer += delta_time
        if self._fps_timer >= 1.0:
            self._current_fps = self._fps_counter / self._fps_timer
            self._fps_counter = 0
            self._fps_timer = 0.0
            kept_up = self.clock.take_kept_up()
            self.control_section.status_display.update_speed(
                self.clock.speed, 1.0 if self.engine.is_paused() else kept_up
            )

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
            self.refresh_inventory()
            self.force_manager_section.update_active_forces(
                self.engine.get_forces()
            )
            self._inventory_timer = 0.0

        self.on_draw()

    def _run_steps(self, delta_time: float) -> None:
        first = True

        def step():
            nonlocal first
            if first:
                # The user may have changed something since the last frame.
                self._before = self.engine.get_ball_states()
                first = False
            else:
                self._before = self._after
            self.engine.step(self._config.timestep)
            self._after = self.engine.get_ball_states()
            self.trails.recorder.record(self._before, self._after)
            self.simulation_time += self._config.timestep

        self.clock.run(delta_time, step)

    def _sample_energy(self):
        energies = self.engine.get_energies()
        self.energy_manager_section.add_energy_sample(
            ke=energies["kinetic"],
            pe=energies["potential"],
            total=energies["total"],
            time=self.simulation_time,
        )

    def refresh_inventory(self):
        data = (
            self.engine.get_scene_inventory_data()
            if self.scene.is_editing
            else self.engine.get_inventory_data()
        )
        self.inventory_section.render_with_data(data)

    def update_status(self):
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

        renderer.entities_needed = self.add_mode or self.scene.is_editing

        render_data = self.engine.get_render_data()
        shown_step: float = self.trails.recorder.step
        if (
            not self.engine.is_paused()
            and self._before is not None
            and self._after is not None
        ):
            blend(render_data, self._before, self._after, self.clock.part)
            shown_step += self.clock.part - 1
        self.viewport_section.render_with_data(
            render_data,
            self.engine.get_forces_render_data,
            self.trails.shown(render_data, shown_step),
        )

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
        elif key == "e":
            self._on_entities_toggle()
        elif key == "minus":
            self._move_speed(-1)
        elif key == "equals":
            self._move_speed(1)
        elif key == "space":
            self._on_pause_toggle()
        elif key == "a":
            self.control_section.placement_controls.set_add_mode(not self.add_mode)
            self.set_add_mode(not self.add_mode)
        elif key == "escape":
            if self.add_mode:
                logger.info("Exiting add mode via ESC")
                self.control_section.placement_controls.set_add_mode(False)
                self.set_add_mode(False)
            else:
                logger.info("Closing window via ESC")
                self.close()
        elif key == "tab" and self.add_mode:
            self.control_section.placement_controls.cycle_type()
        else:
            return self.trails.handle_key(key)
        return True

    def _on_viewport_click(self, x: float, y: float, button: str):
        self.on_mouse_press(x, y, button, [])

    def _on_camera_changed(self):
        self.on_draw()

    def on_mouse_press(self, x: float, y: float, button="left", modifiers=None):
        logger.debug(f"Mouse click: button={button}, screen=({x:.2f}, {y:.2f})")
        if button not in ("left", 1) or self.scene.is_editing:
            return

        viewport = self.viewport_section.renderer.viewport
        if self.add_mode:
            place = viewport.to_physics(x, y)
            if place is None:
                logger.info("Click outside 3D simulation box; entity not added")
                return
            self._add_entity_at(place)
            return

        render_data = self.engine.get_render_data()
        if self.engine.dimensions == 3:
            selected_id = self.entity_selector.select_entity_screen_3d(
                x, y, render_data, viewport
            )
        else:
            selected_id = self.entity_selector.select_entity(
                viewport.to_physics(x, y), render_data
            )
        if not selected_id:
            self.control_section.entity_editor.clear()
            return
        if not self.engine.is_paused():
            self.pause()
        self._load_entity_into_editor(selected_id)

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
            self.refresh_inventory()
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
        self.refresh_inventory()

    def clear_entities(self):
        self.engine.clear()
        self.trails.reset()
        self.entity_selector.clear_selection()
        self.control_section.entity_editor.clear()
        self.refresh_inventory()

    # ------------------------------------------------------------------ UI callbacks
    def set_add_mode(self, enabled: bool):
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
        self.update_status()

    def _on_object_type_change(self, entity_class: type):
        logger.info(f"Entity type changed to: {entity_class.__name__}")
        if self.add_mode:
            self.control_section.entity_editor.set_entity_type(entity_class)

    def _on_grid_toggle(self):
        self.viewport_section.renderer.toggle_grid()
        self.control_section.style_controls.set_grid_enabled(
            self.viewport_section.renderer.show_grid
        )

    def _on_pause_toggle(self):
        self.pause()
        if not self.engine.is_paused():
            self.entity_selector.clear_selection()
            if self.control_section.entity_editor.mode == "edit":
                self.control_section.entity_editor.clear()
        self.refresh_inventory()

    def _on_forces_toggle(self):
        renderer = self.viewport_section.renderer
        renderer.toggle_forces()
        self.control_section.style_controls.set_forces_enabled(
            renderer.show_forces
        )

    def _on_entities_toggle(self):
        renderer = self.viewport_section.renderer
        renderer.toggle_entities()
        self.control_section.style_controls.set_entities_enabled(
            renderer.show_entities
        )

    def _on_entity_change(self, entity_id: str, name: str, value) -> None:
        """Change one parameter. Raises ``ValueError`` if the value isn't possible."""
        entity = self.engine.get_entity_for_editing(entity_id)
        if entity is None:
            return
        if not entity.update_physics_data({name: value}):
            raise ValueError(f"{value} isn't possible.")
        self.engine.update_entity_from_object(entity)
        logger.info(f"Changed {name} of entity {entity_id}")
        self.refresh_inventory()

    def _on_entity_editor_close(self) -> None:
        if self.add_mode:
            self.control_section.placement_controls.set_add_mode(False)
            self.set_add_mode(False)
            return
        self.entity_selector.clear_selection()
        self.control_section.entity_editor.clear()

    def _on_entity_editor_delete(self, entity_id):
        logger.info(f"Delete entity {entity_id} from engine")
        if not entity_id:
            return
        try:
            self.engine.remove_entity(entity_id)
        except Exception as e:
            logger.error(f"Failed to remove entity: {e}")
            return
        self.trails.forget(entity_id)
        if self.entity_selector.get_selected_entity() == entity_id:
            self.entity_selector.clear_selection()
        self.control_section.entity_editor.clear()
        self.refresh_inventory()

    def _create_default_force_for_engine(self, force_class: type):
        dims = self.engine.dimensions
        try:
            defaults = force_class.get_default_parameters(dimensions=dims)
        except TypeError:
            defaults = force_class.get_default_parameters()
        if "center" in defaults:
            center = np.asarray(self.engine.bounds, dtype=np.float64) * 0.5
            return force_class(center=center)
        return force_class()

    def _inactive_force(self, force_class: type[Force]) -> Force:
        """Holds the values of a force that is off, for when it is turned on."""
        if force_class not in self._inactive_forces:
            force = self._create_default_force_for_engine(force_class)
            force.set_dimensions(self.engine.dimensions)
            self._inactive_forces[force_class] = force
        return self._inactive_forces[force_class]

    def _on_force_toggle(self, force_class: type[Force], enabled: bool) -> None:
        logger.info(f"Force toggle: {force_class.__name__} -> {enabled}")
        if enabled:
            values = self._inactive_force(force_class).get_settable_parameters()
            # Not the old object, because an explosion that is over would stay over
            force = self._create_default_force_for_engine(force_class)
            force.update_parameters({name: meta["default"] for name, meta in values.items()})
            self.engine.add_force(force)
        else:
            active = [f for f in self.engine.get_forces() if type(f) is force_class]
            for force in active:
                self.engine.remove_force(force)
                self._inactive_forces[force_class] = force
        self.force_manager_section.update_active_forces(self.engine.get_forces())

    def _on_force_change(self, force: Force, name: str, value) -> None:
        """Change one parameter. Raises ``ValueError`` if the value isn't possible."""
        if not force.update_parameters({name: value}):
            raise ValueError(f"{value} isn't possible.")
        logger.info(f"Changed {name} of {type(force).__name__}")
