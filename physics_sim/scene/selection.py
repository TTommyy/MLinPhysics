"""What the user has picked for a partial scene."""

from collections.abc import Iterable

from physics_sim.core import Force


class SceneSelection:
    def __init__(self) -> None:
        self._entity_ids: set[str] = set()
        self._forces: list[Force] = []

    @property
    def entity_ids(self) -> frozenset[str]:
        return frozenset(self._entity_ids)

    @property
    def forces(self) -> list[Force]:
        return list(self._forces)

    @property
    def entity_count(self) -> int:
        return len(self._entity_ids)

    @property
    def force_count(self) -> int:
        return len(self._forces)

    @property
    def is_empty(self) -> bool:
        return not self._entity_ids and not self._forces

    def toggle_entity(self, entity_id: str) -> None:
        if entity_id in self._entity_ids:
            self._entity_ids.remove(entity_id)
        else:
            self._entity_ids.add(entity_id)

    def add_entities(self, entity_ids: Iterable[str]) -> None:
        self._entity_ids.update(entity_ids)

    def is_force_type_selected(self, name: str) -> bool:
        return any(type(f).get_name() == name for f in self._forces)

    def toggle_force_type(self, name: str, active_forces: Iterable[Force]) -> None:
        """A Force Manager row stands for every active instance of its type."""
        if self.is_force_type_selected(name):
            self._forces = [f for f in self._forces if type(f).get_name() != name]
        else:
            self._add_forces(f for f in active_forces if type(f).get_name() == name)

    def select_all(self, entity_ids: Iterable[str], forces: Iterable[Force]) -> None:
        self._entity_ids = set(entity_ids)
        self._forces = []
        self._add_forces(forces)

    def clear(self) -> None:
        self._entity_ids.clear()
        self._forces.clear()

    def _add_forces(self, forces: Iterable[Force]) -> None:
        for force in forces:
            if not any(force is existing for existing in self._forces):
                self._forces.append(force)
