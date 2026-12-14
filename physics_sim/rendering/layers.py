from kivy.graphics import InstructionGroup


class Layers:
    """What to draw on, back to front. Each part of the renderer adds to its layers."""

    def __init__(self):
        self.root = InstructionGroup()
        self.background = self._add()
        self.field_below_grid = self._add()
        self.grid = self._add()
        self.field = self._add()
        self.markers = self._add()
        self.labels = self._add()
        self.trails = self._add()
        self.entities = self._add()
        self.legend = self._add()
        self.selection = self._add()

    def _add(self) -> InstructionGroup:
        group = InstructionGroup()
        self.root.add(group)
        return group
