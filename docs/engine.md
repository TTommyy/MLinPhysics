# Physics engine
How the simulation is computed. For the formulas, see [Forces](./forces.md) and
[Collisions](./colision.md).

# Design
The interfaces are in `physics_sim/core`. The app only uses those, so it works with any
engine that implements them. `physics_sim/engines/numpy_engine` is the one there is.

| In `core` | What it does |
|---|---|
| `PhysicsEngine` | Everything the app can ask of an engine: entities, forces, running, data for drawing and the panels, scenes |
| `Force` | One force or constraint. The engine asks it for vectors or new positions |
| `Entity` | A ball or an obstacle, as it is added and edited |
| `BallStates` | Where all balls are at one moment |
| `SceneData`, `ForceRecord`, `ImportReport` | What an engine exports and imports. How that is stored in files is up to `physics_sim/scene` |

`NumpyPhysicsEngine` creates the parts and decides what each one does when:

```mermaid
flowchart TD
    Simulator --> PhysicsEngine
    PhysicsEngine -.->|implemented by| NumpyPhysicsEngine
    NumpyPhysicsEngine --> Step["ForceSystem, Integrator, Constraints,<br>Boundaries, Broadphase, CollisionSolver"]
    NumpyPhysicsEngine --> Read["DataExport, Energy, SceneIO"]
    Step --> EntityStore
    Read --> EntityStore
```

| Part | What it does |
|---|---|
| `EntityStore` | Holds all entities as arrays, with one row per entity. Adds, updates and removes them |
| `ForceSystem` | Checks and applies forces, remembers them for the inventory, and computes the force field for drawing |
| `Integrator` | Moves and rotates entities |
| `Constraints` | Applies springs, wires and fixed distances |
| `Boundaries` | Keeps balls inside the walls |
| `Broadphase` | Finds pairs that may touch, with the BVH in `bvh.py` |
| `CollisionSolver` | Pushes touching entities apart and changes their velocities |
| `DataExport` | Describes entities for drawing and for the panels, and reads where the balls are |
| `Energy` | Adds up kinetic and potential energy |
| `SceneIO` | Exports and imports scenes |

Rules that keep the parts independent:
- **Parts share the store, and nothing else.** Forces, bounds and settings are passed in with
  each call. There are two exceptions: `DataExport` asks `ForceSystem` for the forces of the
  last step, and `SceneIO` uses the engine's public methods to load a scene.
- **Nobody keeps arrays of the store.** They are replaced when it grows, and removing an
  entity moves the last one into its row.
- **No object uses another one's private attributes.** `tests/test_private_attributes.py`
  fails if one does.
- **The engine doesn't know about drawing or the UI**, and the simulator doesn't know which
  engine it has. `tests/test_engine_interface.py` checks the imports.

# A step
`step(dt)` does this, in this order:

1. Check that all forces fit the dimensions. This also happens while paused.
2. Set the accelerations to zero and add up what the **forces** do.
3. **Move** the dynamic entities.
4. Apply the **constraints**, then set velocities from how far each entity really moved.
5. Put balls that are outside the **walls** back.
6. Find the pairs that may touch, and resolve the **collisions**.

# Speed and trails
Both are outside the engine, in `physics_sim/simulation`, so they work with any engine and
can't change the physics:
- **Speed** is how many steps run per frame. `SimClock` decides that. Every step has the same
  `dt`, so a scene plays out the same at 1/16x and at 16x.
- **Drawing between steps** (`blending.py`) and **recording trails** (`TrailRecorder`) need to
  know where the balls were before and after a step. The simulator asks the engine with
  `get_ball_states()`, which returns ids, positions and orientations as copies.

`get_ball_states()` is called after every step, so it has to be fast.

# Adding a force
A force is a class that returns one vector per entity:

```python
class WindForce(Force):
    def __init__(self, strength: float = 2.0):
        super().__init__("WindForce")
        self.strength = strength

    @classmethod
    def get_name(cls) -> str:
        return "WindForce"

    def apply_force(self, positions, velocities, masses, entity_types, dt, **kwargs):
        vectors = np.zeros_like(positions)
        vectors[:, 0] = self.strength
        return vectors
```

- Add it to `get_supported_forces()` in `physics_sim/forces/__init__.py` to have it in the app
  and in scene files. The panels take any number of forces and scroll if needed.
- For values that can be edited and saved, add `get_settable_parameters` and
  `update_parameters`. The Force Manager makes the fields from that.
- `get_description` is one sentence for the Force Manager.
- If a default depends on 2D or 3D, set it in `set_dimensions`, as `LinearGravityForce` does.
- Constraints implement `apply_constraints` and return new positions instead.

The engine doesn't change.

# Adding an entity type
The panels show every type in `get_supported_entity_types()`, with fields for what
`get_default_parameters` and `get_settable_parameters` describe. The rest has to know each
type: `EntityStore`, `entity_validation.py`, `Broadphase`, `CollisionSolver`, `DataExport` and
`SceneIO` in the engine, `GROUP_COLUMNS` in `physics_sim/scene/model.py` for scene files, and
`TexturedEntities` and `EntityTextures` for drawing it.
