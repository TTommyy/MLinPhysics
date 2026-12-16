# Force Manager and Entity Editor: Design

## Intent

Change forces and entities with fewer clicks and without scrolling, like the Control Panel
with its tabs.

## Approaches

- **Force Manager: a list with switches (chosen)**, or one tab per force. With the list, a
  force is switched with one click, and all active ones are visible.
- **Entity Editor: groups (chosen)**, or one list with everything.

## Decided by the user

- Both panels as in the clickable prototype.
- No Save button. A value applies when Enter is pressed or the field is left.
- Clicking an entity while running pauses and opens it.

## Behavior

- **Force Manager:** every force has an ON/OFF switch and its name, without pages. The chosen
  force's description and values are on the right. They can be changed while it is off, and
  are kept when it is switched. Switching 2D/3D or loading a full scene resets them.
- **Entity Editor:** `+ Ball`, `+ Rectangle` and `+ Circle` start adding, and the same button
  stops it. Values are in the groups Body, Motion and Look, with `Close` and `Delete` below.
  Values of new entities are kept while the app runs, until 2D/3D is switched.
- **Fields:** one box per number. Only the changed value is applied, so others don't lose
  precision. Something that isn't a number turns the box red, and the old value stays. Values
  outside their limits are moved to the limit, with a message.
- What was typed also applies if the next click closes the field: another group, the viewport,
  RUNNING. Only `Delete` doesn't apply it.

- **Any number of forces and types:** both lists scroll with the mouse wheel and keep their
  place. Active forces are named above the list. Entity types are in rows of three, of which
  two and a half are visible, and stay in place while the values below are scrolled.
  Parameters the editor doesn't know are in Body.

## Parts

- `ui/parameter_fields.py`: input fields for the parameters that `Force` and `Entity` describe.
  Both panels use it instead of their own copy.
- `Force.get_description()`, one sentence, empty by default.
- `Simulator` keeps the values of forces that are off.
