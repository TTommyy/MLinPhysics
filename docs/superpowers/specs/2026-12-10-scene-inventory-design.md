# Scene Inventory: Design

## Intent

Show every scene save and load from the current session in the right panel, with
when it happened, what the scene contains, and who saved it and when. Give the app a
home directory, so scenes stay organised and future features have a place for their
files.

## Goals

- An Entities/Scenes toggle in the inventory panel.
- Every successful save and load adds a record.
- Scene files store the exact save time and an optional author.
- A record's contents are collapsed by default, so large scenes can't break the layout.
- Scenes go to `<MLINPHYSICS_HOME>/scenes` by default, with `MLINPHYSICS_HOME` defaulting
  to `~/Documents/MLinPhysics`.

## Non-goals

- Keeping records after a restart.
- Reading older `.pscene` files. This feature is new and has no users to migrate.
- Loading a scene by clicking its record.

## Approaches

- **Toggle inside `InventoryPanelSection`, records in memory (chosen).** Reuses the
  panel's cards and paging. `SceneController` already handles every save and load.
- **A separate panel swapped into the right side.** Changes the app layout and
  duplicates paging, with no gain.
- **A history file.** Only needed for keeping records after a restart.

## Decided by the user

- The toggle sits in the existing inventory panel's place.
- Records don't survive a restart, and old files needn't be supported.
- `12:28` means the time of the save or load, `hh:mm`.
- The contents line is collapsible.
- The app's home is set by the environment variable `MLINPHYSICS_HOME`, default
  `~/Documents/MLinPhysics`, and scenes are saved in its `scenes` folder by default.

## Proposed by Claude, accepted in review

- The `scenes` folder is created when a save or load dialog opens.

- Tags are `[SAVED]` and `[LOADED]`. Failed saves and loads aren't listed.
- The save dialog has an optional author field, filled in with the last name used
  this session.
- Records are newest first and display only.

## The record

Collapsed, which is the default:

```
[LOADED] SceneName 12:28
[+] [FULL SCENE] 31 entities, 2 forces
[Author] John Doe 11 April 2026
```

Expanded, with one line per type and zero counts left out:

```
[LOADED] SceneName 12:28
[-] [FULL SCENE] 31 entities, 2 forces
      28 Balls
      2 Rectangles
      1 Circle
      LinearGravityForce
      Drag
[Author] John Doe 11 April 2026
```

- **Card style:** saves have a blue background and loads a green one. Full scenes have a
  solid border and partial scenes a dashed one. The contents line also reads `[FULL SCENE]`
  or `[PARTIAL SCENE]`.
- **Author field:** starts with `MLINPHYSICS_AUTHOR`, default `author@mlinphysics.com`, then
  with the last author used that session.
- **Name:** the file name without `.pscene`.
- **Time:** when this save or load happened, local time, `hh:mm`.
- **Contents:** what the file holds. A partial load shows the file's contents; what the
  merge actually added or skipped stays in the existing result message.
- **Author line:** the save date in local time, as `D Month YYYY`. With no author, the
  line reads `[Saved] 11 April 2026`.
- Clicking the contents line expands or collapses that record. Each record remembers
  its state while the app runs, including across page changes and toggling views.

## Scene file changes

Add two required keys, keeping `format_version` at 1:

- `meta/saved_at`: ISO 8601 time with UTC offset, to the second, set when the file is
  written.
- `meta/author`: text, empty when none was given. Leading and trailing spaces are
  trimmed.

A file missing either key is invalid, so `.pscene` files saved before this change show
as INVALID and won't load. The load dialog already handles that case.

## Home directory

- A small Kivy-free module, `physics_sim/paths.py`, resolves `MLINPHYSICS_HOME` from the
  environment, expanding `~`, and defaults to `~/Documents/MLinPhysics`. It also gives
  `scenes_dir()`, which is `<MLINPHYSICS_HOME>/scenes`.
- Save and load dialogs start in `scenes_dir()`, creating it and any missing parents.
  They replace the current start at the user's home folder.
- If the folder can't be created, the dialog falls back to the user's home folder as it
  does today and shows `Can't create {path}.` Saving still works from there.
- Once the user picks another folder and saves or loads there, that folder is remembered
  for the session, as it is today. Users can always navigate anywhere.
- Tests must set `MLINPHYSICS_HOME` to a temporary folder, so they never touch the real
  `~/Documents`. That includes the UI check subprocesses.

## Behavior

- **Toggle:** two buttons at the top of the inventory panel, `Entities` and `Scenes`.
  The title and summary follow the view: `SCENES`, `Records: N`. With no records it shows
  `No scenes saved or loaded yet.`
- **Paging:** the existing Prev and Next buttons work for both views. Each view keeps
  its own page.
- **Selecting a partial scene:** selection needs the entity list, so the panel switches
  to Entities and the toggle is disabled. The previous view returns on exit.
- **After a save or load:** the view doesn't switch by itself, and a new record appears
  on page 1.
- **Periodic refresh:** the 2-second entity refresh must not rebuild the Scenes view, or
  it could lose clicks.

## Testing

- File: `saved_at` and `author` round-trip; a missing key is rejected; an empty author
  is valid; a non-ASCII author such as `Żółć` round-trips.
- Home directory: the default path; a custom `MLINPHYSICS_HOME`, including one with `~`; the
  folder is created on first dialog; a path that can't be created falls back with the
  message and still allows saving.
- Records: built correctly for each kind; zero counts left out; singular and plural
  labels correct; collapsed by default.
- UI: toggling views; saves and loads add records; failures don't; expand state
  survives paging and view changes; the selection lock returns to the previous view; a
  long name or scene with every entity type doesn't overflow a card.

## Left to the builder

- Exact widget colors and spacing.
- Where the record code lives, as long as it stays free of Kivy.
