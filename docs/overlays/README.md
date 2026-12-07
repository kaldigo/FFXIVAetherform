# Overlay editor review

These captures render Aetherform's actual overlay page using the shared
Aetherglass workspace controls used by unpublished Aetherloom. They use an
isolated preset fixture and do not connect to the game or write user settings.

- [Editor](overlays.png)
- [Narrow editor](overlays-narrow.png)
- [Searchable add picker](overlays-picker.png)

The editor shows only selected active layers, with compact cards, separate ink
swatches, reorder/remove icons and artist credits. There is no Enable toggle.
The picker excludes selected designs and is checked to remain open during the
capture. The preset Apply/Discard footer stays outside the scrolling editor.

The material-routing regression separately verifies that body-hair materials
without a diffuse sampler do not abort skin overlays. These UI captures and
artifact tests do not establish in-game visual acceptance.
