# Film and portrait editing remain independent

An active adaptive portrait treatment remains active when a photographer selects
a film look, changes film intensity, changes a film parameter or chooses a
creative filter. The film is carried through the portrait baseline, alternative
portrait preview, group-mix dialog and portrait-only restore. Film edits stay
in normal document history, and actual edits to portrait parameters still
invalidate the applied adaptive state, as before.

The film preview page now offers its own synchronized intensity control; the
three preset selectors show an explicit custom film state after a film
parameter is changed. Selecting one of the six preset cards still applies the
exact editable recipe. No rendering algorithm, licensed response table,
or default preset strength was changed.

Cloud verification (2026-12-28, Linux CPU / offscreen Qt):
- 88 focused UI, thumbnail, film, history and adaptive-preset tests passed;
  1 test skipped because its release examples are absent in this partial
  checkout.
- On an actual warm-window portrait, the original Portra 400 response table
  was checked against the upstream manifest before real rendering.
  Selecting film before versus after the same portrait treatment yielded an
  identical RGB array (max difference 0). Changing film intensity to 62%
  and replacing the portrait treatment matched a fresh computation.
  Restoring portrait-only edits yielded exactly the fresh film-only
  result. Original source SHA-256 unchanged.
- This is not a fresh Windows installer or six-response verification.
  Existing Windows installation remains unchanged by this branch.
