# Film preset release gate / 胶片发行检查

The Windows runtime verifier now checks all 132 response table entries, including
size, SHA-256, duplicate/missing members and matching attribution files. It then
renders the six front-page film presets on a locally generated RGB chart and
exports each as a tagged 8-bit sRGB PNG. The verifier checks that the exported
pixels agree with the in-memory render, each preset changes the image and has
a different output, and the original PNG remains unchanged. No customer data,
account, network call or external photograph is used by this check.

The bundled CPU film route is checked even if an optional external native
backend is configured. The temporary process environment is restored.

2026-12-28 cloud test: corruption, missing and duplicate-member fixtures were
rejected; the preset recipe test passed. Two previously transferred original
response tables matched their upstream manifest hashes; Portra 400 and Pro 400H
actually rendered and exported with in-memory/export agreement. The complete
production response ZIP is not present in the cloud QA copy, so the test of all
six and all 132 actual shipped tables was skipped there, not reported as passed.

**Release gate pending:** build a new fixed-revision Windows setup ZIP from a
complete clean checkout, verify its extracted SHA-256 inventory, run Install.cmd
in a new directory on native Windows with an isolated SILVERLAY_HOME, run the
runtime report, then exercise the actual main-editor film previews and export.
An existing portable runtime overlay is not a fresh installation. Do not
replace the older verified download link before this gate passes.
