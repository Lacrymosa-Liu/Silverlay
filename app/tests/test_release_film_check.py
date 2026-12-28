"""Installer checks fail closed on damaged or incomplete film resources."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import pytest

from tools.verify_windows_runtime import check_film_archive, check_film_presets
from qingying import film_cpu, film_presets, engine


def test_release_archive_detects_missing_corrupt_and_duplicate_members(tmp_path):
    manifest = json.loads((film_cpu.DATA / "manifest.json").read_bytes())
    # The expected size and hashes are generated for this non-photographic
    # fixture; production verifies the complete original response archive.
    payload = b"\0" * (49**3 * 3 * 2)
    good = hashlib.sha256(payload).hexdigest()
    manifest["tables"] = {name: good for name in manifest["tables"]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for name in ("CHANGELOG.txt", "SPEKTRAFILM_LICENSE.txt"):
        (tmp_path / name).write_bytes((film_cpu.DATA / name).read_bytes())
    members = [name + ".bin" for name in manifest["tables"]]

    def pack(mode):
        with ZipFile(tmp_path / "responses.zip", "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for index, member in enumerate(members):
                if mode == "missing" and index == 0:
                    continue
                data = (b"\1" + payload[1:]) if mode == "corrupt" and index == 0 else payload
                archive.writestr(member, data)
            for name in ("manifest.json", "CHANGELOG.txt", "SPEKTRAFILM_LICENSE.txt"):
                archive.write(tmp_path / name, name)
            if mode == "duplicate":
                with pytest.warns(UserWarning, match="Duplicate name"):
                    archive.writestr(members[0], payload)
    pack("good")
    assert check_film_archive(tmp_path) == 132
    for mode, message in (("missing", "缺失"), ("corrupt", "校验失败"), ("duplicate", "重复")):
        pack(mode)
        with pytest.raises(RuntimeError, match=message):
            check_film_archive(tmp_path)


@pytest.mark.skipif(not (film_cpu.DATA/"responses.zip").is_file(), reason="full film responses not present in this test checkout")
def test_full_release_film_preset_exports(tmp_path, monkeypatch):
    monkeypatch.setenv("QINGYING_FILM_BACKEND", "cpu")
    assert check_film_archive(film_cpu.DATA) == 132
    presets = film_presets.catalog()
    rows = check_film_presets(engine, tmp_path, presets)
    assert len(rows) == 6
    assert {r["id"] for r in rows} == {r["id"] for r in presets}
    assert len({r["pixels_sha256"] for r in rows}) == 6
