import json
from pathlib import Path
from qingying import recipe,film_presets


def test_film_presets_use_canonical_stock_paper_and_editable_params():
    manifest=json.loads((Path(film_presets.__file__).parent/"film_data"/"manifest.json").read_text())
    films={v["id"] for v in manifest["profile_catalog"]["films"]}
    papers={v["id"] for v in manifest["profile_catalog"]["papers"]}
    previous=recipe.validate_params({"filter_style":"cinema_teal","filter_amount":90,
                                      "skin_smooth":30,"eye_size":22,"exposure":.3})
    for p in film_presets.catalog():
        edit=p["parameters"]
        assert edit["film_enabled"] and edit["film_stock"] in films and edit["film_paper"] in papers
        result=recipe.validate_params({**previous,**edit})
        assert result["filter_style"]=="none" and result["filter_amount"]==0
        assert result["skin_smooth"]==30 and result["eye_size"]==22 and result["exposure"]==.3
        assert film_presets.selected(result)==p["id"]
        modified={**result,"film_amount":result["film_amount"]-1}
        assert film_presets.selected(modified) is None
