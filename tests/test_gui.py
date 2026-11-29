"""M8 tests: planet builder from JSON configs and the GUI server API (incl. a real run)."""
import io
import json
import threading
import time
import urllib.request
import zipfile

import numpy as np
import pytest

from exogcm.gui.server import serve
from exogcm.planets.builder import DEFAULT_CONFIG, PRESETS, build, merge, preset, validate


# ------------------------------------------------------------------ builder

@pytest.mark.parametrize("name", list(PRESETS))
def test_presets_are_valid_and_build(name):
    cfg = preset(name)
    assert validate(cfg) == []
    m = cfg["surface"].get("map")
    if m and str(m["source"]).startswith("plasim:"):
        from exogcm.planets.builder import maps_dir
        if not any((maps_dir() / "plasim" / m["source"].split(":")[1]).glob("*_surf_0129.sra")):
            pytest.skip("PlaSim surface maps not downloaded (tools/fetch_maps.sh)")
    dc, physics, state, spo, n_out = build(cfg)
    assert spo >= 1 and n_out >= 1
    assert dc.config.nlat == 32


def test_validation_catches_problems():
    cfg = merge(DEFAULT_CONFIG, {"atmosphere": {"composition": {"N2": 0.5, "CO2": 0.2},
                                                "condensable": "CH4"},
                                 "run": {"truncation": 30}})
    problems = " ".join(validate(cfg))
    assert "sum to 1" in problems
    assert "condensable" in problems
    assert "truncation" in problems


# ---------------------------------------------------------------------- API

@pytest.fixture()
def server(tmp_path):
    httpd, manager = serve("127.0.0.1", 0, tmp_path)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{port}", manager
    httpd.shutdown()


def _get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.status, r.read()


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_index_and_presets(server):
    base, _ = server
    code, html = _get(base + "/")
    assert code == 200 and b"ExoGCM" in html
    code, body = _get(base + "/api/presets")
    meta = json.loads(body)
    assert "Mars (CO2 freeze-out)" in meta["presets"]
    assert any(s["name"] == "CO2" and s["condensable"] for s in meta["species"])


def test_bad_config_is_rejected(server):
    base, _ = server
    code, body = _post(base + "/api/runs", {"config": {"run": {"levels": 1}}})
    assert code == 400 and "levels" in body["error"]


def test_water_listed_as_a_gas_gets_a_remark(server):
    """H2O in the composition with the water cycle off is a permanent gas: the run may
    start, but the page says what that means."""
    base, _ = server
    cfg = preset("Mars (CO2 freeze-out)")
    cfg["atmosphere"]["composition"] = {"CO2": 0.852, "N2": 0.0277, "Ar": 0.0203, "H2O": 0.1}
    code, out = _post(base + "/api/validate", {"config": cfg})
    assert code == 200 and out["problems"] == []
    assert len(out["remarks"]) == 1 and "permanent gas" in out["remarks"][0]
    cfg["atmosphere"]["water"] = True
    out = _post(base + "/api/validate", {"config": cfg})[1]["remarks"]
    assert len(out) == 1 and "does nothing for the radiation" in out[0]


def test_a_sea_that_cannot_evaporate_gets_a_remark():
    """With a map, surface.wetness is the sea's. A dry planet's zero would leave a water
    cycle without a source: no preset with a map carries one, and a configuration that does
    is told."""
    from exogcm.planets.builder import remarks
    for name in PRESETS:
        cfg = preset(name)
        if cfg["surface"].get("map"):
            assert cfg["surface"]["wetness"] == 1.0, name
    cfg = preset("Earth with continents (PlaSim T21 map, water cycle)")
    assert remarks(cfg) == []
    cfg["surface"]["wetness"] = 0.0
    assert len(remarks(cfg)) == 1 and "does not evaporate at all" in remarks(cfg)[0]
    cfg["surface"]["wetness"] = 0.5
    assert "50%" in remarks(cfg)[0]


def test_run_lifecycle(server):
    """Start a short Mars run through the API, wait for it, read progress and a snapshot."""
    base, _ = server
    cfg = merge(preset("Mars (CO2 freeze-out)"),
                {"run": {"name": "api test", "duration_days": 0.5, "output_every_hours": 6.0}})
    code, body = _post(base + "/api/runs", {"config": cfg})
    assert code == 201
    run_id = body["id"]
    deadline = time.time() + 240
    while time.time() < deadline:
        st = json.loads(_get(f"{base}/api/runs/{run_id}")[1])["status"]
        if st["state"] in ("finished", "failed", "stopped"):
            break
        time.sleep(1)
    assert st["state"] == "finished", st
    assert st["n_snapshots"] >= 3
    prog = json.loads(_get(f"{base}/api/runs/{run_id}/progress")[1])
    assert len(prog["series"]["t"]) == st["n_snapshots"]
    assert "mean_surface_ice" in prog["series"]
    snap = json.loads(_get(f"{base}/api/runs/{run_id}/snapshot?index=-1&field=zonal_T")[1])
    assert snap["shape"] == [10, 32] and snap["min"] > 100
    snap = json.loads(_get(f"{base}/api/runs/{run_id}/snapshot?index=0&field=u&level=9")[1])
    assert snap["shape"] == [32, 64]
    # the flow animation's data: the wind at the lowest level and aloft, the grid, the planet
    flow = json.loads(_get(f"{base}/api/runs/{run_id}/flow?index=-1&average=2")[1])
    w = flow["wind"]
    assert flow["averaged"] == 2 and flow["radius"] == pytest.approx(3396.2e3)
    assert not flow["tidally_locked"] and flow["center_lon"] == 0.0 and "ocean" not in flow
    assert w["levels"][0] == 9 and len(w["lat"]) == 32 and w["nlon"] == 64
    assert np.asarray(w["u"]).shape == (2, 32, 64) and np.asarray(w["v"]).shape == (2, 32, 64)
    assert 0.2 < w["sigma"][1] < 0.45 and np.isfinite(np.asarray(w["u"], float)).all()
    runs = json.loads(_get(base + "/api/runs")[1])
    assert runs[0]["id"] == run_id and runs[0]["name"] == "api test"
    # download: the whole run directory as a zip, files under <id>/
    with urllib.request.urlopen(f"{base}/api/runs/{run_id}/download", timeout=60) as r:
        assert r.status == 200 and r.headers["Content-Type"] == "application/zip"
        assert f'filename="{run_id}.zip"' in r.headers["Content-Disposition"]
        data = r.read()
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert f"{run_id}/config.json" in names and f"{run_id}/progress.log" in names
    assert sum(n.startswith(f"{run_id}/snapshots/snap_") for n in names) == st["n_snapshots"]
    det = json.loads(_get(f"{base}/api/runs/{run_id}")[1])
    assert det["size_bytes"] > len(data) // 4
    # the fields this run has data for (the background list of the flow view)
    assert {"surface_Ts", "surface_ice", "ps", "T", "u", "v", "zonal_T"} <= set(det["fields"])
    assert "surface_sea_ice" not in det["fields"] and "static_orography" not in det["fields"]
    assert det["terrain"] is False


def test_precipitation_rate_between_outputs(tmp_path):
    """Rate maps: the accumulated precipitation difference between two outputs, per day."""
    import numpy as np

    from exogcm.gui.server import RunManager
    snaps = tmp_path / "snapshots"
    snaps.mkdir()
    for i, (t, conv, ls) in enumerate([(86400.0, 2.0, 1.0), (3 * 86400.0, 8.0, 1.5)]):
        np.savez(snaps / f"snap_{i:05d}.npz", time_s=t,
                 surface_precip_conv=np.full((2, 3), conv), surface_precip_ls=np.full((2, 3), ls))
    files = sorted(snaps.glob("snap_*.npz"))
    m = RunManager(tmp_path)
    np.testing.assert_allclose(m._rate(files, 0, "rate_precip"), 3.0)       # 3 mm in day 1
    np.testing.assert_allclose(m._rate(files, 1, "rate_precip_conv"), 3.0)  # 6 mm in 2 days
    np.testing.assert_allclose(m._rate(files, 1, "rate_precip_ls"), 0.25)
    np.savez(snaps / "snap_00000.npz", time_s=0.0, surface_Ts=np.zeros((2, 3)))
    with pytest.raises(KeyError):                                             # dry run
        m._rate(sorted(snaps.glob("snap_*.npz")), 0, "rate_precip")


# --------------------------------------------------------------- surface maps

@pytest.fixture()
def map_server(tmp_path):
    httpd, manager = serve("127.0.0.1", 0, tmp_path / "runs", tmp_path / "maps")
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", tmp_path / "maps"
    httpd.shutdown()


def _post_raw(url, data):
    req = urllib.request.Request(url, data=data, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_map_upload_list_and_preview(map_server):
    import numpy as np
    from PIL import Image
    url, maps = map_server
    # a planet with one high continent: white (3000 m) in the north-west, black (-4000 m)
    img = np.zeros((90, 180), np.uint16)
    img[10:40, 20:80] = 65535
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    code, r = _post_raw(f"{url}/api/maps?name=proba&filename=x.png&min_m=-4000&max_m=3000",
                        buf.getvalue())
    assert code == 201 and r["shape"] == [90, 180]
    assert r["min_m"] == -4000.0 and r["max_m"] == 3000.0
    assert (maps / "proba.npz").exists()
    code, lst = 200, json.loads(_get(f"{url}/api/maps")[1])
    assert [m["source"] for m in lst] == ["proba"]
    cfg = merge(DEFAULT_CONFIG, {"surface": {"map": {"source": "proba", "sea_level_m": None,
                                                     "ocean_fraction": 0.5}}})
    code, p = _post(f"{url}/api/maps/preview", {"config": cfg})
    assert code == 200, p
    land = np.asarray(p["land"])
    assert land.shape == (32, 64) and 0.03 < p["land_fraction"] < 0.15
    assert land[:16].sum() > 0 and land[16:].sum() == 0              # northern continent
    assert p["sea_level_m"] == pytest.approx(-4000.0, abs=1.0)       # flat floor floods
    assert p["water_layer_m"] == pytest.approx(0.0, abs=1.0)
    # errors: bad name, PNG without heights, unknown map
    assert _post_raw(f"{url}/api/maps?name=a/b&filename=x.png&min_m=0&max_m=1",
                     buf.getvalue())[0] == 400
    assert _post_raw(f"{url}/api/maps?name=ok&filename=x.png", buf.getvalue())[0] == 400
    bad = merge(DEFAULT_CONFIG, {"surface": {"map": {"source": "nincs"}}})
    assert _post(f"{url}/api/maps/preview", {"config": bad})[0] in (404, 500)


def test_terrain_of_a_run_is_the_map_itself(tmp_path):
    """/api/runs/<id>/terrain: the elevation map of the run in block means, above its sea level."""
    from exogcm.gui.server import RunManager
    runs, maps = tmp_path / "runs", tmp_path / "maps"
    (runs / "x").mkdir(parents=True)
    maps.mkdir()
    ny, nx = 64, 128
    z = np.add.outer(np.linspace(1000.0, -1000.0, ny), np.linspace(0.0, 127.0, nx))
    np.savez(maps / "demo.npz", elevation=z, lon_start=-180.0)
    (runs / "x" / "config.json").write_text(json.dumps({"config": {"surface": {"map": {"source": "demo"}}}}))
    np.savez(runs / "x" / "surface.npz", sea_level=100.0)
    t = RunManager(runs).terrain("x", maps, nx=32)
    data = np.asarray(t["data"], float)
    assert t["shape"] == [16, 32] and t["nlon"] == 32 and data.shape == (16, 32)
    assert t["lon0"] == pytest.approx(-180.0 + 180.0 / 32) and t["lat"][0] > t["lat"][-1]
    block = z.reshape(16, 4, 32, 4).mean(axis=(1, 3)) - 100.0
    assert np.abs(data - block).max() <= 0.5                     # rounded to metres
    # a run without a map, or with a PlaSim map, has no finer terrain
    (runs / "y").mkdir()
    (runs / "y" / "config.json").write_text(json.dumps({"surface": {"map": {"source": "plasim:T21"}}}))
    np.savez(runs / "y" / "surface.npz", sea_level=0.0)
    with pytest.raises(KeyError):
        RunManager(runs).terrain("y", maps)


def test_flow_of_the_two_layer_ocean_is_its_mixed_layer_drift(tmp_path):
    """The two-layer ocean writes the drift of its mixed layer as maps on the model grid
    (not-a-number on land); the flow view gets it as a one-layer ocean."""
    from exogcm.gui.server import RunManager
    run = tmp_path / "x"
    (run / "snapshots").mkdir(parents=True)
    nlev, nlat, nlon = 3, 4, 8
    land = np.zeros((nlat, nlon))
    land[:, :3] = 1.0
    drift = np.where(land > 0.5, np.nan, 0.012)
    for i in range(2):
        np.savez(run / "snapshots" / f"snap_{i:06d}.npz", time_s=3600.0 * i,
                 u=np.ones((nlev, nlat, nlon)), v=np.zeros((nlev, nlat, nlon)),
                 map_ocean_u=drift * (i + 1), map_ocean_v=-drift)
    (run / "meta.json").write_text(json.dumps({
        "sigma": [0.2, 0.5, 0.9], "lat_deg": [60.0, 20.0, -20.0, -60.0],
        "lon_deg": list(np.arange(nlon) * 45.0)}))
    (run / "config.json").write_text(json.dumps({"config": {"planet": {"radius_km": 5000.0},
                                                            "orbit": {}}}))
    np.savez(run / "surface.npz", land=land)
    oc = RunManager(tmp_path).flow("x", -1, average=2)["ocean"]
    u, v = np.asarray(oc["u"], float), np.asarray(oc["v"], float)
    assert u.shape == (1, nlat, nlon) and oc["kind"] == "ekman_drift" and oc["nlon"] == nlon
    assert np.all(u[0][land > 0.5] == 0.0) and np.all(np.asarray(oc["sea"])[land > 0.5] == 0)
    assert u[0][land < 0.5] == pytest.approx(0.018) and v[0][land < 0.5] == pytest.approx(-0.012)


def test_estimate_endpoint_gives_the_airless_temperature_for_clear_air(server):
    """/api/estimate: a column of air in equilibrium (exogcm.estimate, in a helper
    process). With a transparent gray atmosphere the ground has the airless temperature;
    with an absorbing one it is warmer and the energy budget closes."""
    base, _ = server
    cfg = preset("Earth-like, dry")
    cfg["atmosphere"].update(radiation="gray", lw_optical_depth=0.0)
    code, out = _post(base + "/api/estimate", {"config": cfg})
    e = out["estimate"]
    assert code == 200 and e["converged"]
    assert e["surface_temperature"] == pytest.approx(e["airless_temperature"], abs=0.05)
    cfg["atmosphere"]["lw_optical_depth"] = 1.0
    e = _post(base + "/api/estimate", {"config": cfg})[1]["estimate"]
    assert e["converged"] and 10.0 < e["greenhouse"] < 40.0
    assert abs(e["toa_net"]) < 0.05 and e["olr"] == pytest.approx(e["light_in"] - e["light_reflected"], abs=0.05)
    assert e["back_radiation"] > 50.0


def test_terrain_is_generated_previewed_and_saved_as_a_map(map_server):
    """The Planet tab: a terrain from its parameters, a coarse preview, then a surface map
    that the map list and the map preview of a configuration can use."""
    base, _ = map_server
    code, out = _post(base + "/api/terrain", {"params": {"width": 256, "erosion": 0, "seed": 5}, "nx": 128})
    assert code == 200 and out["shape"] == [64, 128] and len(out["z"]) == 64
    assert out["info"]["shape"] == [128, 256] and len(out["plate"]) == 64 and "boundary" in out
    assert _post(base + "/api/terrain", {"params": {"plates": 1}})[0] == 400
    assert _post(base + "/api/terrain/save", {"key": out["key"], "name": "bad name"})[0] == 400
    assert _post(base + "/api/terrain/save", {"key": "0" * 16, "name": "x"})[0] == 404
    code, m = _post(base + "/api/terrain/save", {"key": out["key"], "name": "generated_test"})
    assert code == 201 and m["source"] == "generated_test" and m["shape"] == [128, 256]
    assert m["suggested_sea_level_m"] == out["info"]["suggested_sea_level_m"]
    maps = json.loads(_get(base + "/api/maps")[1])
    mine = [x for x in maps if x["source"] == "generated_test"]
    assert mine and mine[0]["meta"]["generated"]["seed"] == 5
    cfg = preset("Mars (CO2 freeze-out)")
    cfg["surface"]["map"] = {"source": "generated_test", "sea_level_m": m["suggested_sea_level_m"]}
    code, prev = _post(base + "/api/maps/preview", {"config": cfg})
    assert code == 200 and 0.2 < prev["land_fraction"] < 0.6


def test_interior_endpoint_gives_the_heat_flow_of_the_earth(server):
    base, _ = server
    code, out = _post(base + "/api/interior", {"radius_km": 6371, "gravity": 9.80665})
    assert code == 200 and abs(out["flux"] - 0.092) < 0.005 and out["tidal_flux"] == 0
    assert _post(base + "/api/interior", {"radius_km": 6371, "gravity": 9.80665, "urey": 3})[0] == 400
    assert _post(base + "/api/interior", {"radius_km": 6371})[0] == 400


def test_own_presets_are_saved_listed_and_deleted(map_server):
    """The settings of the form can be kept as a preset of one's own: a file under
    <data>/presets that holds only what differs from the defaults."""
    base, maps = map_server
    cfg = preset("Earth-like, dry")
    cfg["planet"]["gravity"] = 5.5
    cfg["atmosphere"]["composition"] = {"N2": 0.7, "CO2": 0.3}
    code, out = _post(base + "/api/presets", {"name": "My world: test", "config": cfg})
    assert code == 400                                          # ':' cannot be in a file-backed name
    code, out = _post(base + "/api/presets", {"name": "My world (test)", "config": cfg})
    assert code == 201
    files = list((maps.parent / "presets").glob("*.json"))
    assert len(files) == 1 and json.loads(files[0].read_text())["config"]["planet"] == {"gravity": 5.5}
    meta = json.loads(_get(base + "/api/presets")[1])
    assert meta["own_presets"] == ["My world (test)"]
    mine = meta["presets"]["My world (test)"]
    assert mine["planet"]["gravity"] == 5.5 and mine["atmosphere"]["composition"] == {"N2": 0.7, "CO2": 0.3}
    assert mine["planet"]["radius_km"] == cfg["planet"]["radius_km"]
    assert _post(base + "/api/presets", {"name": "Earth-like, dry", "config": cfg})[0] == 400
    assert _post(base + "/api/presets", {"delete": "My world (test)"})[0] == 200
    assert json.loads(_get(base + "/api/presets")[1])["own_presets"] == []


def test_fixed_sea_ice_albedo_and_ground_roughness_reach_the_model():
    cfg = preset("TRAPPIST-1e, THAI Hab 1 (ocean planet, N2 + 400 ppm CO2; needs the spectral data)")
    assert validate(cfg) == []
    from exogcm.planets.builder import make_boundary_layer, make_sea_ice
    from exogcm.config import Config
    ice = make_sea_ice(None, cfg["surface"], cfg["atmosphere"], Config(nlat=32, nlev=10))
    assert float(ice.albedo(200.0)) == 0.25 and float(ice.albedo(272.0)) == 0.25 and ice.max_thickness == 50.0
    ben = preset("TRAPPIST-1e, THAI Ben 1 (dry land planet, N2 + 400 ppm CO2; needs the spectral data)")
    assert make_boundary_layer(ben, None).land_roughness == 0.01
    ben["surface"]["sea_ice_albedo"] = 1.5
    assert any("sea_ice_albedo" in e for e in validate(ben))


def test_missing_data_is_a_problem_with_its_remedy(map_server):
    """A band-radiation run without the tables of its gases would be a transparent
    atmosphere: the page says what to download instead of starting it. The same for a
    surface map that is not there."""
    base, maps = map_server
    from exogcm.planets.builder import missing_data
    data = maps.parent
    ben = preset("TRAPPIST-1e, THAI Ben 1 (dry land planet, N2 + 400 ppm CO2; needs the spectral data)")
    lack = missing_data(ben, data)
    assert len(lack) == 2 and "absorption table of CO2" in lack[0] and "exogcm.fetch ktable-CO2" in lack[0]
    assert "collision-induced" in lack[1]
    hab = preset("TRAPPIST-1e, THAI Hab 1 (ocean planet, N2 + 400 ppm CO2; needs the spectral data)")
    assert sum("H2O" in x or "continuum" in x for x in missing_data(hab, data)) == 2
    assert missing_data(preset("Mars (CO2 freeze-out)"), data) == []          # gray: nothing needed
    earth = preset("Earth with continents (PlaSim T21 map, water cycle)")
    assert len(missing_data(earth, data)) == 1 and "exogcm.fetch maps" in missing_data(earth, data)[0]
    earth["surface"]["map"]["source"] = "no_such_map"
    assert "Planet" in missing_data(earth, data)[0]
    # the files there: nothing is missing (any table of the isotopologue counts)
    (data / "ktables").mkdir(parents=True); (data / "cia").mkdir()
    (data / "ktables" / "12C-16O2__Any.R1000.h5").write_bytes(b"x")
    from exogcm import fetch
    for rel, _ in fetch.DATASETS["cia"]["files"]:
        (data / rel).write_bytes(b"x")
    assert missing_data(ben, data) == []
    code, out = _post(base + "/api/validate", {"config": hab})
    assert code == 200 and len(out["problems"]) == 2
    code, out = _post(base + "/api/runs", {"config": hab})
    assert code == 400 and "not downloaded" in out["error"]
    st = json.loads(_get(base + "/api/data")[1])
    assert st["sets"]["cia"]["installed"] and st["sets"]["ktable-CO2"]["installed"] and not st["sets"]["maps"]["installed"]
    assert _post(base + "/api/data/fetch", {"name": "no_such"})[0] == 400
