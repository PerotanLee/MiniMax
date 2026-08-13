from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["ok"] is True


def test_system():
    res = client.get("/api/system")
    assert res.status_code == 200
    body = res.json()
    assert "recommended_engine" in body
    assert "ram_gb" in body
    assert body["recommended_engine"] in {"minimax_h3", "cpu_studio"}


def test_generate_requires_prompt():
    res = client.post("/api/generate", data={"prompt": "  ", "mode": "t2i"})
    assert res.status_code == 400


def test_i2v_requires_image():
    res = client.post("/api/generate", data={"prompt": "a cat", "mode": "i2v"})
    assert res.status_code == 400


def test_h3_status():
    res = client.get("/api/h3/status")
    assert res.status_code == 200
    body = res.json()
    assert "loaded" in body
    assert "complete" in body


def test_ui_index():
    res = client.get("/")
    assert res.status_code == 200
    assert "MiniMax H3 Studio" in res.text


def test_hardware_probe():
    from app.hardware import probe

    info = probe(h3_weights_present=False)
    assert info.ram_gb > 0
    assert info.recommended_engine in {"minimax_h3", "cpu_studio"}
