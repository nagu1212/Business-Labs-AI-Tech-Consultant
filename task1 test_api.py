from fastapi.testclient import TestClient
from app.main import app
client = TestClient(app)
def test_health():
    assert client.get("/health").status_code == 200
def test_ask_requires_question():
    assert client.post("/ask", json={"question": ""}).status_code == 422
