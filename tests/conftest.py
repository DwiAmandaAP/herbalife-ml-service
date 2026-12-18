import os
import tempfile

# Harus diset sebelum aplikasi diimpor.
os.environ["API_KEY"] = "kunci-uji"
os.environ["MODEL_DIR"] = tempfile.mkdtemp(prefix="ml-uji-")

import pytest
from fastapi.testclient import TestClient

from app.main import app

KUNCI = {"X-API-Key": "kunci-uji"}


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:   # menjalankan lifespan → model dilatih sekali
        yield c