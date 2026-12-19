"""Tests for the health endpoint."""

from __future__ import annotations


def test_health_returns_ok_and_ocr_status(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["environment"] == "test"
    assert body["ocr"]["ready"] is True
    assert body["ocr"]["engine"] == "FakeOCR"
    assert body["ocr"]["version"] == "9.9.9"
    assert body["uptime_seconds"] >= 0
    assert response.headers["X-Request-ID"]


def test_health_allows_caller_supplied_request_id(client):
    response = client.get("/health", headers={"X-Request-ID": "abc-123"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "abc-123"


def test_health_rejects_invalid_request_id(client):
    response = client.get("/health", headers={"X-Request-ID": "bad id with spaces"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] != "bad id with spaces"
    assert len(response.headers["X-Request-ID"]) == 32
